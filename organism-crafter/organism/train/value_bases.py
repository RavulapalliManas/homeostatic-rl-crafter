"""Craftax reward-revaluation comparators with actual action-value learning.

Adaptations, not reproductions: Millidge et al. (PLOS Comput Biol 2024,
doi:10.1371/journal.pcbi.1012580) learns reward-dimension state values. Here
reward_bases learns vector action values under one acquisition preference.
sf_gpi acquires a separate vector-return policy per declared training preference,
then uses Barreto et al. (NeurIPS 2017), Eqs. 4 and 7, for feature TD and GPI.
The scalar control is goal-conditioned Double-DQN with uniform training-goal
reward relabeling. All held-out weights remain outside optimizer updates.
The one-policy vector representation is SF-like; its comparison with sf_gpi
isolates policy-library acquisition and GPI, not a new representation theorem.

Every method uses the same finite observation history, MLP trunk, replay capacity,
physical environment, and total interaction/update budget. Vector heads have more
parameters; GPI additionally pays for every policy and network evaluation. The
finite history is an approximate state, so exact-MDP guarantees do not apply.
No physiological modulation, model learning, or tuning on evaluation goals occurs.

Peak replay bytes = capacity * (2 * history * input_dim * 4 + 28 * 4 + 4 + 1).
Default 4096 * (2 * 4 * about 1410 * 4 + 117) is about 177 MiB. One acquisition
buffer is live at a time. --max-memory-mb bounds replay plus a conservative model/
optimizer/evaluation allowance; exceeding the bound fails before allocation.

Run only on authorized compute. Example:
  python -m organism.train.value_bases --method reward_bases --preferences goals.json --out NEW_DIR
The goal file has train/eval lists of {name, body, death, achievements}. Body is
five weights or one scalar; achievements is 22 weights or one scalar. Evaluation
goals must differ from every training goal. All weights are frozen before learning.
"""
import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import flax.linen as nn
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
from craftax.craftax_classic.constants import Achievement

from organism.body.drive import achievement_pay
from organism.envs.organism_v5 import DC_DIM, DMG_DIM, N_ACH, VIEW_DIM, OrganismEnvV5, V5Config
from organism.eval.crafter_metrics import crafter_score, reward_percent
from organism.runinfo import code_sha
from organism.train.ppo_v5 import encoder_input

N_ACTIONS, N_FEATURES = 17, 5 + 1 + N_ACH
INPUT_DIM = VIEW_DIM + DMG_DIM + DC_DIM + 1 + N_ACTIONS + 3 + 1 + 5 + N_ACH
FEATURE_NAMES = [f"squared_deficit_{x}" for x in ("health", "food", "drink", "energy", "safety")] + ["death"] + [f"achievement_pay_{a.name.lower()}" for a in Achievement]
METHODS = ("scalar", "reward_bases", "sf_gpi")


@dataclass(frozen=True)
class ValueBasesConfig:
    method: str = "reward_bases"
    total_steps: int = 65536
    n_envs: int = 16
    hidden: int = 128
    history: int = 4
    replay_capacity: int = 4096
    batch_size: int = 64
    learning_starts: int = 1024  # total warm-up interactions, divided across SF acquisitions
    updates_per_collect: int = 1
    target_period: int = 100     # optimizer updates, not environment steps
    lr: float = 3e-4
    gamma: float = .99
    max_grad_norm: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = .1
    m_need: float = 1.0
    m_pred: float = 1.0
    max_timesteps: int = 10000
    eval_envs: int = 64
    eval_cap: int = 500
    eval_seed: int = 900000
    max_memory_mb: float = 512.0


def native_weights(env_cfg=V5Config()):
    """Reconstruct the wrapper's unnormalized r_loc + r_ach, not PPO's two-critic objective."""
    body = -np.ones(5) if env_cfg.dense else np.zeros(5)
    death = -5.0 * env_cfg.gamma_loc / (1.0 - env_cfg.gamma_loc)
    return np.concatenate([body, [death], np.ones(N_ACH)]).astype(np.float32)


def transition_features(counts_before, info, env_cfg=V5Config()):
    """Known immediate reward bases; use pre-transition repeat counts, including on death."""
    deficits = (1.0 - info["body"]) ** 2
    pay = info["events"] * achievement_pay(counts_before, env_cfg.F0, env_cfg.eps, env_cfg.rho)
    return jnp.concatenate([deficits, info["died"][..., None].astype(jnp.float32), pay], axis=-1)


def observation_features(obs, counts):
    """Identical goal-independent inputs for all methods; include reward-relevant count history."""
    return jnp.concatenate([encoder_input(obs), obs["body"], jnp.log1p(counts.astype(jnp.float32))], axis=-1)


def append_history(history, frame, reset=None):
    history = jnp.concatenate([history[:, 1:], frame[:, None]], axis=1)
    if reset is not None:
        fresh = jnp.zeros_like(history).at[:, -1].set(frame)
        history = jnp.where(reset[:, None, None], fresh, history)
    return history


def action_values(bases, weights):
    return jnp.einsum("...af,f->...a", bases, weights)


def gpi_action_values(library, weights):
    """Library axis first, then optional batch axes, actions, reward features."""
    return action_values(library, weights).max(axis=0)


def vector_bellman(features, terminated, next_bases, next_actions, gamma):
    selected = jnp.take_along_axis(next_bases, next_actions[:, None, None], axis=1)[:, 0]
    return features + gamma * (~terminated)[:, None] * selected


def acquisition_schedule(cfg, n_policies):
    """Split both interactions and warm-up so summed scheduled updates match the scalar control."""
    if cfg.method not in METHODS or not 1 <= n_policies <= 8:
        raise ValueError("unknown method or policy count outside 1..8")
    positive = (cfg.total_steps, cfg.n_envs, cfg.hidden, cfg.history, cfg.replay_capacity,
                cfg.batch_size, cfg.updates_per_collect, cfg.target_period, cfg.eval_envs, cfg.eval_cap)
    if min(positive) < 1 or cfg.replay_capacity < cfg.n_envs:
        raise ValueError("positive dimensions and replay_capacity >= n_envs are required")
    if cfg.total_steps % cfg.n_envs or cfg.learning_starts % cfg.n_envs:
        raise ValueError("total_steps and learning_starts must be multiples of n_envs")
    if not 0 <= cfg.learning_starts < cfg.total_steps:
        raise ValueError("learning_starts must be nonnegative and below total_steps")
    if not (0 < cfg.gamma < 1 and cfg.lr > 0 and cfg.max_grad_norm > 0 and
            0 <= cfg.epsilon_end <= cfg.epsilon_start <= 1):
        raise ValueError("invalid discount, optimizer, or exploration settings")
    if not np.isfinite(cfg.max_memory_mb) or cfg.max_memory_mb <= 0 or cfg.eval_seed < 0:
        raise ValueError("positive finite memory cap and explicit nonnegative evaluation seed required")
    if cfg.history > 32 or cfg.eval_envs > 256 or cfg.eval_cap > 10000 or cfg.max_timesteps < cfg.eval_cap:
        raise ValueError("history/evaluation dimensions exceed bounds, or eval_cap exceeds max_timesteps")
    iterations, warmups = cfg.total_steps // cfg.n_envs, cfg.learning_starts // cfg.n_envs
    schedule = []
    for i in range(n_policies):
        n = iterations // n_policies + (i < iterations % n_policies)
        warm = warmups // n_policies + (i < warmups % n_policies)
        if n <= warm:
            raise ValueError("each acquisition requires at least one optimizer-bearing collection")
        schedule.append(dict(policy_index=i, collect_iterations=n, warmup_iterations=warm,
                             environment_steps=n * cfg.n_envs, optimizer_updates=(n - warm) * cfg.updates_per_collect))
    return schedule


def memory_bound_bytes(cfg, input_dim, n_policies=1):
    replay = cfg.replay_capacity * (2 * cfg.history * input_dim * 4 + N_FEATURES * 4 + 4 + 1)
    output = 1 if cfg.method == "scalar" else N_FEATURES
    parameters = (cfg.history * input_dim + N_FEATURES) * cfg.hidden + cfg.hidden ** 2 + cfg.hidden * N_ACTIONS * output
    # Current/target/grad/Adam plus retained library, and conservative evaluation state allowance.
    allowance = parameters * 4 * (10 + n_policies) + cfg.eval_envs * (256 * 1024 + cfg.history * input_dim * 4)
    return int(replay + allowance)


class ActionValueNet(nn.Module):
    hidden: int
    output_features: int

    @nn.compact
    def __call__(self, history, weights=None):
        x = history.reshape(history.shape[0], -1)
        if self.output_features == 1:
            if weights is None:
                raise ValueError("scalar goal-conditioned Q requires explicit preference weights")
            scale = jnp.maximum(jnp.abs(jnp.asarray(native_weights())), 1.0)
            goal = jnp.broadcast_to(weights, (history.shape[0], N_FEATURES)) / scale
            x = jnp.concatenate([x, goal], axis=-1)
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(N_ACTIONS * self.output_features)(x).reshape(-1, N_ACTIONS, self.output_features)


def make_acquire(cfg, weights, schedule, input_dim):
    """One actual environment/replay/Double-DQN acquisition. No evaluation goal enters this closure."""
    env_cfg = V5Config(m_need=cfg.m_need, m_pred=cfg.m_pred, gamma_loc=cfg.gamma, max_timesteps=cfg.max_timesteps)
    env = OrganismEnvV5(env_cfg)
    vector = cfg.method != "scalar"
    net = ActionValueNet(cfg.hidden, N_FEATURES if vector else 1)
    training_weights = jnp.atleast_2d(jnp.asarray(weights, jnp.float32))
    reference_weight = training_weights[0]
    n_goals = training_weights.shape[0]
    n_iter, warmup = schedule["collect_iterations"], schedule["warmup_iterations"]

    def acquire(key):
        key, ki, ke = jax.random.split(key, 3)
        obs, state = jax.vmap(env.reset)(jax.random.split(ke, cfg.n_envs))
        history = jnp.zeros((cfg.n_envs, cfg.history, input_dim), jnp.float32).at[:, -1].set(observation_features(obs, state.counts))
        params = net.init(ki, history, reference_weight if not vector else None)
        optimizer = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=optimizer)
        replay = dict(obs=jnp.zeros((cfg.replay_capacity, cfg.history, input_dim), jnp.float32),
                      next_obs=jnp.zeros((cfg.replay_capacity, cfg.history, input_dim), jnp.float32),
                      features=jnp.zeros((cfg.replay_capacity, N_FEATURES), jnp.float32),
                      action=jnp.zeros(cfg.replay_capacity, jnp.int32), terminated=jnp.zeros(cfg.replay_capacity, bool))

        def collect(carry, i):
            ts, target, state, obs, history, replay, size, pos, key = carry
            key, ka, kr, ks, kb = jax.random.split(key, 5)
            behavior_weight = training_weights[i % n_goals]
            estimates = net.apply(ts.params, history, behavior_weight if not vector else None)
            values = action_values(estimates, behavior_weight) if vector else estimates[..., 0]
            epsilon = cfg.epsilon_start + (cfg.epsilon_end - cfg.epsilon_start) * i / max(n_iter - 1, 1)
            random_actions = jax.random.randint(ka, (cfg.n_envs,), 0, N_ACTIONS)
            actions = jnp.where(jax.random.uniform(kr, (cfg.n_envs,), dtype=jnp.float32) < epsilon, random_actions, values.argmax(-1))
            obs2, state2, info = jax.vmap(env.step)(jax.random.split(ks, cfg.n_envs), state, actions)
            features = transition_features(state.counts, info, env_cfg)
            final_counts = state.counts + info["events"].astype(jnp.int32)
            final_history = append_history(history, observation_features(info["terminal_obs"], final_counts))
            batch = dict(obs=history, next_obs=final_history, features=features, action=actions.astype(jnp.int32),
                         terminated=info["died"])
            indices = (pos + jnp.arange(cfg.n_envs)) % cfg.replay_capacity
            replay = jax.tree.map(lambda old, new: old.at[indices].set(new), replay, batch)
            size = jnp.minimum(size + cfg.n_envs, cfg.replay_capacity)
            pos = (pos + cfg.n_envs) % cfg.replay_capacity
            new_history = append_history(history, observation_features(obs2, state2.counts), info["done"])

            def update_one(c, _):
                ts, target, key = c
                key, sample_key, goal_key = jax.random.split(key, 3)
                ids = jax.random.randint(sample_key, (cfg.batch_size,), 0, size)
                b = jax.tree.map(lambda x: x[ids], replay)
                relabeled_weights = training_weights[jax.random.randint(goal_key, (cfg.batch_size,), 0, n_goals)]
                condition = None if vector else relabeled_weights
                next_online = net.apply(ts.params, b["next_obs"], condition)
                next_target = net.apply(target, b["next_obs"], condition)
                next_values = action_values(next_online, reference_weight) if vector else next_online[..., 0]
                next_actions = next_values.argmax(-1)
                if vector:
                    y = vector_bellman(b["features"], b["terminated"], next_target, next_actions, cfg.gamma)
                else:
                    continuation = next_target[jnp.arange(cfg.batch_size), next_actions, 0]
                    y = ((b["features"] * relabeled_weights).sum(-1) + cfg.gamma * (~b["terminated"]) * continuation)[:, None]
                y = jax.lax.stop_gradient(y)
                def loss(p):
                    prediction = net.apply(p, b["obs"], condition)[jnp.arange(cfg.batch_size), b["action"]]
                    return optax.huber_loss(prediction, y).mean()
                loss_value, grads = jax.value_and_grad(loss)(ts.params)
                ts = ts.apply_gradients(grads=grads)
                target = jax.tree.map(lambda new, old: jnp.where(ts.step % cfg.target_period == 0, new, old), ts.params, target)
                return (ts, target, key), loss_value

            def learn(c):
                c, losses = jax.lax.scan(update_one, c, None, cfg.updates_per_collect)
                return c, losses.mean()
            (ts, target, kb), loss_value = jax.lax.cond(i >= warmup, learn,
                lambda c: (c, jnp.float32(0.0)), (ts, target, kb))
            # The environment stream stays independent of optimizer sampling and held-out goals.
            reconstruction = features @ jnp.asarray(native_weights(env_cfg)) - (info["r_loc"] + info["r_ach"])
            logs = dict(loss=loss_value, epsilon=epsilon, updates=ts.step, deaths=info["died"].sum(),
                        timeouts=info["timeout"].sum(), completed_lives=info["done"].sum(),
                        reward_reconstruction_max_abs=jnp.abs(reconstruction).max(),
                        basis_sum=features.sum(0), acquisition_reward=(features @ behavior_weight).sum(),
                        behavior_goal_index=i % n_goals)
            return (ts, target, state2, obs2, new_history, replay, size, pos, key), logs

        initial = (ts, params, state, obs, history, replay, jnp.int32(0), jnp.int32(0), key)
        carry, logs = jax.lax.scan(collect, initial, jnp.arange(n_iter))
        return carry[0].params, logs
    return acquire


def make_evaluate(cfg, weights, n_policies, input_dim):
    env_cfg = V5Config(m_need=cfg.m_need, m_pred=cfg.m_pred, gamma_loc=cfg.gamma, max_timesteps=cfg.max_timesteps)
    env = OrganismEnvV5(env_cfg)
    vector = cfg.method != "scalar"
    net = ActionValueNet(cfg.hidden, N_FEATURES if vector else 1)
    weight = jnp.asarray(weights, jnp.float32)

    def evaluate(params, key):
        reset_key, rollout_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, cfg.eval_envs))
        history = jnp.zeros((cfg.eval_envs, cfg.history, input_dim), jnp.float32).at[:, -1].set(observation_features(obs, state.counts))
        def step(carry, key):
            state, obs, history, alive, achievements, length, returns, undiscounted = carry
            estimates = jnp.stack([net.apply(jax.tree.map(lambda x: x[i], params), history,
                                            weight if not vector else None) for i in range(n_policies)])
            values = gpi_action_values(estimates, weight) if vector else estimates[0, ..., 0]
            actions = values.argmax(-1)
            obs2, state2, info = jax.vmap(env.step)(jax.random.split(key, cfg.eval_envs), state, actions)
            features = transition_features(state.counts, info, env_cfg)
            reward = features @ weight
            returns += alive * (cfg.gamma ** length) * reward
            undiscounted += alive * reward
            achievements |= alive[:, None] & info["events"]
            length += alive
            history = append_history(history, observation_features(obs2, state2.counts), info["done"])
            alive &= ~info["done"]
            return (state2, obs2, history, alive, achievements, length, returns, undiscounted), None
        initial = (state, obs, history, jnp.ones(cfg.eval_envs, bool), jnp.zeros((cfg.eval_envs, N_ACH), bool),
                   jnp.zeros(cfg.eval_envs, jnp.int32), jnp.zeros(cfg.eval_envs, jnp.float32), jnp.zeros(cfg.eval_envs, jnp.float32))
        final, _ = jax.lax.scan(step, initial, jax.random.split(rollout_key, cfg.eval_cap))
        return dict(rates=100.0 * final[4].mean(0), life=final[5], still_alive=final[3],
                    discounted_goal_returns=final[6], goal_returns=final[7])
    return evaluate


def parse_preferences(document):
    def goals(key):
        result = []
        for goal in document[key]:
            def expand(value, n):
                a = np.full(n, value, dtype=np.float32) if np.isscalar(value) else np.asarray(value, np.float32)
                if a.shape != (n,) or not np.isfinite(a).all():
                    raise ValueError(f"{key}: expected {n} finite weights")
                return a
            weights = np.concatenate([expand(goal["body"], 5), expand(goal["death"], 1), expand(goal["achievements"], N_ACH)])
            result.append(dict(name=str(goal["name"]), weights=weights.tolist()))
        if not result or len({x["name"] for x in result}) != len(result):
            raise ValueError(f"{key}: require nonempty uniquely named goals")
        return result
    train, evaluation = goals("train"), goals("eval")
    if len(train) > 8 or len(evaluation) > 16:
        raise ValueError("at most eight training and sixteen held-out evaluation goals")
    if any(np.array_equal(x["weights"], y["weights"]) for x in train for y in evaluation):
        raise ValueError("evaluation weights must be held out from every declared training goal")
    return train, evaluation


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preferences", required=True, help="frozen JSON train/eval goal definitions")
    ap.add_argument("--out", required=True, help="new run directory")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--evaluate-only", help="restore a saved run; goals/config must match its frozen manifest")
    for field, default in asdict(ValueBasesConfig()).items():
        ap.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = ap.parse_args()
    source_sha = code_sha()  # digest of current files, not a frozen imported-code snapshot
    cfg = ValueBasesConfig(**{k: getattr(args, k) for k in asdict(ValueBasesConfig())})
    if args.seeds < 1 or args.seed0 < 0:
        ap.error("positive seeds and nonnegative seed0 required")
    preference_bytes = Path(args.preferences).read_bytes()
    preferences = json.loads(preference_bytes)
    train_goals, eval_goals = parse_preferences(preferences)
    n_policies = len(train_goals) if cfg.method == "sf_gpi" else 1
    schedule = acquisition_schedule(cfg, n_policies)
    # Determine the common feature dimension without a reset or any ML execution.
    input_dim = INPUT_DIM
    memory_bytes = memory_bound_bytes(cfg, input_dim, n_policies)
    if memory_bytes > cfg.max_memory_mb * 1024 ** 2:
        raise ValueError(f"bounded working allocation {memory_bytes} bytes exceeds --max-memory-mb")
    out = Path(args.out)
    source_run = Path(args.evaluate_only).resolve() if args.evaluate_only else None
    manifest = dict(config=asdict(cfg), seed0=args.seed0, n_seeds=args.seeds, train_goals=train_goals, eval_goals=eval_goals,
                    preferences_sha256=hashlib.sha256(preference_bytes).hexdigest(), code_sha_start=source_sha,
                    source_digest_kind="current_package_files_not_import_snapshot", feature_names=FEATURE_NAMES,
                    acquisition_schedule=schedule, bounded_working_bytes=memory_bytes,
                    observation="same fixed history of Line A encoder inputs, body, log1p repeat counts",
                    scalar_baseline="goal-conditioned Q with uniform replay reward relabeling over all training goals",
                    behavior_goal_coverage="scalar/RB cycle all training goals; SF acquires one policy per fixed reference goal",
                    reward_bases_reference="one vector target policy for first training preference; behavior covers all training goals",
                    vector_bellman_policy="greedy under each fixed acquisition preference; not componentwise maxima",
                    adaptation_limit="deep action-value adaptations; not exact published implementations")
    if source_run:
        previous = json.loads((source_run / "manifest.json").read_text())
        for key in ("config", "seed0", "n_seeds", "preferences_sha256"):
            if previous[key] != manifest[key]:
                raise ValueError(f"evaluate-only {key} differs from frozen acquisition manifest")
        manifest["source_run"] = str(source_run)
        manifest["source_acquisition_code_sha"] = previous["code_sha_start"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False))
    (out / "preferences.json").write_bytes(preference_bytes)
    for seed in range(args.seed0, args.seed0 + args.seeds):
        start = time.time()
        seed_dir = out / f"seed_{seed}"
        seed_dir.mkdir()
        models, acquisition = [], []
        saved_summary = json.loads((source_run / f"seed_{seed}" / "summary.json").read_text()) if source_run else None
        for i, plan in enumerate(schedule):
            goal = train_goals[i] if cfg.method == "sf_gpi" else train_goals[0]
            acquisition_weights = goal["weights"] if cfg.method == "sf_gpi" else [x["weights"] for x in train_goals]
            if source_run:
                saved_path = source_run / f"seed_{seed}" / f"policy_{i}.msgpack"
                if saved_path.stat().st_size > cfg.max_memory_mb * 1024 ** 2:
                    raise ValueError("saved policy file exceeds the declared memory cap")
                raw = saved_path.read_bytes()
                previous_acquisition = saved_summary["policy_acquisition"][i]
                if hashlib.sha256(raw).hexdigest() != previous_acquisition["parameter_sha256"]:
                    raise ValueError("saved policy hash differs from its acquisition summary")
                params = serialization.msgpack_restore(raw)
                net = ActionValueNet(cfg.hidden, 1 if cfg.method == "scalar" else N_FEATURES)
                expected = jax.eval_shape(lambda: net.init(jax.random.PRNGKey(0),
                    jnp.zeros((1, cfg.history, input_dim), jnp.float32),
                    jnp.zeros((1, N_FEATURES), jnp.float32) if cfg.method == "scalar" else None))
                if jax.tree.structure(params) != jax.tree.structure(expected):
                    raise ValueError("saved policy parameter structure differs from its frozen configuration")
                if any(np.shape(x) != y.shape or np.dtype(x.dtype) != np.dtype(y.dtype) or not np.isfinite(x).all()
                       for x, y in zip(jax.tree.leaves(params), jax.tree.leaves(expected))):
                    raise ValueError("saved policy has nonfinite parameters or incompatible shapes/dtypes")
                info = dict(previous_acquisition, acquisition_from_saved_run=True)
            else:
                run = jax.jit(make_acquire(cfg, acquisition_weights, plan, input_dim))
                params, logs = jax.block_until_ready(run(jax.random.fold_in(jax.random.PRNGKey(seed), i)))
                logs = jax.tree.map(np.asarray, logs)
                actual_updates = int(logs["updates"][-1])
                np.savez_compressed(seed_dir / f"policy_{i}_logs.npz", **logs)
                valid = (actual_updates == plan["optimizer_updates"] and
                         np.isfinite(logs["loss"]).all() and np.isfinite(logs["reward_reconstruction_max_abs"]).all() and
                         float(logs["reward_reconstruction_max_abs"].max()) <= 1e-4 and
                         all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)))
                if not valid:
                    (seed_dir / f"policy_{i}_failed.msgpack").write_bytes(serialization.to_bytes(jax.device_get(params)))
                    (seed_dir / "failure.json").write_text(json.dumps(dict(policy_index=i,
                        reason="nonfinite learner, update-count mismatch, or reward reconstruction failure",
                        planned_optimizer_updates=plan["optimizer_updates"], actual_optimizer_updates=actual_updates)))
                    raise RuntimeError("acquisition validation failed; raw logs and failed parameters were preserved")
                info = dict(plan, goal=goal, actual_optimizer_updates=actual_updates,
                            reward_reconstruction_max_abs=float(logs["reward_reconstruction_max_abs"].max()))
            raw = serialization.to_bytes(jax.device_get(params))
            (seed_dir / f"policy_{i}.msgpack").write_bytes(raw)
            info.update(parameter_count=sum(int(np.prod(x.shape)) for x in jax.tree.leaves(params)),
                        parameter_sha256=hashlib.sha256(raw).hexdigest())
            acquisition.append(info)
            models.append(params)
        library = jax.tree.map(lambda *xs: jnp.stack(xs), *models)
        del models
        evaluations = []
        for goal in eval_goals:
            evaluate = jax.jit(make_evaluate(cfg, goal["weights"], n_policies, input_dim))
            result = jax.tree.map(np.asarray, jax.block_until_ready(evaluate(library, jax.random.PRNGKey(cfg.eval_seed))))
            np.savez_compressed(seed_dir / f"eval_{len(evaluations)}.npz", **result)
            evaluations.append(dict(goal=goal, score=float(crafter_score(result["rates"])),
                reward_percent=float(reward_percent(result["rates"])), mean_life=float(result["life"].mean()),
                mean_discounted_goal_return=float(result["discounted_goal_returns"].mean()),
                mean_goal_return=float(result["goal_returns"].mean()),
                scope="final_frozen_policy_no_learning", evaluation_lives=cfg.eval_envs,
                simulator_step_calls=cfg.eval_envs * cfg.eval_cap,
                network_evaluations_per_action=n_policies))
        summary = dict(seed=seed, method=cfg.method, actual_environment_steps=sum(x["environment_steps"] for x in schedule),
                       total_optimizer_updates=sum(x["optimizer_updates"] for x in schedule),
                       new_acquisition_environment_steps=0 if source_run else cfg.total_steps,
                       new_optimizer_updates=0 if source_run else sum(x["optimizer_updates"] for x in schedule),
                       policy_acquisition=acquisition, evaluations=evaluations, wall_seconds=time.time() - start,
                       code_sha_start=source_sha, code_sha_end=code_sha(), source_digest_kind=manifest["source_digest_kind"],
                       source_changed_during_run=code_sha() != source_sha, independent_unit="training_seed")
        (seed_dir / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
        del library


if __name__ == "__main__":
    main()

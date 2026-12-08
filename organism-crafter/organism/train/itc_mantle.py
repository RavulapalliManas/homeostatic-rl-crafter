"""Bounded real-data integration smoke, not an ITC benchmark trainer.

No world-model fitting or imagination runs here. The GPU-only CLI performs one
PPO update. CPU tests use fake policies without optimizer updates. Rollout pixels
use <= 2*256*63*63*3*4 = 24,385,536 bytes; live event archives and their shared
journal are independently capped at 64 MiB. Upstream policy parameters, Adam,
gradients and CNN activations require separate GPU profiling; require >=16 GiB
allocator allowance and enough physical free memory for that whole allowance.
Record allocator peak telemetry. The physical query requires one visible GPU.

Optimizer usage follows the pinned ITC Flax 0.10 implementation. Parameter-only
checkpoints use nnx.state(..., nnx.Param); no exact-resume claim is made.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from organism.models.event_memory import EventMemory
from organism.models.event_replay import EventReplayJournal


def _pixels(obs):
    x = np.asarray(obs)
    if x.dtype == np.uint8:
        return x
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("observed pixels must be uint8 or finite normalized RGB")
    return np.rint(x * 255).astype(np.uint8)


def _new_memory(state, stream):
    episode = f"stream{stream}/life{state['life_numbers'][stream]}"
    return EventMemory(episode, capacity=state["capacity"], recent_capacity=state["capacity"] // 2,
                       seed=int(state["seed"] + stream + 10007 * int(state["life_numbers"][stream])),
                       frame_shape=state["obs"].shape[-3:], max_archive_bytes=state["byte_cap"])


def init_collector(agent, env, params, *, num_envs=1, seed=0, capacity=16,
                   max_archive_bytes=64 * 1024 ** 2, max_envs=2):
    if type(max_envs) is not int or not 1 <= max_envs <= 48 or not 1 <= num_envs <= max_envs or not 2 <= capacity <= 256:
        raise ValueError("collector needs environments within explicit max_envs<=48 and 2..256 memory slots")
    key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    obs, native = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(jax.random.split(reset_key, num_envs))
    state = dict(obs=obs, env_state=native, reset=jnp.ones(num_envs, bool),
                 h=agent.rnn.initialize_carry(num_envs), rng=key, capacity=capacity,
                 byte_cap=max_archive_bytes, seed=seed, life_numbers=np.zeros(num_envs, int),
                 life_steps=np.zeros(num_envs, int))
    state["memories"] = [_new_memory(state, b) for b in range(num_envs)]
    state["history"] = [dict(frames=[_pixels(obs[b])], actions=[], rewards=[], terminated=[], truncated=[])
                        for b in range(num_envs)]
    return state


def _pin(journal, memory, step):
    snapshot = memory.snapshot(int(step))
    try:
        journal.record_state(memory.episode_id, int(step), snapshot.recent_ids, snapshot.reservoir_ids,
                             memory.read(snapshot), snapshot.older_seen, snapshot.rng_state)
    finally:
        memory.release(snapshot)


def _decision_memory(journal, state):
    from organism.models.itc_mantle import pack_memory
    ids = [[m.episode_id] for m in state["memories"]]
    memory = pack_memory(journal, ids, state["life_steps"][:, None], state["capacity"])
    # Fixed inference table shape avoids recompilation as the live bank fills.
    rows = len(ids) * state["capacity"]
    memory["features"] = np.pad(memory["features"], ((0, rows - len(memory["features"])), (0, 0)))
    return jax.tree.map(jnp.asarray, memory)


def _infer(agent, obs, reset, h, memory):
    return agent(obs, reset, h) if memory is None else agent(obs, reset, h, memory=memory)


def collect_real(agent, env, params, journal, state, *, steps, memory_enabled=True, policy=None,
                 memory_builder=None):
    """Collect factual transitions; state advances, historical journal views stay fixed."""
    if type(steps) is not int or not 1 <= steps <= 256:
        raise ValueError("integration collection requires 1..256 steps per stream")
    policy = _infer if policy is None else policy
    memory_builder = _decision_memory if memory_builder is None else memory_builder
    batch = len(state["memories"])
    # Evaluation advances one transition per call. Keep the jitted function's
    # identity stable; this private host-only cache never enters rollout arrays.
    cache = state.get("_step_env_cache")
    if cache is None or cache[0] is not env or cache[1] is not params:
        step_env = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
        state["_step_env_cache"] = (env, params, step_env)
    else:
        step_env = cache[2]
    columns = {k: [] for k in ("obs", "resets", "actions", "log_probs", "values", "rewards", "done",
                              "truncated", "final_obs", "episode_ids", "steps", "terminal_values",
                              "episode_achievements", "episode_returns", "episode_lengths")}
    h0 = jnp.array(state["h"])
    for _ in range(steps):
        for b, memory in enumerate(state["memories"]):
            _pin(journal, memory, state["life_steps"][b])
        packed = memory_builder(journal, state) if memory_enabled else None
        old_obs, old_reset = state["obs"], state["reset"]
        ids = [m.episode_id for m in state["memories"]]
        anchors = state["life_steps"].copy()
        pi, values, h = policy(agent, old_obs[:, None], old_reset[:, None], state["h"], packed)
        if not np.isfinite(np.asarray(pi.logits)).all() or not np.isfinite(np.asarray(values)).all():
            raise FloatingPointError("policy output is nonfinite; do not execute an invalid action")
        state["rng"], action_key, env_key = jax.random.split(state["rng"], 3)
        action, logp = pi.sample_and_log_prob(seed=action_key)
        action = np.asarray(action[:, 0])
        obs, native, reward, done, info = step_env(jax.random.split(env_key, batch), state["env_state"], action)
        reward, done = np.asarray(reward), np.asarray(done, bool)
        if "truncated" not in info and done.any():
            raise ValueError("collector needs a declared boundary classification")
        truncated = np.asarray(info.get("truncated", np.zeros(batch, bool)), bool)
        final_obs = np.asarray(info["terminal_obs"])
        for b, memory in enumerate(state["memories"]):
            history = state["history"][b]
            history["frames"].append(_pixels(final_obs[b]))
            for key, value in (("actions", action[b]), ("rewards", reward[b]),
                               ("terminated", done[b] and not truncated[b]), ("truncated", truncated[b])):
                history[key].append(value)
                history[key] = history[key][-4:]
            history["frames"] = history["frames"][-5:]
            state["life_steps"][b] += 1
            n = len(history["actions"])
            memory.record_clip(memory.episode_id, int(state["life_steps"][b]) - n,
                np.stack(history["frames"]), np.asarray(history["actions"], np.int64),
                np.asarray(history["rewards"]), np.asarray(history["terminated"], bool),
                np.asarray(history["truncated"], bool))
            _pin(journal, memory, state["life_steps"][b])
        terminal_values = np.zeros(batch, np.float32)
        if truncated.any():
            packed_final = memory_builder(journal, state) if memory_enabled else None
            _, final_value, _ = policy(agent, jnp.asarray(final_obs)[:, None], jnp.zeros((batch, 1), bool), h, packed_final)
            terminal_values = np.where(truncated, np.asarray(final_value[:, 0]), 0.)
        for key, value in dict(obs=old_obs, resets=old_reset, actions=action, log_probs=logp[:, 0],
                values=values[:, 0], rewards=reward, done=done, truncated=truncated, final_obs=final_obs,
                episode_ids=ids, steps=anchors, terminal_values=terminal_values,
                episode_achievements=info["returned_episode_achievements"],
                episode_returns=info["returned_episode_returns"],
                episode_lengths=info["returned_episode_lengths"]).items():
            columns[key].append(np.asarray(value))
        state.update(obs=obs, env_state=native, reset=jnp.asarray(done), h=h)
        for b in np.flatnonzero(done):
            state["life_numbers"][b] += 1
            state["life_steps"][b] = 0
            state["memories"][b] = _new_memory(state, b)
            state["history"][b] = dict(frames=[_pixels(obs[b])], actions=[], rewards=[], terminated=[], truncated=[])
    for b, memory in enumerate(state["memories"]):
        _pin(journal, memory, state["life_steps"][b])
    memory = memory_builder(journal, state) if memory_enabled else None
    _, last_value, _ = policy(agent, state["obs"][:, None], state["reset"][:, None], state["h"], memory)
    rollout = {k: np.stack(v, axis=1) for k, v in columns.items()}
    rollout.update(h0=np.asarray(h0), last_value=np.asarray(last_value[:, 0]), next_obs=np.asarray(state["obs"]))
    return rollout


def replay_memory(rollout, journal, capacity):
    from organism.models.itc_mantle import pack_memory
    return jax.tree.map(jnp.asarray, pack_memory(journal, rollout["episode_ids"], rollout["steps"], capacity))


def forecast_batch(rollout):
    """Build labels offline from real decision frames; no fictitious tail transition."""
    from organism.models.itc_mantle import coarse_observables
    from organism.models.mantle_branch import make_forecast_targets
    observables = coarse_observables(jnp.asarray(rollout["obs"]))
    return jax.vmap(make_forecast_targets)(observables, jnp.asarray(rollout["rewards"]),
                                           jnp.asarray(rollout["done"]))


def advantages(rollout, gamma=0.925, lam=0.625):
    """Stop recursion at resets and bootstrap pure caps from true final observations."""
    rewards, values, done = (rollout[k] for k in ("rewards", "values", "done"))
    carry, next_value, result = np.zeros_like(rewards[:, 0]), rollout["last_value"], np.zeros_like(values)
    for t in range(rewards.shape[1] - 1, -1, -1):
        bootstrap = np.where(rollout["truncated"][:, t], rollout["terminal_values"][:, t],
                             np.where(done[:, t], 0., next_value))
        carry = rewards[:, t] + gamma * bootstrap - values[:, t] + gamma * lam * (~done[:, t]) * carry
        result[:, t], next_value = carry, values[:, t]
    return result, result + values


def gpu_memory_preflight(gpu):
    """Check allocator headroom and physical memory before policy allocation.

    NVIDIA documents --query-gpu and csv,noheader,nounits at
    https://docs.nvidia.com/deploy/nvidia-smi/index.html. Fail if the disposable
    lease exposes multiple devices; do not guess a JAX-to-driver device mapping.
    This point-in-time read does not reserve memory against another process.
    """
    allocator = gpu.memory_stats() or {}
    limit, used = allocator.get("bytes_limit"), allocator.get("bytes_in_use", 0)
    if limit is None or limit - used < 16 * 1024 ** 3:
        raise RuntimeError("smoke requires16GiB of free allocator allowance before initialization")
    query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=15, check=True)
    rows = [line.split(",") for line in query.stdout.splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 3:
        raise RuntimeError("smoke requires exactly one visible GPU in the physical memory query")
    uuid, free_mib, total_mib = (field.strip() for field in rows[0])
    free, total = int(free_mib) * 1024 ** 2, int(total_mib) * 1024 ** 2
    if not 0 <= free <= total or free < limit - used:
        raise RuntimeError("physical GPU memory cannot cover the remaining allocator allowance")
    return dict(allocator=allocator, physical=dict(uuid=uuid, free_bytes=free, total_bytes=total))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new integration-smoke artifact directory")
    parser.add_argument("--mode", choices=("b0", "attention", "static", "dynamic"), default="attention")
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 256 or not 1 <= args.num_envs <= 2 or not 2 <= args.capacity <= 256:
        parser.error("smoke bounds: steps<=256, environments<=2, capacity in2..256")
    config = dict(vars(args), source=str(args.source), out=str(args.out), purpose="integration_smoke",
                  world_model_training=False, imagination_training=False, exact_resume=False,
                  model=dict(context_dim=256, event_dim=1299, reader_dim=128, num_actions=17),
                  ppo=dict(gamma=.925, gae_lambda=.625, learning_rate=.00045, adam_eps=1e-5,
                           max_gradient_norm=.5, forecast_coef=.1, updates=1,
                           target_normalization="none; smoke differs from full ITC trainer"))
    if not args.execute:
        print(json.dumps(config, indent=2))
        return
    devices = jax.devices()
    if not any(d.platform == "gpu" for d in devices):
        raise RuntimeError("actual policy initialization and optimizer smoke require an approved GPU")
    from flax import nnx, serialization
    import optax
    from organism.envs.itc import make_itc_env
    from organism.models.itc_mantle import ITCMantleAgent, load_backbone
    gpu = next(d for d in devices if d.platform == "gpu")
    before = gpu_memory_preflight(gpu)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    config.update(source_revision=subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip(),
                  devices=[str(d) for d in devices], memory_before=before,
                  versions={p: importlib.metadata.version(p) for p in ("jax", "flax", "craftax", "optax", "distrax")})
    config["source_hashes"] = {str(p.relative_to(Path(__file__).parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parents[2].rglob("*.py")}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    backbone = load_backbone(args.source, rngs=nnx.Rngs(args.seed))
    agent = backbone if args.mode == "b0" else ITCMantleAgent(backbone, mode=args.mode, rngs=nnx.Rngs(args.seed + 1))
    infer = nnx.jit(_infer)
    env = make_itc_env()
    state = init_collector(agent, env, env.default_params, num_envs=args.num_envs, seed=args.seed, capacity=args.capacity)
    journal = EventReplayJournal(max_archive_bytes=64 * 1024 ** 2)
    data = collect_real(agent, env, env.default_params, journal, state, steps=args.steps,
                        memory_enabled=args.mode != "b0", policy=infer)
    adv, target = advantages(data)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    targets, mask = forecast_batch(data)
    memory = replay_memory(data, journal, args.capacity) if args.mode != "b0" else None
    def loss_fn(model):
        inputs = tuple(jnp.asarray(data[k]) for k in ("obs", "resets", "h0", "actions", "log_probs"))
        kwargs = {} if args.mode == "b0" else dict(memory=memory, forecast_targets=targets, forecast_mask=mask)
        return model.loss(*inputs, jnp.asarray(adv), jnp.asarray(target), **kwargs)
    optimizer = nnx.Optimizer(agent, optax.chain(optax.clip_by_global_norm(.5), optax.adam(.00045, eps=1e-5)))
    (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(agent)
    leaves = jax.tree.leaves(grads)
    if not bool(jnp.isfinite(loss)) or not all(bool(jnp.isfinite(x).all()) for x in leaves):
        raise FloatingPointError("PPO smoke loss or gradient is nonfinite")
    optimizer.update(grads=grads)
    params = nnx.state(agent, nnx.Param).to_pure_dict()
    (args.out / "weights.msgpack").write_bytes(serialization.msgpack_serialize(jax.device_get(params)))
    np.savez_compressed(args.out / "rollout.npz", **data, forecast_targets=np.asarray(targets), forecast_mask=np.asarray(mask))
    (args.out / "event_journal.json").write_text(json.dumps(journal.to_dict()))
    completed = data["episode_achievements"][data["done"]]
    score = None if not len(completed) else float(np.expm1(np.log1p(100. * completed.mean(0)).mean()))
    summary = dict(purpose="integration_smoke", mode=args.mode, real_interactions=args.steps * args.num_envs,
                   optimizer_updates=1, loss=float(loss), gradient_norm=float(optax.global_norm(grads)),
                   world_model_training=False, imagination_training=False, exact_resume=False,
                   completed_episodes=len(completed), cumulative_achievement_score=score,
                   journal_bytes=journal.retained_bytes, seconds=time.time() - started,
                   memory_after=gpu.memory_stats(), parameter_count=sum(x.size for x in jax.tree.leaves(params)),
                   metrics={k: float(jnp.mean(v)) for k, v in metrics.items()})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""PPO with a GRU policy for Craftax-Classic symbolic (SPEC_v3.md Stage 1, standard track).

PureJaxRL-style: the whole run (rollouts and updates) is one jitted function, vmapped over seeds.
Every finished training episode within the step budget counts toward the Crafter score (section 3.2).
Per update, the run logs: finished episodes, achievement unlock counts over finished episodes, return and
length sums. Success rates over the run = counts summed over updates / episodes summed over updates.

Peak GPU memory per seed: rollout buffer N_ENVS x T x (obs 1345 floats + small) x 4 B
(48 x 96 x 1345 x 4 B = 25 MB) plus params (~1.1M floats) and optimizer state. Seeds multiply this.

Usage (on the box):  python -m organism.train.ppo --seeds 3 --out results/stage1/default
"""
import argparse
import functools
import json
import os
import time
from dataclasses import asdict, dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from organism.envs.craftax_wrappers import N_ACH, OrganismConfig, OrganismEnv
from organism.eval.crafter_metrics import crafter_score, reward_percent


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 1_000_000
    n_envs: int = 48
    n_steps: int = 96
    epochs: int = 4
    n_minibatches: int = 8
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.8
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: int = 256
    track: str = "standard"
    reward_key: str = "r_std"


class ScannedGRU(nn.Module):
    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, h, x):
        ins, resets = x
        h = jnp.where(resets[:, None], jnp.zeros_like(h), h)
        h, y = nn.GRUCell(features=ins.shape[-1])(h, ins)
        return h, y


class ActorCriticGRU(nn.Module):
    n_actions: int
    hidden: int = 256

    @nn.compact
    def __call__(self, h, x):
        obs, resets = x
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(obs))
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(e))
        h, e = ScannedGRU()(h, (e, resets))
        a = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(2.0), bias_init=constant(0.0))(e))
        logits = nn.Dense(self.n_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(a)
        v = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(2.0), bias_init=constant(0.0))(e))
        v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v)
        return h, logits, v.squeeze(-1)


def make_train(cfg: PPOConfig, env_cfg: OrganismConfig):
    env = OrganismEnv(env_cfg)
    n_updates = cfg.total_steps // (cfg.n_envs * cfg.n_steps)
    mb_envs = cfg.n_envs // cfg.n_minibatches
    net = ActorCriticGRU(17, cfg.hidden)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.n_minibatches * cfg.epochs)) / n_updates
        return cfg.lr * frac if cfg.anneal_lr else cfg.lr

    def train(rng):
        rng, k_init, k_env = jax.random.split(rng, 3)
        (obs0, _), st0 = jax.vmap(env.reset)(jax.random.split(k_env, cfg.n_envs))
        h0 = jnp.zeros((cfg.n_envs, cfg.hidden))
        params = net.init(k_init, h0, (obs0[None], jnp.zeros((1, cfg.n_envs), bool)))
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr_schedule, eps=1e-5))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)

        def update(carry, _):
            ts, st, obs, done, h, rng = carry
            h_start = h

            def env_step(c, _):
                ts, st, obs, done, h, rng = c
                rng, k_a, k_s = jax.random.split(rng, 3)
                h, logits, v = net.apply(ts.params, h, (obs[None], done[None]))
                logits, v = logits[0], v[0]
                a = jax.random.categorical(k_a, logits)
                logp = jax.nn.log_softmax(logits)[jnp.arange(cfg.n_envs), a]
                (obs2, _), st2, info = jax.vmap(env.step, (0, 0, 0))(jax.random.split(k_s, cfg.n_envs), st, a)
                r = info[cfg.reward_key]
                d = info["done"]
                tr = dict(obs=obs, done=done, a=a, v=v, logp=logp, r=r, d=d)
                deficit = jnp.round((1.0 - info["body"]) * 9).sum(-1).astype(jnp.int32)
                log = dict(n_eps=d.sum(), ach=(info["ep_achievements"] & d[:, None]).sum(0),
                           ret=(info["ep_return_std"] * d).sum(), length=(info["ep_length"] * d).sum(),
                           deficit_hist=jax.nn.one_hot(deficit, 37).sum(0),
                           causes=jax.nn.one_hot(info["cause"], 8).sum(0), died=info["died"].sum(),
                           asleep_death=info["asleep_at_death"].sum(), dark_death=info["dark_at_death"].sum())
                return (ts, st2, obs2, d, h, rng), (tr, log)

            (ts, st, obs, done, h, rng), (tr, log) = jax.lax.scan(
                env_step, (ts, st, obs, done, h, rng), None, cfg.n_steps)
            _, _, v_last = net.apply(ts.params, h, (obs[None], done[None]))
            v_last = v_last[0]

            def gae(c, t):
                adv, nv = c
                delta = t["r"] + cfg.gamma * nv * (1 - t["d"]) - t["v"]
                adv = delta + cfg.gamma * cfg.gae_lambda * (1 - t["d"]) * adv
                return (adv, t["v"]), adv

            _, advs = jax.lax.scan(gae, (jnp.zeros_like(v_last), v_last), tr, reverse=True)
            targets = advs + tr["v"]

            def epoch(c, _):
                ts, rng = c
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, cfg.n_envs)
                shuf = (jnp.take(h_start, perm, 0), jax.tree.map(lambda x: jnp.take(x, perm, 1), tr),
                        jnp.take(advs, perm, 1), jnp.take(targets, perm, 1))
                mbs = (shuf[0].reshape(cfg.n_minibatches, mb_envs, -1),
                       jax.tree.map(lambda x: jnp.swapaxes(x.reshape(x.shape[0], cfg.n_minibatches, mb_envs, *x.shape[2:]), 0, 1), shuf[1]),
                       jnp.swapaxes(shuf[2].reshape(cfg.n_steps, cfg.n_minibatches, mb_envs), 0, 1),
                       jnp.swapaxes(shuf[3].reshape(cfg.n_steps, cfg.n_minibatches, mb_envs), 0, 1))

                def mb_step(ts, mb):
                    h_mb, t, adv, tgt = mb

                    def loss_fn(p):
                        _, logits, v = net.apply(p, h_mb, (t["obs"], t["done"]))
                        logp_all = jax.nn.log_softmax(logits)
                        logp = jnp.take_along_axis(logp_all, t["a"][..., None], -1)[..., 0]
                        ratio = jnp.exp(logp - t["logp"])
                        an = (adv - adv.mean()) / (adv.std() + 1e-8)
                        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * an).mean()
                        v_clip = t["v"] + jnp.clip(v - t["v"], -cfg.clip, cfg.clip)
                        vl = 0.5 * jnp.maximum((v - tgt) ** 2, (v_clip - tgt) ** 2).mean()
                        ent = -(jnp.exp(logp_all) * logp_all).sum(-1).mean()
                        return pg + cfg.vf_coef * vl - cfg.ent_coef * ent, (pg, vl, ent)

                    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=grads), aux

                ts, aux = jax.lax.scan(mb_step, ts, mbs)
                return (ts, rng), aux

            (ts, rng), aux = jax.lax.scan(epoch, (ts, rng), None, cfg.epochs)
            log = jax.tree.map(lambda x: x.sum(0), log)
            log["ent"] = aux[2].mean()
            return (ts, st, obs, done, h, rng), log

        carry = (ts, st0, obs0, jnp.zeros(cfg.n_envs, bool), h0, rng)
        _, logs = jax.lax.scan(update, carry, None, n_updates)
        return logs

    return train, n_updates


def summarize(logs, cfg):
    """logs: dict of arrays with leading axes (seeds, updates). Returns per-seed success rates and scores."""
    n_eps = logs["n_eps"].sum(1)                       # (seeds,)
    rates = 100.0 * logs["ach"].sum(1) / np.maximum(n_eps[:, None], 1)
    scores = crafter_score(rates)
    rew = reward_percent(rates)
    per_update_steps = cfg.n_envs * cfg.n_steps
    return dict(
        n_seeds=int(rates.shape[0]), episodes_per_seed=n_eps.tolist(),
        score_per_seed=scores.tolist(), score_mean=float(scores.mean()), score_std=float(scores.std()),
        reward_pct_per_seed=rew.tolist(), reward_pct_mean=float(rew.mean()), reward_pct_std=float(rew.std()),
        success_rates_mean=rates.mean(0).tolist(),
        mean_episode_length=float(logs["length"].sum() / max(n_eps.sum(), 1)),
        mean_episode_return=float(logs["ret"].sum() / max(n_eps.sum(), 1)),
        deficit_hist=logs["deficit_hist"].sum((0, 1)).tolist() if "deficit_hist" in logs else None,
        steps=int(logs["n_eps"].shape[1] * per_update_steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    for f, v in asdict(PPOConfig()).items():
        ap.add_argument(f"--{f}", type=type(v) if not isinstance(v, bool) else (lambda s: s.lower() == "true"), default=v)
    args = ap.parse_args()
    cfg = PPOConfig(**{k: getattr(args, k) for k in asdict(PPOConfig())})
    env_cfg = OrganismConfig(track=cfg.track)
    train, n_updates = make_train(cfg, env_cfg)
    os.makedirs(args.out, exist_ok=True)
    rngs = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
    t0 = time.time()
    fn = jax.jit(jax.vmap(train))
    compiled = fn.lower(rngs).compile()
    t1 = time.time()
    logs = jax.block_until_ready(compiled(rngs))
    t2 = time.time()
    logs = jax.tree.map(np.asarray, logs)
    np.savez_compressed(f"{args.out}/logs.npz", **logs)
    summ = summarize(logs, cfg)
    summ.update(config=asdict(cfg), seed0=args.seed0, n_updates=n_updates,
                compile_s=t1 - t0, run_s=t2 - t1, gpu_seconds_per_1M_steps_per_seed=(t2 - t1) / args.seeds * 1e6 / summ["steps"])
    json.dump(summ, open(f"{args.out}/summary.json", "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("score_mean", "score_std", "reward_pct_mean", "reward_pct_std",
                                            "mean_episode_length", "compile_s", "run_s", "n_seeds")}))


if __name__ == "__main__":
    main()

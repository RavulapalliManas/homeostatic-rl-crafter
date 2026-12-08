"""Stage 3a: PPO with the world-model core (SPEC_v3.md sections 5.7, 10 Line B step 3), standard track.

The agent's recurrent state is the world model's PFC state h (organism/models/world_model.py). The policy and
value heads read h. The world model trains jointly with PPO on the same rollouts: next-step block class
(cross-entropy over the 17-class codebook), mob presence (binary), body change (MSE) and achievement events
(binary), deep-supervised over the K loops. Perception freezes at t_freeze environment steps.

No imagination or planning yet (Stage 3b, 3c). After training, the world model is scored on fresh rollouts of
the final policy: one-step and 8-step open-loop accuracy of predicted cells, against the copy baseline
(predict that no cell changes), on all cells and on the cells that changed.

Peak GPU memory per seed: rollout buffer 48 x 96 x 1,345 floats (25 MB); minibatch forward keeps
96 x 6 x K x 63 x 21 prediction floats (3 MB) plus 2K block activations of 66 x 256 per step for backprop
(96 x 6 x 8 x 66 x 256 x 4 B = 0.5 GB). Seeds multiply this.
"""
import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from organism.envs.craftax_wrappers import BODY, OrganismConfig, OrganismEnv
from organism.models.world_model import (
    NO_ACTION, N_BLOCK, WMCore, cell_targets, cells_from_prediction, split_symbolic)
from organism.train.ppo import summarize


@dataclass(frozen=True)
class WMConfig:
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
    K: int = 4
    wm_coef: float = 1.0
    t_freeze: int = 200_000
    eval_envs: int = 64
    eval_steps: int = 300


def body_of(obs):
    return obs[..., BODY].astype(jnp.float32) * 10.0     # game units 0..9


def make_train(cfg: WMConfig):
    env = OrganismEnv(OrganismConfig(track="standard"))
    per_update = cfg.n_envs * cfg.n_steps
    n_updates = cfg.total_steps // per_update
    mb = cfg.n_envs // cfg.n_minibatches
    net = WMCore(K=cfg.K)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.n_minibatches * cfg.epochs)) / n_updates
        return cfg.lr * frac if cfg.anneal_lr else cfg.lr

    def encode(p, h, obs, a_prev, frozen):
        cells, extras = split_symbolic(obs)
        return net.apply(p, h, cells, extras, a_prev, frozen, method=WMCore.encode)

    def heads(p, h):
        return net.apply(p, h, method=WMCore.heads)

    def predict(p, x, h, a):
        return net.apply(p, x, h, a, method=WMCore.predict)

    def train(rng):
        rng, k_init, k_env = jax.random.split(rng, 3)
        (obs0, _), st0 = jax.vmap(env.reset)(jax.random.split(k_env, cfg.n_envs))
        h0 = jnp.zeros((cfg.n_envs, 256))
        c0, e0 = split_symbolic(obs0)
        a0 = jnp.full(cfg.n_envs, NO_ACTION)
        params = net.init(k_init, h0, c0, e0, a0, jnp.zeros(cfg.n_envs, jnp.int32))
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr_schedule, eps=1e-5))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)

        def update(carry, upd_i):
            ts, st, obs, done, h, a_prev, rng = carry
            frozen = upd_i * per_update >= cfg.t_freeze
            h_start = h

            def env_step(c, _):
                st, obs, done, h, a_prev, rng = c
                rng, k_a, k_s = jax.random.split(rng, 3)
                h = jnp.where(done[:, None], 0.0, h)
                a_prev = jnp.where(done, NO_ACTION, a_prev)
                h2, _ = encode(ts.params, h, obs, a_prev, frozen)
                logits, v = heads(ts.params, h2)
                a = jax.random.categorical(k_a, logits)
                logp = jax.nn.log_softmax(logits)[jnp.arange(cfg.n_envs), a]
                (obs2, _), st2, info = jax.vmap(env.step)(jax.random.split(k_s, cfg.n_envs), st, a)
                d = info["done"]
                tr = dict(obs=obs, done=done, a_prev=a_prev, a=a, v=v, logp=logp, r=info["r_std"], d=d,
                          events=info["events"].astype(jnp.float32))
                deficit = jnp.round((1.0 - info["body"]) * 9).sum(-1).astype(jnp.int32)
                log = dict(n_eps=d.sum(), ach=(info["ep_achievements"] & d[:, None]).sum(0),
                           ret=(info["ep_return_std"] * d).sum(), length=(info["ep_length"] * d).sum(),
                           deficit_hist=jax.nn.one_hot(deficit, 37).sum(0))
                return (st2, obs2, d, h2, a, rng), (tr, log)

            (st, obs, done, h, a_prev, rng), (tr, log) = jax.lax.scan(
                env_step, (st, obs, done, h, a_prev, rng), None, cfg.n_steps)
            hl = jnp.where(done[:, None], 0.0, h)
            h_last, _ = encode(ts.params, hl, obs, jnp.where(done, NO_ACTION, a_prev), frozen)
            _, v_last = heads(ts.params, h_last)

            def gae(c, t):
                adv, nv = c
                delta = t["r"] + cfg.gamma * nv * (1 - t["d"]) - t["v"]
                adv = delta + cfg.gamma * cfg.gae_lambda * (1 - t["d"]) * adv
                return (adv, t["v"]), adv

            _, advs = jax.lax.scan(gae, (jnp.zeros_like(v_last), v_last), tr, reverse=True)
            targets = advs + tr["v"]

            def seq_forward(p, h0, t):
                def f(h, x):
                    h = jnp.where(x["done"][:, None], 0.0, h)
                    h2, xe = encode(p, h, x["obs"], x["a_prev"], frozen)
                    logits, v = heads(p, h2)
                    cells, body, ach = predict(p, xe, h2, x["a"])
                    return h2, (logits, v, cells, body, ach)
                _, out = jax.lax.scan(f, h0, t)
                return out

            def wm_loss(cells, body, ach, t):
                """Targets from step t+1 of the same sequence; masked where the episode ended at t.
                cells (T, K, mb, 63, 21), body (T, K, mb, 4), ach (T, K, mb, 22)."""
                blk, mob = cell_targets(split_symbolic(t["obs"][1:])[0])       # (T-1, mb, 63), (T-1, mb, 63, 4)
                valid = 1.0 - t["d"][:-1]                                        # (T-1, mb)
                lg = jnp.moveaxis(cells[:-1], 1, 0)                              # (K, T-1, mb, 63, 21)
                ce = -jnp.take_along_axis(jax.nn.log_softmax(lg[..., :N_BLOCK]), blk[None, ..., None], -1)[..., 0]
                mob_l = optax.sigmoid_binary_cross_entropy(lg[..., N_BLOCK:], mob[None]).sum(-1)
                dbody = body_of(t["obs"][1:]) - body_of(t["obs"][:-1])
                body_l = ((jnp.moveaxis(body[:-1], 1, 0) - dbody[None]) ** 2).mean(-1)
                ach_l = optax.sigmoid_binary_cross_entropy(jnp.moveaxis(ach[:-1], 1, 0), t["events"][:-1][None]).mean(-1)
                per = ce.mean(-1) + mob_l.mean(-1) + body_l + ach_l                # (K, T-1, mb)
                tot = (per * valid[None]).sum() / (valid.sum() * cfg.K + 1e-8)
                acc = ((jnp.argmax(lg[-1][..., :N_BLOCK], -1) == blk).mean(-1) * valid).sum() / (valid.sum() + 1e-8)
                return tot, acc

            def epoch(c, _):
                ts, rng = c
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, cfg.n_envs)
                hs = jnp.take(h_start, perm, 0).reshape(cfg.n_minibatches, mb, -1)
                sh = lambda x: jnp.swapaxes(jnp.take(x, perm, 1).reshape(x.shape[0], cfg.n_minibatches, mb, *x.shape[2:]), 0, 1)
                mbs = (hs, jax.tree.map(sh, tr), sh(advs), sh(targets))

                def mb_step(ts, m_):
                    h_mb, t, adv, tgt = m_

                    def loss_fn(p):
                        logits, v, cells, body, ach = seq_forward(p, h_mb, t)
                        lp_all = jax.nn.log_softmax(logits)
                        logp = jnp.take_along_axis(lp_all, t["a"][..., None], -1)[..., 0]
                        ratio = jnp.exp(logp - t["logp"])
                        an = (adv - adv.mean()) / (adv.std() + 1e-8)
                        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * an).mean()
                        vc = t["v"] + jnp.clip(v - t["v"], -cfg.clip, cfg.clip)
                        vl = 0.5 * jnp.maximum((v - tgt) ** 2, (vc - tgt) ** 2).mean()
                        ent = -(jnp.exp(lp_all) * lp_all).sum(-1).mean()
                        wl, acc = wm_loss(cells, body, ach, t)
                        return pg + cfg.vf_coef * vl - cfg.ent_coef * ent + cfg.wm_coef * wl, (wl, acc)

                    (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=g), aux

                ts, aux = jax.lax.scan(mb_step, ts, mbs)
                return (ts, rng), aux

            (ts, rng), aux = jax.lax.scan(epoch, (ts, rng), None, cfg.epochs)
            log = jax.tree.map(lambda x: x.sum(0), log)
            log.update(wm_loss=aux[0].mean(), wm_acc=aux[1].mean())
            return (ts, st, obs, done, h, a_prev, rng), log

        carry = (ts, st0, obs0, jnp.zeros(cfg.n_envs, bool), h0, a0, rng)
        (ts, *_), logs = jax.lax.scan(update, carry, jnp.arange(n_updates))
        return ts.params, logs

    def evaluate_wm(params, rng):
        """Fresh rollouts of the final policy; one-step and 8-step open-loop cell accuracy vs the copy baseline."""
        n, T = cfg.eval_envs, cfg.eval_steps
        k0, k1 = jax.random.split(rng)
        (obs, _), st = jax.vmap(env.reset)(jax.random.split(k0, n))

        def step(c, k):
            st, obs, done, h, a_prev = c
            ka, ks = jax.random.split(k)
            h = jnp.where(done[:, None], 0.0, h)
            a_prev = jnp.where(done, NO_ACTION, a_prev)
            h2, x = encode(params, h, obs, a_prev, True)
            logits, _ = heads(params, h2)
            a = jax.random.categorical(ka, logits)
            (obs2, _), st2, info = jax.vmap(env.step)(jax.random.split(ks, n), st, a)
            return (st2, obs2, info["done"], h2, a), dict(obs=obs, h=h, a_prev=a_prev, a=a, d=info["done"])

        c0 = (st, obs, jnp.zeros(n, bool), jnp.zeros((n, 256)), jnp.full(n, NO_ACTION))
        _, R = jax.lax.scan(step, c0, jax.random.split(k1, T))
        blk_true = cell_targets(split_symbolic(R["obs"])[0])[0]             # (T, n, 63)

        def rollout_from(t0):
            """Open-loop 8 steps from t0: the model's own predicted cells are fed back; true actions and extras."""
            h = R["h"][t0]
            h, x = encode(params, h, R["obs"][t0], R["a_prev"][t0], True)
            preds = []
            for k in range(8):
                cells, _, _ = predict(params, x, h, R["a"][t0 + k])
                pc = cells[-1]
                preds.append(jnp.argmax(pc[..., :N_BLOCK], -1))
                fed = cells_from_prediction(pc)
                extras = split_symbolic(R["obs"][t0 + k + 1])[1]
                h, x = net.apply(params, h, fed, extras, R["a"][t0 + k], True, method=WMCore.encode)
            return jnp.stack(preds)                                          # (8, n, 63)

        starts = jnp.arange(10, T - 10, 20)
        P = jax.vmap(rollout_from)(starts)                                   # (S, 8, n, 63)
        out = {}
        for k in range(8):
            truth = blk_true[starts + k + 1]                                  # (S, n, 63)
            base = blk_true[starts]
            ended = jnp.stack([R["d"][starts + j] for j in range(k + 1)]).any(0)   # (S, n)
            m = (~ended)[..., None] & jnp.ones_like(truth, bool)
            changed = m & (truth != base)
            acc = ((P[:, k] == truth) & m).sum() / m.sum()
            acc_ch = ((P[:, k] == truth) & changed).sum() / jnp.maximum(changed.sum(), 1)
            copy = ((base == truth) & m).sum() / m.sum()
            out[k + 1] = dict(acc=acc, acc_changed=acc_ch, copy_acc=copy, frac_changed=changed.sum() / m.sum())
        return out

    return train, evaluate_wm, n_updates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    for f, v in asdict(WMConfig()).items():
        ap.add_argument(f"--{f}", type=type(v) if not isinstance(v, bool) else (lambda s: s.lower() == "true"), default=v)
    args = ap.parse_args()
    cfg = WMConfig(**{k: getattr(args, k) for k in asdict(WMConfig())})
    train, evaluate_wm, n_updates = make_train(cfg)
    os.makedirs(args.out, exist_ok=True)
    rngs = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
    t0 = time.time()
    params, logs = jax.block_until_ready(jax.jit(jax.vmap(train))(rngs))
    t1 = time.time()
    ev = jax.jit(jax.vmap(evaluate_wm))(params, jax.random.split(jax.random.PRNGKey(99), args.seeds))
    ev = jax.tree.map(lambda x: np.asarray(x).tolist(), ev)
    logs = jax.tree.map(np.asarray, logs)
    np.savez_compressed(f"{args.out}/logs.npz", **logs)

    class C:  # summarize() reads n_envs and n_steps
        n_envs, n_steps = cfg.n_envs, cfg.n_steps
    s = summarize(logs, C)
    s.update(config=asdict(cfg), seed0=args.seed0, n_updates=n_updates, train_wall_s=t1 - t0,
             wm_eval=ev, wm_train_acc_last=logs["wm_acc"][:, -10:].mean(1).tolist())
    json.dump(s, open(f"{args.out}/summary.json", "w"), indent=1)
    print(json.dumps(dict(score_mean=s["score_mean"], score_std=s["score_std"], reward_pct=s["reward_pct_mean"],
                          wm_1step=[ev[1]["acc"], ev[1]["acc_changed"], ev[1]["copy_acc"]],
                          wm_8step=[ev[8]["acc"], ev[8]["acc_changed"], ev[8]["copy_acc"]],
                          train_wall_s=t1 - t0)), flush=True)


if __name__ == "__main__":
    main()

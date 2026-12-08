"""Line A trainer: the Stage 1 network plus the organism wrappers (SPEC_v3.md sections 9.1, 9.3, 10 Line A).

Differences from the Stage 1 trainer (organism/train/ppo.py):
- Observation: the 1,329-float organism view goes through the encoder and GRU; the body vector (4) enters
  the policy and value heads only, so the price is a cheap one-unit difference of the local value head.
- Two value heads: V_loc on r_loc = -D(b) (+ gamma * V(dead) at death), gamma_loc 0.99; V_glob on
  omega * r_glob, gamma_glob 0.997. Advantage = A_loc + A_glob.
- Price pi (section 4.2): one-unit backward differences of V_loc, blended with the myopic prior by zeta;
  zeta ramps on price signal-to-noise (mean |pi_V| / RMSE of V_loc against its lambda-returns on the fresh
  rollout, before the update). lambda = ||pi||_1.
- In Line A the price reaches decisions only through exploration temperature tau = tau0 / (1 + lambda / lam_ref).
  pricing="off" replaces lambda by the constant lam_bar in that rule.
- omega_mode "fixed" (default) or "price" (omega0 / (1 + lambda / lam_ref), the ablation).
- Cross-evaluation (section 9.1): the run is split into n_evals segments; after each segment the current
  policy plays one episode per evaluation environment under every evaluation pressure (omega fixed, no
  subsidy, organism view), capped at eval_cap steps. Outcome per condition: Crafter score and reward % over
  those episodes, mean lifespan.

Peak GPU memory per seed: rollout buffer n_envs x n_steps x (1,329 + 4) floats x 4 B (48 x 96 x 1,333 x 4 B
= 25 MB) plus params; evaluation holds eval_envs states (128 x ~40 KB). Seeds multiply this.
"""
import argparse
import functools
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from organism.body.drive import UNIT, drive
from organism.envs.craftax_wrappers import N_ACH, OrganismConfig, OrganismEnv
from organism.eval.crafter_metrics import crafter_score, reward_percent
from organism.train.ppo import ScannedGRU


@dataclass(frozen=True)
class LineAConfig:
    total_steps: int = 1_000_000
    n_envs: int = 48
    n_steps: int = 96
    epochs: int = 4
    n_minibatches: int = 8
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma_loc: float = 0.99
    gamma_glob: float = 0.997
    gae_lambda: float = 0.8
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: int = 256
    # organism
    pressure: float = 1.0
    omega0: float = 1.0
    omega_mode: str = "fixed"          # "fixed" or "price"
    pricing: str = "on"                # "on" or "off"
    lam_ref: float = 10.0
    lam_bar: float = 10.0              # constant used when pricing is off
    tau0: float = 1.0
    snr_lo: float = 1.0
    snr_hi: float = 3.0
    learned_price: bool = False        # Line A: False pins zeta at 0 (drive-based price), as decided 27 Sep
    clamp_health: bool = False
    subsidy: bool = False
    t_wean: float = 2000.0
    # cross-evaluation
    n_evals: int = 8
    eval_pressures: tuple = (0.5, 2.0)
    eval_envs: int = 128
    eval_cap: int = 1000
    # yoked-lifespan control: npz with "cdf" (n_windows, n_bins) and "edges" (n_bins + 1) from a pressure arm
    yoke_file: str = ""
    yoke_window: int = 25_000


LIFE_EDGES = np.concatenate([np.zeros(1), np.logspace(0, 4, 64)])   # 65 edges, 64 lifespan bins up to 10,000 steps


def sample_lifespans(key, cdf, edges, n):
    """Draw n lifespans from a binned distribution (cdf over bins, bin edges): pick a bin, then uniform inside it."""
    k1, k2 = jax.random.split(key)
    b = jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(k1, (n,))), cdf.shape[0] - 1)
    lo, hi = edges[b], edges[b + 1]
    return jnp.maximum(jnp.floor(lo + (hi - lo) * jax.random.uniform(k2, (n,))), 1).astype(jnp.int32)


def yoke_from_logs(logs_npz, per_update, window=25_000):
    """Pressure-arm logs.npz -> per-window lifespan CDFs (pooled over seeds). Empty windows copy the previous one."""
    hist = np.load(logs_npz)["life_hist"]                      # (seeds, updates, 64)
    n_upd = hist.shape[1]
    win = (np.arange(n_upd) * per_update) // window
    cdfs = []
    for w in range(win.max() + 1):
        hw = hist[:, win == w].sum((0, 1))
        cdfs.append(np.cumsum(hw) / hw.sum() if hw.sum() > 0 else cdfs[-1])
    return np.stack(cdfs), LIFE_EDGES


class Encoder(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, h, x):
        view, resets = x
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(view))
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(e))
        return ScannedGRU()(h, (e, resets))


class Heads(nn.Module):
    n_actions: int
    hidden: int

    @nn.compact
    def __call__(self, e, body):
        z = jnp.concatenate([e, body], -1)
        dense = lambda n, g: nn.Dense(n, kernel_init=orthogonal(g), bias_init=constant(0.0))
        logits = dense(self.n_actions, 0.01)(nn.relu(dense(self.hidden, 2.0)(z)))
        vl = dense(1, 1.0)(nn.relu(dense(self.hidden, 2.0)(z)))[..., 0]
        vg = dense(1, 1.0)(nn.relu(dense(self.hidden, 2.0)(z)))[..., 0]
        return logits, vl, vg


class OrganismNet(nn.Module):
    """Encoder (view -> GRU) and heads (GRU output + body -> policy, V_loc, V_glob)."""
    n_actions: int
    hidden: int = 256

    def setup(self):
        self.enc = Encoder(self.hidden)
        self.hd = Heads(self.n_actions, self.hidden)

    def __call__(self, h, x):          # x = (view, body, resets); returns (h, GRU output)
        return self.enc(h, (x[0], x[2]))

    def heads(self, e, body):
        return self.hd(e, body)

    def all(self, h, x):
        h, e = self.enc(h, (x[0], x[2]))
        return h, self.hd(e, x[1])


def make_train(cfg: LineAConfig):
    env_cfg = OrganismConfig(track="organism", pressure=cfg.pressure, omega0=cfg.omega0, gamma_loc=cfg.gamma_loc,
                             clamp_health=cfg.clamp_health, subsidy=cfg.subsidy, t_wean=cfg.t_wean)
    env = OrganismEnv(env_cfg)
    eval_envs = [OrganismEnv(OrganismConfig(track="organism", pressure=p, omega0=cfg.omega0, gamma_loc=cfg.gamma_loc))
                 for p in cfg.eval_pressures]
    w = env.w
    per_update = cfg.n_envs * cfg.n_steps
    n_updates = cfg.total_steps // per_update
    seg_updates = n_updates // cfg.n_evals
    mb_envs = cfg.n_envs // cfg.n_minibatches
    net = OrganismNet(17, cfg.hidden)
    life_edges = jnp.asarray(LIFE_EDGES)
    if cfg.yoke_file:
        yk = np.load(cfg.yoke_file)
        yoke_cdf, yoke_edges = jnp.asarray(yk["cdf"]), jnp.asarray(yk["edges"])

    def draw_cut(key, window, n):
        return sample_lifespans(key, yoke_cdf[jnp.minimum(window, yoke_cdf.shape[0] - 1)], yoke_edges, n)

    def heads(params, e, body):
        return net.apply(params, e, body, method=OrganismNet.heads)

    def price_from(params, e, body, zeta, v_scale):
        """e: (..., hidden) GRU output, body: (..., 4). Returns pi (..., 4), pi_V (..., 4), lambda (...)."""
        down = body >= UNIT - 1e-6
        step = jnp.where(down, -UNIT, UNIT)                                   # (..., 4)
        eye = jnp.eye(4)
        b_shift = body[..., None, :] + eye * step[..., None, :]               # (..., 4, 4)
        e_rep = jnp.broadcast_to(e[..., None, :], (*e.shape[:-1], 4, e.shape[-1]))
        _, v0, _ = heads(params, e, body)
        _, v1, _ = heads(params, e_rep, b_shift)
        dV = jnp.where(down, v0[..., None] - v1, v1 - v0[..., None]) * v_scale   # heads learn normalized returns
        d0 = jax.vmap(lambda b: drive(b, w, 2.0))(body.reshape(-1, 4)).reshape(body.shape[:-1])
        d1 = jax.vmap(lambda b: drive(b, w, 2.0))(b_shift.reshape(-1, 4)).reshape(b_shift.shape[:-1])
        pi0 = jnp.where(down, d1 - d0[..., None], d0[..., None] - d1) / (1.0 - cfg.gamma_loc)
        pi = jnp.maximum((1.0 - zeta) * pi0 + zeta * jax.lax.stop_gradient(dV), 0.0)
        return pi, dV, pi.sum(-1)

    def temperature(lam):
        lam_used = lam if cfg.pricing == "on" else jnp.full_like(lam, cfg.lam_bar)
        return cfg.tau0 / (1.0 + lam_used / cfg.lam_ref)

    def omega(lam):
        return cfg.omega0 / (1.0 + lam / cfg.lam_ref) if cfg.omega_mode == "price" else jnp.full_like(lam, cfg.omega0)

    def policy_step(params, h, view, body, done, zeta, v_scale, key):
        h, e = net.apply(params, h, (view[None], body[None], done[None]))
        e = e[0]
        logits, vl, vg = heads(params, e, body)
        pi, dV, lam = price_from(params, e, body, zeta, v_scale)
        tau = temperature(lam)
        lp = jax.nn.log_softmax(logits / tau[:, None])
        a = jax.random.categorical(key, lp)
        return h, a, lp[jnp.arange(a.shape[0]), a], vl, vg, lam, dV, tau

    def evaluate(params, zeta, v_scale, key):
        """One episode per eval environment under each eval pressure, capped at eval_cap steps."""
        out = []
        for i, eenv in enumerate(eval_envs):
            k = jax.random.fold_in(key, i)
            (view, body), st = jax.vmap(eenv.reset)(jax.random.split(k, cfg.eval_envs))
            h = jnp.zeros((cfg.eval_envs, cfg.hidden))

            def step(c, kk):
                st, view, body, h, alive, ach, life = c
                ka, ks = jax.random.split(kk)
                h, a, _, _, _, _, _, _ = policy_step(params, h, view, body, ~alive, zeta, v_scale, ka)
                (view2, body2), st2, info = jax.vmap(eenv.step)(jax.random.split(ks, cfg.eval_envs), st, a)
                ach = jnp.where(alive[:, None], ach | info["events"], ach)
                life = life + alive
                alive = alive & ~info["done"]
                return (st2, view2, body2, h, alive, ach, life), None

            init = (st, view, body, h, jnp.ones(cfg.eval_envs, bool), jnp.zeros((cfg.eval_envs, N_ACH), bool),
                    jnp.zeros(cfg.eval_envs, jnp.int32))
            (_, _, _, _, alive, ach, life), _ = jax.lax.scan(step, init, jax.random.split(k, cfg.eval_cap))
            rates = 100.0 * ach.mean(0)
            out.append(dict(rates=rates, life=life.mean(), still_alive=alive.mean()))
        return jax.tree.map(lambda *x: jnp.stack(x), *out)

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.n_minibatches * cfg.epochs)) / n_updates
        return cfg.lr * frac if cfg.anneal_lr else cfg.lr

    def train(rng):
        rng, k_init, k_env = jax.random.split(rng, 3)
        (view0, body0), st0 = jax.vmap(env.reset)(jax.random.split(k_env, cfg.n_envs))
        h0 = jnp.zeros((cfg.n_envs, cfg.hidden))
        params = net.init(k_init, h0, (view0[None], body0[None], jnp.zeros((1, cfg.n_envs), bool)),
                          method=OrganismNet.all)
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr_schedule, eps=1e-5))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)

        def update(carry, _):
            ts, st, view, body, done, h, zeta, rng, rn, cut, upd_i = carry
            window = (upd_i * per_update) // cfg.yoke_window
            h_start = h
            v_scale = jnp.sqrt(rn["s_l"][2])

            def env_step(c, _):
                ts, st, view, body, done, h, rng, cut = c
                rng, k_a, k_s, k_c = jax.random.split(rng, 4)
                h, a, logp, vl, vg, lam, dV, tau = policy_step(ts.params, h, view, body, done, zeta, v_scale, k_a)
                force = (st.env.timestep + 1 >= cut) if cfg.yoke_file else jnp.zeros(cfg.n_envs, bool)
                (view2, body2), st2, info = jax.vmap(env.step, (0, 0, 0, None, 0))(
                    jax.random.split(k_s, cfg.n_envs), st, a, 0.0, force)
                d = info["done"]
                if cfg.yoke_file:
                    cut = jnp.where(d, draw_cut(k_c, window, cfg.n_envs), cut)
                tr = dict(view=view, body=body, done=done, a=a, vl=vl, vg=vg, logp=logp, tau=tau,
                          rl=info["r_loc"], rg=omega(lam) * info["r_glob"], d=d,
                          trunc=info["timeout"].astype(jnp.float32))
                deficit = jnp.round((1.0 - body) * 9).sum(-1).astype(jnp.int32)
                log = dict(n_eps=d.sum(), died=info["died"].sum(), ach=(info["ep_achievements"] & d[:, None]).sum(0),
                           length=(info["ep_length"] * d).sum(), lam=lam.mean(), tau=tau.mean(), D=info["D"].mean(),
                           absdV=jnp.abs(dV).sum(-1).mean(), sleep=st.env.is_sleeping.mean(),
                           deficit_hist=jax.nn.one_hot(deficit, 37).sum(0),
                           causes=jax.nn.one_hot(info["cause"], 8).sum(0),
                           asleep_death=info["asleep_at_death"].sum(), dark_death=info["dark_at_death"].sum(),
                           life_hist=(jax.nn.one_hot(jnp.clip(jnp.searchsorted(life_edges, info["ep_length"], side="right") - 1, 0, 63), 64)
                                      * d[:, None]).sum(0))
                return (ts, st2, view2, body2, d, h, rng, cut), (tr, log)

            (ts, st, view, body, done, h, rng, cut), (tr, log) = jax.lax.scan(
                env_step, (ts, st, view, body, done, h, rng, cut), None, cfg.n_steps)

            # Return normalization (SPEC_v3 section 9.1 item 5): scale each reward stream by the running
            # standard deviation of its discounted return, as in VecNormalize.
            def disc(c, t):
                R_l, R_g = c  # discounted-return accumulators for normalization only
                R_l = R_l * cfg.gamma_loc * (1 - t["done"]) + t["rl"]
                R_g = R_g * cfg.gamma_glob * (1 - t["done"]) + t["rg"]
                return (R_l, R_g), (R_l, R_g)
            (R_l, R_g), (Rs_l, Rs_g) = jax.lax.scan(disc, (rn["R_l"], rn["R_g"]), tr)
            def upd(stat, x):
                n, mean, var = stat
                bn, bm, bv = x.size, x.mean(), x.var()
                tot = n + bn
                d = bm - mean
                m2 = var * n + bv * bn + d ** 2 * n * bn / tot
                return (tot, mean + d * bn / tot, m2 / tot)
            rn = dict(R_l=R_l, R_g=R_g, s_l=upd(rn["s_l"], Rs_l), s_g=upd(rn["s_g"], Rs_g))
            tr = dict(tr, rl=tr["rl"] / jnp.sqrt(rn["s_l"][2] + 1e-8), rg=tr["rg"] / jnp.sqrt(rn["s_g"][2] + 1e-8))
            h_l, e_l = net.apply(ts.params, h, (view[None], body[None], done[None]))
            _, vl_last, vg_last = heads(ts.params, e_l[0], body)

            def gae(gamma, r_key, v_key, v_last):
                def f(c, t):
                    adv, nv = c
                    # Truncation (time limit or yoked cut) is not death: bootstrap from the last state's own value.
                    # True termination (death) has no bootstrap; its value is in r_loc as gamma * V(dead).
                    delta = t[r_key] + gamma * (nv * (1 - t["d"]) + t[v_key] * t["trunc"]) - t[v_key]
                    adv = delta + gamma * cfg.gae_lambda * (1 - t["d"]) * adv
                    return (adv, t[v_key]), adv
                _, a = jax.lax.scan(f, (jnp.zeros_like(v_last), v_last), tr, reverse=True)
                return a

            adv_l = gae(cfg.gamma_loc, "rl", "vl", vl_last)
            adv_g = gae(cfg.gamma_glob, "rg", "vg", vg_last)
            tgt_l, tgt_g = adv_l + tr["vl"], adv_g + tr["vg"]
            # price signal-to-noise on this fresh rollout, before the update
            rmse = jnp.sqrt(jnp.mean((tr["vl"] - tgt_l) ** 2))
            snr = log["absdV"].mean() / 4.0 / (rmse * v_scale + 1e-8)
            if cfg.learned_price:
                zeta = jnp.maximum(zeta, jnp.clip((snr - cfg.snr_lo) / (cfg.snr_hi - cfg.snr_lo), 0.0, 1.0))
            adv = adv_l + adv_g

            def epoch(c, _):
                ts, rng = c
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, cfg.n_envs)
                hs = jnp.take(h_start, perm, 0).reshape(cfg.n_minibatches, mb_envs, -1)
                sh = lambda x: jnp.swapaxes(jnp.take(x, perm, 1).reshape(x.shape[0], cfg.n_minibatches, mb_envs, *x.shape[2:]), 0, 1)
                mbs = (hs, jax.tree.map(sh, tr), sh(adv), sh(tgt_l), sh(tgt_g))

                def mb_step(ts, mb):
                    h_mb, t, a_mb, tl, tg = mb

                    def loss_fn(p):
                        _, e = net.apply(p, h_mb, (t["view"], t["body"], t["done"]))
                        logits, vl, vg = heads(p, e, t["body"])
                        lp_all = jax.nn.log_softmax(logits / t["tau"][..., None])
                        logp = jnp.take_along_axis(lp_all, t["a"][..., None], -1)[..., 0]
                        ratio = jnp.exp(logp - t["logp"])
                        an = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * an).mean()
                        def vloss(v, vo, tgt):
                            vc = vo + jnp.clip(v - vo, -cfg.clip, cfg.clip)
                            return 0.5 * jnp.maximum((v - tgt) ** 2, (vc - tgt) ** 2).mean()
                        vl_loss = vloss(vl, t["vl"], tl)
                        vg_loss = vloss(vg, t["vg"], tg)
                        ent = -(jnp.exp(lp_all) * lp_all).sum(-1).mean()
                        return pg + cfg.vf_coef * (vl_loss + vg_loss) - cfg.ent_coef * ent, (pg, vl_loss, vg_loss, ent)

                    (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=g), aux

                ts, aux = jax.lax.scan(mb_step, ts, mbs)
                return (ts, rng), aux

            (ts, rng), aux = jax.lax.scan(epoch, (ts, rng), None, cfg.epochs)
            log = jax.tree.map(lambda x: x.sum(0) if x.ndim > 0 and x.shape[0] == cfg.n_steps else x, log)
            for k in ("lam", "tau", "D", "absdV", "sleep"):
                log[k] = log[k] / cfg.n_steps
            log.update(zeta=zeta, snr=snr, rmse_vl=rmse, vl_loss=aux[1].mean(), ent=aux[3].mean())
            log.update(ret_std_loc=jnp.sqrt(rn["s_l"][2]), ret_std_glob=jnp.sqrt(rn["s_g"][2]))
            return (ts, st, view, body, done, h, zeta, rng, rn, cut, upd_i + 1), log

        def segment(carry, _):
            carry, logs = jax.lax.scan(update, carry, None, seg_updates)
            ts, zeta, rng = carry[0], carry[6], carry[7]
            ev = evaluate(ts.params, zeta, jnp.sqrt(carry[8]["s_l"][2]), jax.random.fold_in(rng, 7))
            return carry, (logs, ev)

        stat0 = (jnp.float32(1e-4), jnp.float32(0.0), jnp.float32(1.0))
        rn0 = dict(R_l=jnp.zeros(cfg.n_envs), R_g=jnp.zeros(cfg.n_envs), s_l=stat0, s_g=stat0)
        cut0 = draw_cut(jax.random.fold_in(rng, 11), 0, cfg.n_envs) if cfg.yoke_file else jnp.zeros(cfg.n_envs, jnp.int32)
        carry = (ts, st0, view0, body0, jnp.zeros(cfg.n_envs, bool), h0, jnp.float32(0.0), rng, rn0, cut0, jnp.int32(0))
        _, (logs, evs) = jax.lax.scan(segment, carry, None, cfg.n_evals)
        logs = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), logs)
        return logs, evs

    return train, n_updates, seg_updates


def summarize(logs, evs, cfg, n_updates):
    """logs: (seeds, updates, ...); evs: (seeds, n_evals, n_conditions, ...)."""
    n_eps = logs["n_eps"].sum(1)
    rates = 100.0 * logs["ach"].sum(1) / np.maximum(n_eps[:, None], 1)
    ev_score = crafter_score(evs["rates"])                    # (seeds, n_evals, n_cond)
    ev_rew = reward_percent(evs["rates"])
    auc = ev_score.mean(1)                                    # H1 metric per seed and condition
    hist = logs["deficit_hist"].sum((0, 1))
    lam0 = (2 * np.arange(37) + 4) / 81.0 / (1 - cfg.gamma_loc)   # myopic-prior lambda for total deficit S units
    cdf = np.cumsum(hist) / hist.sum()
    return dict(
        train_score_per_seed=crafter_score(rates).tolist(), train_reward_pct_per_seed=reward_percent(rates).tolist(),
        episodes_per_seed=n_eps.tolist(), deaths_per_seed=logs["died"].sum(1).tolist(),
        mean_lifespan=float(logs["length"].sum() / max(n_eps.sum(), 1)),
        eval_pressures=list(cfg.eval_pressures),
        eval_score=ev_score.tolist(), eval_reward_pct=ev_rew.tolist(), eval_life=evs["life"].tolist(),
        eval_still_alive=evs["still_alive"].tolist(),
        auc_per_seed_condition=auc.tolist(), auc_mean_condition=auc.mean(0).tolist(), auc_std_condition=auc.std(0).tolist(),
        zeta_final=logs["zeta"][:, -1].tolist(), zeta_reached_1_update=[int(np.argmax(z >= 1.0)) if (z >= 1.0).any() else -1 for z in logs["zeta"]],
        lam_mean_last=logs["lam"][:, -20:].mean(1).tolist(), median_lam0=float(lam0[np.searchsorted(cdf, 0.5)]),
        deficit_hist=hist.tolist(), sleep_frac=logs["sleep"].mean(1).tolist(),
        yoked=bool(cfg.yoke_file))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    for f, v in asdict(LineAConfig()).items():
        if isinstance(v, tuple):
            ap.add_argument(f"--{f}", type=lambda s: tuple(float(x) for x in s.split(",")), default=v)
        elif isinstance(v, bool):
            ap.add_argument(f"--{f}", type=lambda s: s.lower() == "true", default=v)
        else:
            ap.add_argument(f"--{f}", type=type(v), default=v)
    args = ap.parse_args()
    cfg = LineAConfig(**{k: getattr(args, k) for k in asdict(LineAConfig())})
    train, n_updates, seg = make_train(cfg)
    os.makedirs(args.out, exist_ok=True)
    rngs = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
    t0 = time.time()
    logs, evs = jax.block_until_ready(jax.jit(jax.vmap(train))(rngs))
    wall = time.time() - t0
    logs, evs = jax.tree.map(np.asarray, (logs, evs))
    np.savez_compressed(f"{args.out}/logs.npz", **logs)
    np.savez_compressed(f"{args.out}/evals.npz", **evs)
    s = summarize(logs, evs, cfg, n_updates)
    s.update(config=asdict(cfg), seed0=args.seed0, n_updates=n_updates, wall_s=wall)
    json.dump(s, open(f"{args.out}/summary.json", "w"), indent=1)
    print(json.dumps(dict(auc_mean_condition=s["auc_mean_condition"], train_score=s["train_score_per_seed"],
                          lifespan=s["mean_lifespan"], zeta_final=s["zeta_final"], wall_s=wall)), flush=True)


if __name__ == "__main__":
    main()

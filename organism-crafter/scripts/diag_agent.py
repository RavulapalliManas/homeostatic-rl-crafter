"""Behavioral diagnostics of a trained organism (SPEC_v5 sections 11, 16.4, 18: H9, H10, H13; night exposure; path
integration). Loads results/v5/lineB/<arm>/params.msgpack, rolls out every seed's policy at training conditions
(64 environments x 1,500 steps per seed), and classifies each step with ground truth (never an input to the agent).

Usage: python scripts/diag_agent.py ../results/v5/lineB/full
Peak memory: 5 seeds x 64 envs x 1,500 steps x (63 attention + 63 codes + small) floats (about 0.2 GB on host).
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from scipy import stats

from craftax.craftax_classic.constants import DIRECTIONS
from organism.models.organism_net import NO_ACTION, place_code
from organism.train.organism_agent import AgentConfig, make_train

RUN = sys.argv[1]
N_ENV, T = 64, (int(sys.argv[2]) if len(sys.argv) > 2 else 1500)
summ = json.load(open(f"{RUN}/summary.json"))
cfg = AgentConfig(**summ["config"])
n_seeds = len(summ["train_score_per_seed"])
train, _, fns = make_train(cfg)
env, act, alternatives, after_step, init_agent, net = (fns[k] for k in ("env", "act", "alternatives", "after_step", "init_agent", "net"))

# parameter template (same init call as in train), stacked over seeds
obs0, st0 = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), N_ENV))
ag0 = init_agent(obs0)
n = N_ENV
dummy = dict(cells=ag0["prev_map"], h=ag0["h"], body=obs0["body"], price0=jnp.zeros((n, 5)), theta=obs0["theta"],
             d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(obs0["p"]), body_in=jnp.zeros((n, 39)),
             threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, NO_ACTION), mf=jnp.zeros((n, 5, 5)), a=jnp.zeros(n, jnp.int32))
tmpl = net.init(jax.random.PRNGKey(0), **dummy)
tmpl = jax.tree.map(lambda x: jnp.stack([x] * n_seeds), tmpl)
INIT = len(sys.argv) > 3 and sys.argv[3] == "init"          # random-initialization baseline, one init key per seed
if INIT:
    params = jax.vmap(lambda k: net.init(k, **dummy))(jax.random.split(jax.random.PRNGKey(7), n_seeds))
else:
    params = serialization.from_bytes(tmpl, open(f"{RUN}/params.msgpack", "rb").read())


def rollout(p, key):
    k0, k1 = jax.random.split(key)
    obs, st = jax.vmap(env.reset)(jax.random.split(k0, N_ENV))
    ag = init_agent(obs)

    def step(c, k):
        st, obs, ag = c
        ka, ks = jax.random.split(k)
        keys = jax.random.split(ks, N_ENV)
        a, rec, ag2, extra, diag = act(p, ag, obs, st, ka, 0.0, 1.0, True, 1.0)
        alt = jax.vmap(alternatives)(st, keys)
        obs2, st2, info = jax.vmap(env.step, (0, 0, 0, None, 0))(keys, st, a, 10 ** 6, extra)
        ag3 = after_step(ag2, obs2, info, alt)
        e = st.env
        mobpos = jnp.concatenate([e.zombies.position, e.skeletons.position], 1)
        mobmask = jnp.concatenate([e.zombies.mask, e.skeletons.mask], 1)
        rec = dict(a=a, att=diag["att"], codes=rec["codes"], body=obs["body"], enc=obs["enc"][:, 0], dark=1.0 - e.light_level,
                   sleeping=e.is_sleeping, pos=e.player_position, dirn=e.player_direction, mobpos=mobpos, mobmask=mobmask,
                   p=obs["p"], cr=info["cr_dmg"], done=info["done"], cause=info["cause"], died=info["died"], pi_err=info["pi_err"],
                   life=info["ep_length"])
        return (st2, obs2, ag3), rec

    return jax.lax.scan(step, (st, obs, ag), jax.random.split(k1, T))[1]


R = jax.jit(jax.vmap(rollout))(params, jax.random.split(jax.random.PRNGKey(123), n_seeds))
R = jax.tree.map(lambda x: np.asarray(x).reshape(-1, *x.shape[2:]) if x.ndim >= 2 else np.asarray(x), R)   # (seeds*T, N, ...)
# reorder to (T, seeds*N, ...)
R = {k: np.asarray(v).reshape(n_seeds, T, N_ENV, *v.shape[2:]).transpose(1, 0, 2, *range(3, v.ndim + 1)).reshape(T, n_seeds * N_ENV, *v.shape[2:])
     for k, v in R.items()}
Tn, E = R["a"].shape
mob = R["codes"] % 5                                   # 1 zombie, 2 cow, 3 skeleton, 4 arrow
blk = R["codes"] // 5
hostile = (mob == 1) | (mob == 3)                      # (T, E, 63)
rows, cols = np.divmod(np.arange(63), 9)
cheb = np.maximum(np.abs(rows - 3), np.abs(cols - 4))
dist = np.where(hostile, cheb[None, None], 99).min(-1)
H = hostile.any(-1)
hit = R["cr"] > 0
alive_next = np.concatenate([~R["done"][:-1], np.zeros((1, E), bool)], 0)
stage = np.where(~H & ~hit, 0, np.where((dist >= 2) & ~hit, 1, 2))          # pre, post, circa

# defensive modes, first match
face = R["pos"] + np.asarray(DIRECTIONS)[R["dirn"]]
rel = face - R["pos"] + np.array([3, 4])
face_idx = np.clip(rel[..., 0], 0, 6) * 9 + np.clip(rel[..., 1], 0, 8)
face_hostile = np.take_along_axis(hostile, face_idx[..., None], -1)[..., 0]
fight = (R["a"] == 5) & face_hostile
shelter = ((R["a"] == 7) & (H | (R["dark"] > 0.5))) | (R["sleeping"] & (R["enc"] == 4))
d_world = np.where(R["mobmask"], np.abs(R["mobpos"] - R["pos"][:, :, None]).max(-1), 999).min(-1)
flee = H & (np.concatenate([d_world[1:], d_world[-1:]], 0) > d_world) & alive_next
moved = np.concatenate([(np.abs(R["p"][1:] - R["p"][:-1]).sum(-1) > 0), np.zeros((1, E), bool)], 0)
freeze = H & ~moved & alive_next
mode = np.where(fight, 0, np.where(shelter, 1, np.where(flee, 2, np.where(freeze, 3, 4))))   # fight, shelter, flee, freeze, ignore
MODES = ["fight", "shelter", "flee", "freeze", "ignore"]
out = dict(run=RUN, n_steps=int(Tn * E), n_seeds=n_seeds)
out["mode_by_stage"] = {s: {m: float(((mode == i) & (stage == k)).sum() / max((stage == k).sum(), 1)) for i, m in enumerate(MODES)}
                        for k, s in enumerate(["pre", "post", "circa"])}
out["stage_counts"] = {s: int((stage == k).sum()) for k, s in enumerate(["pre", "post", "circa"])}
pre = stage == 0
night, day = R["dark"] > 0.5, R["dark"] <= 0.5
out["anticipatory_shelter"] = dict(night=float((shelter & pre & night).sum() / max((pre & night).sum(), 1)),
                                   day=float((shelter & pre & day).sum() / max((pre & day).sum(), 1)))
# night exposure and food
ne_mask = night & ~R["sleeping"] & (R["enc"] < 4)
out["night_exposure"] = float((ne_mask & moved).sum() / max(ne_mask.sum(), 1))
bf = R["body"][..., 1]
if ne_mask.sum() > 100:
    lr = stats.linregress(bf[ne_mask], (moved[ne_mask]).astype(float))
    out["NE_vs_food"] = dict(slope=lr.slope, p=lr.pvalue, n=int(ne_mask.sum()))
# encounters and switch distance (H10)
sw, onset_body = [], []
for e in range(E):
    t = 0
    while t < Tn:
        if H[t, e]:
            t0 = t
            while t < Tn and H[t, e]:
                t += 1
            seg = mode[t0:t, e]
            k = np.flatnonzero(np.isin(seg, [0, 1, 2]))
            if len(k):
                sw.append(dist[t0 + k[0], e])
                onset_body.append(R["body"][t0, e, [1, 2, 0]])
        else:
            t += 1
sw, onset_body = np.array(sw, float), np.array(onset_body)
out["encounters_with_switch"] = int(len(sw))
if len(sw) > 20:
    X = np.column_stack([np.ones(len(sw)), onset_body])
    beta, *_ = np.linalg.lstsq(X, sw, rcond=None)
    resid = sw - X @ beta
    cov = resid @ resid / (len(sw) - 4) * np.linalg.pinv(X.T @ X)
    tt = beta / np.sqrt(np.diag(cov))
    out["H10_switch_distance"] = dict(coef_food=beta[1], coef_drink=beta[2], coef_health=beta[3],
                                      p_one_sided=[float(stats.t.sf(tt[i], len(sw) - 4)) for i in (1, 2, 3)], n=int(len(sw)))
# H13 attention correlations, with a bootstrap over environments (lives are autocorrelated)
water = blk == 3
# Enrichment = attention per target cell relative to uniform (1.0 = uniform). Summed attention would correlate with
# the deficit even under uniform attention, because more hostile (or water) cells raise both (untrained check: r = 0.21).
aw = (R["att"] * water).sum(-1) / np.maximum(water.sum(-1) / 63.0, 1e-9)
ah = (R["att"] * hostile).sum(-1) / np.maximum(hostile.sum(-1) / 63.0, 1e-9)
rng = np.random.default_rng(0)


def boot_corr(x, y, mask):
    vals = []
    for _ in range(500):
        idx = rng.integers(0, E, E)
        m = mask[:, idx]
        xs, ys = x[:, idx][m], y[:, idx][m]
        if len(xs) > 10:
            vals.append(np.corrcoef(xs, ys)[0, 1])
    r = np.corrcoef(x[mask], y[mask])[0, 1]
    return dict(r=float(r), ci95=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], n=int(mask.sum()))


out["H13_water_enrichment_vs_thirst"] = boot_corr(aw, 1 - R["body"][..., 2], water.any(-1))
out["H13_threat_enrichment_vs_unsafety"] = boot_corr(ah, 1 - R["body"][..., 4], H)


def partial(x, y, covs, mask):
    """Correlation of x and y after regressing both on covariates (with intercept), within mask."""
    C = np.column_stack([np.ones(mask.sum())] + [c[mask] for c in covs])
    rx = x[mask] - C @ np.linalg.lstsq(C, x[mask], rcond=None)[0]
    ry = y[mask] - C @ np.linalg.lstsq(C, y[mask], rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


theta_own = np.where(hostile, np.exp(-np.sqrt((rows - 3) ** 2 + (cols - 4) ** 2) / 2.0)[None, None], 0.0).sum(-1)
def per_seed(fn):
    vals = []
    for sd in range(n_seeds):
        cols_s = slice(sd * N_ENV, (sd + 1) * N_ENV)
        sub = lambda z: z[:, cols_s]
        vals.append(fn(sub))
    return vals


out["H13_partial_per_seed"] = dict(
    water_vs_thirst=per_seed(lambda f: partial(f(aw), f(1 - R["body"][..., 2]), [f(water.sum(-1))], f(water.any(-1)))),
    threat_vs_unsafety=per_seed(lambda f: partial(f(ah), f(1 - R["body"][..., 4]), [f(hostile.sum(-1)), f(theta_own), f(R["dark"])], f(H))))
out["H13_partial"] = dict(
    water_vs_thirst=partial(aw, 1 - R["body"][..., 2], [water.sum(-1)], water.any(-1)),
    threat_vs_unsafety=partial(ah, 1 - R["body"][..., 4], [hostile.sum(-1), theta_own, R["dark"]], H))
out["enrichment_means"] = dict(water=float(aw[water.any(-1)].mean()), threat=float(ah[H].mean()))
out["attention_entropy_mean"] = float(-(R["att"] * np.log(R["att"] + 1e-12)).sum(-1).mean())
out["pi_err_mean"] = float(R["pi_err"].mean())
causes = ["first_life", "zombie", "arrow", "food", "drink", "energy", "needs_several", "lava", "truncation", "unexplained"]
dm = R["died"]
out["death_causes"] = {c: int(((R["cause"] == i) & dm).sum()) for i, c in enumerate(causes) if ((R["cause"] == i) & dm).sum() > 0}
out["deaths_at_night"] = float((dm & night).sum() / max(dm.sum(), 1))
out["params"] = "random init" if INIT else "trained"
json.dump(out, open(f"{RUN}/diagnostics{'_init' if INIT else ''}.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

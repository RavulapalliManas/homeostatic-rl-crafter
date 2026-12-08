"""Checks of the v4 formal spec against Craftax 1.6.1 and against its own numbers (sections noted per check).
Runs on the box. Peak memory: 64 envs x 400 steps of observations (64 x 400 x 1345 x 4 B = 138 MB)."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from craftax.craftax_classic.constants import DIRECTIONS, Action, BlockType
from craftax.craftax_classic.envs.craftax_state import EnvParams
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

env = CraftaxClassicSymbolicEnvNoAutoReset(); P = env.default_params
print("S20.2 EnvParams fields:", {k: getattr(P, k) for k in P.__dataclass_fields__})
print("S8.1 DIRECTIONS (row, col) per action 0..4:", np.asarray(DIRECTIONS)[:5].tolist(), "| LEFT =", Action.LEFT.value)

# S20.4 world copies: reset with the same key twice -> identical world
o1, s1 = env.reset_env(jax.random.PRNGKey(5), P); o2, s2 = env.reset_env(jax.random.PRNGKey(5), P)
same = all(bool(jnp.all(a == b)) for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(s2)))
print("S20.4 same key -> identical world state:", same)

# S20.3 cost of stepping 17 action copies vs 1, 48 envs
keys = jax.random.split(jax.random.PRNGKey(0), 48)
_, st = jax.vmap(env.reset_env, (0, None))(keys, P)
one = jax.jit(lambda k, s: jax.vmap(env.step_env, (0, 0, 0, None))(k, s, jnp.zeros(48, jnp.int32), P)[1])
allacts = jax.jit(lambda k, s: jax.vmap(lambda kk, ss: jax.vmap(lambda a: env.step_env(kk, ss, a, P)[0])(jnp.arange(17)))(k, s))
for f, name in ((one, "1 action"), (allacts, "17 actions")):
    jax.block_until_ready(f(keys, st)); t = time.time()
    for _ in range(20): out = jax.block_until_ready(f(keys, st))
    print(f"S20.3 step 48 envs, {name}: {(time.time() - t) / 20 * 1e3:.1f} ms")
nxt = np.asarray(allacts(keys, st))[:, :, :1323]                   # (48, 17, 1323) next views
distinct = np.mean([len({tuple(r) for r in e}) for e in nxt])
cells = nxt.reshape(48, 17, 63, 21); differs = (cells != cells[:, :1]).any(-1).any(1).mean()
print(f"S9.7 distinct next views over 17 actions: {distinct:.1f} per state; fraction of cells whose content differs across actions: {differs:.3f}")

# S8.1 analytic path integration on random rollouts vs true displacement (jitted rollout, numpy matching)
N, T = 64, 300
def roll(key):
    k0, k1 = jax.random.split(key)
    o, s = env.reset_env(k0, P)
    def body(c, k):
        o, s, alive = c
        ka, ks = jax.random.split(k)
        a = jax.random.randint(ka, (), 0, 17)
        o2, s2, _, d, _ = env.step_env(ks, s, a, P)
        return (o2, s2, alive & ~d), (o[:1323], o2[:1323], s.player_position, s2.player_position, a, s2.is_sleeping, s.is_sleeping, alive & ~d)
    return jax.lax.scan(body, (o, s, jnp.bool_(True)), jax.random.split(k1, T))[1]
prev, cur, p0, p1, act, slp2, slp1, alive = map(np.asarray, jax.jit(jax.vmap(roll))(jax.random.split(jax.random.PRNGKey(1), N)))
prev = prev.reshape(N, T, 7, 9, 21); cur = cur.reshape(N, T, 7, 9, 21)
cand = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
mis = []
for dx, dy in cand:
    i0, i1 = max(0, -dy), min(7, 7 - dy); j0, j1 = max(0, -dx), min(9, 9 - dx)
    mis.append(np.abs(cur[:, :, i0:i1, j0:j1] - prev[:, :, i0 + dy:i1 + dy, j0 + dx:j1 + dx]).sum(-1).mean((-1, -2)))
mis = np.stack(mis, -1)                                                    # (N, T, 5)
best = mis <= mis.min(-1, keepdims=True) + 1e-9
intended_idx = {1: 1, 2: 2, 3: 3, 4: 4}                                     # LEFT (-1,0), RIGHT (1,0), UP (0,-1), DOWN (0,1)
ii = np.vectorize(lambda a: intended_idx.get(int(a), 0))(act)
ii = np.where(slp1, 0, ii)                                                  # sleeping interrupts actions
est = np.where(np.take_along_axis(best, ii[..., None], -1)[..., 0], ii, np.where(best[..., 0], 0, best.argmax(-1)))
cand_arr = np.array(cand)
true = np.stack([p1[..., 1] - p0[..., 1], p1[..., 0] - p0[..., 0]], -1)   # (dx, dy) = (col, row) change
estv = cand_arr[est]
m = alive
err = (np.abs(estv - true).sum(-1) > 0) & m
print(f"S8.1 path-integration step errors: {int(err.sum())} of {int(m.sum())} steps ({err.sum() / m.sum():.4f}); "
      f"ambiguous steps {((best.sum(-1) > 1) & m).sum() / m.sum():.3f}; true moves {((np.abs(true).sum(-1) > 0) & m).sum() / m.sum():.3f}")

# S3.3 safety with no creatures in view: equilibrium and one day-night cycle
t = np.arange(0, 600); light = 1 - np.abs(np.cos(np.pi * ((t / 300) % 1 + 0.3))) ** 3; dark = 1 - light
bs = np.ones(len(t) + 1)
for i in range(len(t)):
    bs[i + 1] = np.clip(bs[i] + 0.05 * (1 - bs[i]) - 0.2 * (0.3 * dark[i]), 0, 1)
print(f"S3.3 safety, no creatures: min {bs.min():.2f}, steps at 0: {(bs[1:] == 0).sum()} of 600, "
      f"at step 50 (day) {bs[50]:.2f}, at step 220 (night) {bs[220]:.2f}; equilibrium at dark=1: {1 - 0.2 * 0.3 / 0.05:.2f}")

# S4.2 prior price scale vs lambda_ref
u = 1 / 9; b = np.array([1 - 2 * u, 1 - 1 * u, 1 - 1 * u, 1 - 1 * u])   # total deficit 5 units (median under Stage 1)
lam_v4 = (2 * (1 - b) * u).sum(); lam_v3 = ((2 * np.round((1 - b) * 9) + 1) / 81 / 0.01).sum()
print(f"S4.2 prior lambda at median deficit: v4 formula {lam_v4:.3f}, v3 formula {lam_v3:.1f}, lambda_ref 17.3 -> v4 lambda/lambda_ref {lam_v4 / 17.3:.4f}")

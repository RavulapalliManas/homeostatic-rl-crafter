"""Reproduces every number that SPEC_v3.md cites from the v1 and v2 reviews,
and runs the v3 map-memory design on planted data before any training.

Run:  python3 review_checks.py > review_checks.out.txt
Needs numpy and scipy only. Deterministic (fixed seeds).
Peak memory: under 50 MB (largest arrays are 4096 x 1024 float64 place codes, 34 MB).
Runtime: a few seconds on a laptop CPU.

Sections:
  A  v1 fast memory: per-axis Fourier read-out is additive in x and y
  B  v2 place code and softmax reads: merging, blending, averaging
  C  torus seam: period 64 vs period 128 (exhaustive over all pairs)
  D  v3 place code at period 128: width matches v2
  E  v3 cell-keyed map memory on planted data (lakeshore, two lakes, seam, unknown)
  F  toy learned price: how far ahead the local value function looks
  G  seed-count uncertainty from a small pilot
  H  discount modulation: v2 rule vs v3 horizon rule
  I  valence sparsity under native drains
  J  arithmetic cited in the spec (death value, habituation, compute)
"""
import numpy as np
from scipy import stats

W = 64                                   # Crafter world width in cells


def header(s):
    print(f"\n== {s} ==")


# ---------------------------------------------------------------- A
header("A  v1 per-axis Fourier read-out")
def fourier(theta, n_harm=4):
    n = np.arange(1, n_harm + 1)
    ang = theta[:, None] * n[None, :]
    return np.concatenate([np.cos(ang).ravel(), np.sin(ang).ravel()])

grid = np.array([[i, j] for i in range(W) for j in range(W)])
Phi = np.stack([fourier(2 * np.pi * g / W) for g in grid])
print("phi dim:", Phi.shape[1], "| rank of phi over all cells:", np.linalg.matrix_rank(Phi),
      "| so W_f (128 x 16) has rank <= 16")
target = np.zeros(W * W); a, b = 20, 40; target[a * W + b] = 1.0
w, *_ = np.linalg.lstsq(Phi, target, rcond=None); f = (Phi @ w).reshape(W, W)
print(f"best fit of a one-cell bump: {f[a, b]:.4f} at target, {np.max(np.delete(f.ravel(), a * W + b)):.4f} max elsewhere")
print(f"interaction contrast f(a,b)-f(a,b')-f(a',b)+f(a',b') = {f[a, b] - f[a, 10] - f[5, b] + f[5, 10]:.1e} (0 = additive)")


# ---------------------------------------------------------------- B
header("B  v2 place code (period 64, 16x16 bumps, kappa 26) and softmax reads")
def place(cell, period, centers, kappa):
    th = 2 * np.pi * np.asarray(cell, float) / period
    mu = 2 * np.pi * centers / period
    v = np.exp(kappa * (np.cos(th[0] - mu[:, 0]) + np.cos(th[1] - mu[:, 1]) - 2))
    return v / np.linalg.norm(v)

c64 = np.array([[i * 4, j * 4] for i in range(16) for j in range(16)], float)
p64 = lambda c: place(c, 64, c64, 26.0)
for d in range(0, 5):
    s = np.mean([p64([x, y]) @ p64([x + d, y]) for x in range(0, 64, 4) for y in range(0, 64, 8)])
    print(f"  cosine at distance {d}: {s:.3f}" + ("  (above tau_same 0.8: same slot)" if s > 0.8 else ""))
for d in (1, 2):
    q = p64([20, 20]); sims = np.array([q @ p64([20, 20]), q @ p64([20 + d, 20])])
    wts = np.exp(10 * sims) / np.exp(10 * sims).sum()
    print(f"  read by place, beta_p 10, neighbour slot {d} cell(s) away: weights {wts.round(2)}")
def decode(pv, centers, period):
    z = (pv[:, None] * np.exp(1j * 2 * np.pi * centers / period)).sum(0)
    return (np.angle(z) % (2 * np.pi)) * period / (2 * np.pi)
lake1 = [(10 + i % 4, 10 + i // 4) for i in range(10)]
lake2 = [(50 + i % 4, 30 + i // 4) for i in range(10)]
Pm = np.stack([p64(c) for c in lake1 + lake2])
print("  content read 'water' (equal softmax weights), lakes near (11,11) and (51,31): decodes to",
      decode(Pm.mean(0), c64, 64).round(1))


# ---------------------------------------------------------------- C
header("C  torus seam, exhaustive over all position pairs in the 64-cell world")
x1, x2 = np.meshgrid(np.arange(W), np.arange(W), indexing="ij")
true = x2 - x1
for period in (64, 128):
    # the torus shortest path points the wrong way when |true| > period/2; |true| == period/2 is a tie, not counted
    wrong_axis = np.mean(np.abs(true) > period // 2)
    wrong_either = 1 - (1 - wrong_axis) ** 2
    print(f"  period {period}: wrong on one axis {wrong_axis:.3f}, wrong on at least one axis {wrong_either:.3f} "
          f"(n = {W * W} pairs per axis)")


# ---------------------------------------------------------------- D
header("D  v3 place code: period 128, 32x32 bumps at 4-cell spacing")
sigma_rad = 2 * (2 * np.pi / 128)                 # 2-cell width, as in v2
kappa128 = 1 / sigma_rad ** 2
c128 = np.array([[i * 4, j * 4] for i in range(32) for j in range(32)], float)
print(f"  kappa for a 2-cell width at period 128: {kappa128:.1f} (v2: 26 at period 64); place cells: {len(c128)}")
p128 = lambda c: place(c, 128, c128, kappa128)
for d in (1, 2, 3):
    s = np.mean([p128([x, y]) @ p128([x + d, y]) for x in range(0, 128, 8) for y in range(0, 128, 16)])
    print(f"  cosine at distance {d}: {s:.3f}")
print(f"  fraction of the period-128 plane one 64x64 life can reach: {(64 * 64) / (128 * 128):.2f}")


# ---------------------------------------------------------------- E
header("E  v3 cell-keyed map memory on planted data")
P = 128; UNKNOWN = -1; WATER, GRASS = 3, 1

class MapMemory:
    def __init__(self):
        self.block = np.full((P, P), UNKNOWN, int)
        self.t_seen = np.full((P, P), -1, int)
    def write(self, cell, block_id, t):
        i, j = np.mod(cell, P); self.block[i, j] = block_id; self.t_seen[i, j] = t
    def read_place(self, cell):
        i, j = np.mod(cell, P); return self.block[i, j]
    def read_nearest(self, here, block_id, k=3):
        ii, jj = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
        rel = np.stack([ii, jj], -1); rel = np.where(rel >= P // 2, rel - P, rel)   # unwrap
        dist = np.abs(rel - np.asarray(here)).sum(-1).astype(float)
        dist[self.block != block_id] = np.inf
        flat = np.argsort(dist.ravel())[:k]
        return rel.reshape(-1, 2)[flat] - np.asarray(here), dist.ravel()[flat]

ok = []
m = MapMemory(); m.write((10, 10), WATER, 0); m.write((11, 10), GRASS, 0)
ok.append(("lakeshore: adjacent water and grass both read back",
           m.read_place((10, 10)) == WATER and m.read_place((11, 10)) == GRASS))
ok.append(("never-seen cell reads UNKNOWN", m.read_place((30, 30)) == UNKNOWN))
m = MapMemory()
for c in lake1 + lake2:
    m.write(c, WATER, 0)
off, dist = m.read_nearest((12, 12), WATER, k=1)
tgt = tuple(int(v) for v in np.array((12, 12)) + off[0])
ok.append((f"two lakes, agent at (12,12): nearest water {tgt} is in lake 1", tgt in lake1))
off, dist = m.read_nearest((49, 29), WATER, k=1)
tgt = tuple(int(v) for v in np.array((49, 29)) + off[0])
ok.append((f"two lakes, agent at (49,29): nearest water {tgt} is in lake 2", tgt in lake2))
# seam: world coordinates are hidden; the agent starts at world x0 and keeps relative cells
x0 = 5; m = MapMemory(); m.write((45 - x0, 0), WATER, 0)          # water 40 cells to the right
off, _ = m.read_nearest((0, 0), WATER, k=1)
off0 = tuple(int(v) for v in off[0])
ok.append((f"seam: target 40 cells right gives offset {off0} (want (40, 0))", off0 == (40, 0)))
# exhaustive seam check for the table: every start x0 and target x in the world
bad = 0
for x0 in range(W):
    for x in range(W):
        rel = x - x0; idx = rel % P; un = idx - P if idx >= P // 2 else idx
        bad += un != rel
ok.append((f"exhaustive: unwrapped table offset equals true offset for all {W * W} pairs (bad = {bad})", bad == 0))
for name, passed in ok:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")


# ---------------------------------------------------------------- F
header("F  toy learned price: value of one food unit vs distance to a cow")
# Toy: only food matters, D = (1 - f/9)^2; food drops 1 unit every 26 steps (Craftax hunger > 25);
# the agent walks straight to one cow at distance d and eats once (+6 food, cap 9). Fixed policy.
def V(f, d, g, T=3000):
    tot, h = 0.0, 0
    for t in range(T):
        if t == d:
            f = min(9, f + 6)
        tot += g ** t * -(1 - f / 9) ** 2
        h += 1
        if h > 25:
            f, h = max(0, f - 1), 0
    return tot
for g in (0.9, 0.99):
    base = V(5, 10 ** 9, g) - V(4, 10 ** 9, g)
    print(f"  gamma {g}: price at food 4, relative to no cow: " +
          ", ".join(f"d={d}: {(V(5, d, g) - V(4, d, g)) / base:.2f}" for d in (2, 5, 10, 20, 50)))


# ---------------------------------------------------------------- G
header("G  95% CI for sigma from n pilot seeds, and the seed-count range it implies")
for n in (5, 10):
    lo = np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)); hi = np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    print(f"  n = {n}: sigma in [{lo:.2f}, {hi:.2f}] x estimate; seed count in [{lo ** 2:.2f}, {hi ** 2:.2f}] x estimate")


# ---------------------------------------------------------------- H
header("H  discount modulation at relu(-valence) = 1")
for g0 in (0.9, 0.99):
    h0 = 1 / (1 - g0)
    v2 = 1 / (1 - (g0 - 0.05))
    v3 = 1 / ((1 - g0) * (1 + 0.5))
    print(f"  gamma0 {g0}: horizon {h0:.1f}; v2 rule (g_gamma 0.05) -> {v2:.1f} ({h0 / v2:.1f}x cut); "
          f"v3 rule (g_H 0.5) -> {v3:.1f} ({h0 / v3:.1f}x cut)")


# ---------------------------------------------------------------- I
header("I  valence sparsity: steps on which a native drain changes a body unit (awake)")
periods = {"food": 26, "drink": 21, "energy": 31}   # hunger > 25, thirst > 20, fatigue > 30 (game_logic.py)
rate = sum(1 / p for p in periods.values())
print(f"  unit changes per step: {rate:.3f} (about 1 step in {1 / rate:.1f}); ignores eating, drinking, health")
print(f"  food from full to empty, awake: 9 units x {periods['food']} steps = {9 * periods['food']} steps")


# ---------------------------------------------------------------- J
header("J  arithmetic")
Dmax = 4 * 1.0 ** 2
print(f"  D_max = {Dmax}; death value -D_max/(1-gamma): gamma 0.9 -> {-Dmax / (1 - 0.9):.0f}, gamma 0.99 -> {-Dmax / (1 - 0.99):.0f}")
print(f"  habituation lifetime total: v1 F0/(1-rho) with rho 0.7 = {1 / (1 - 0.7):.2f} F0; v2/v3 1 + eps = {1 + 0.2:.1f} F0")
print(f"  human reward check 14.3 / 22 = {14.3 / 22 * 100:.1f}%")
fast, slow = 759 * 8 / 60, 2749 * 8 / 60
print(f"  Dedieu world-model agent: fast {fast:.1f} H100-h/run, slow {slow:.1f} H100-h/run")
print(f"  90 runs (18 arms x 5 seeds): {90 * fast:,.0f} to {90 * slow:,.0f} H100-h")
print(f"  Dedieu model-free baseline: 15 min / 11M steps = {15 / 11:.2f} min per 1M steps (one A100)")

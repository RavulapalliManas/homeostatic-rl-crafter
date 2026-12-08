"""SPEC_v5 Line A analysis: H1 (two-lines test per evaluation column, peak tracking), H3 (density x stakes),
H14 input ablations, yoked lifespans. Reads results/v5/lineA/*/summary.json; writes results/v5/lineA/analysis.json.

Two-lines test (Simonsohn 2018, verified against the published text): interrupted regression
y = a + b*xlow + c*xhigh + d*high; breakpoint by the Robin Hood algorithm: cubic regression spline -> set of x whose
fitted y is within 1 SE of the fitted maximum ("flat"); interim breakpoint = midpoint of flat; z1, z2 = |t| of the
two slopes; final breakpoint = the z2/(z1+z2) percentile of the x values within flat. H1 (inverted U) in a column
iff slope 1 > 0 and slope 2 < 0, both one-sided p < 0.05. x = m_need (as in the spec); log2 m_need as a sensitivity.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/organism/results/v5/lineA")
LEVELS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, cov, dof


def spline_basis(x, knots):
    cols = [np.ones_like(x), x, x ** 2, x ** 3] + [np.clip(x - k, 0, None) ** 3 for k in knots]
    return np.stack(cols, 1)


def interrupted(x, y, xc):
    xlow = np.where(x <= xc, x - xc, 0.0)
    xhigh = np.where(x >= xc, x - xc, 0.0)
    high = (x >= xc).astype(float)
    X = np.stack([np.ones_like(x), xlow, xhigh, high], 1)
    beta, cov, dof = ols(X, y)
    t1, t2 = beta[1] / np.sqrt(cov[1, 1]), beta[2] / np.sqrt(cov[2, 2])
    return dict(xc=float(xc), b1=float(beta[1]), b2=float(beta[2]), t1=float(t1), t2=float(t2),
                p1=float(stats.t.sf(t1, dof)), p2=float(stats.t.cdf(t2, dof)))   # one-sided: b1 > 0, b2 < 0


def two_lines(x, y):
    ux = np.unique(x)
    knots = np.quantile(ux, [0.33, 0.67]) if len(ux) >= 6 else []
    B = spline_basis(x, knots)
    beta, cov, _ = ols(B, y)
    Bu = spline_basis(ux, knots)
    yhat = Bu @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", Bu, cov, Bu))
    imax = int(np.argmax(yhat))
    flat = ux[yhat >= yhat[imax] - se[imax]]
    interim = interrupted(x, y, float(np.median(flat)))
    z1, z2 = abs(interim["t1"]), abs(interim["t2"])
    xs_flat = np.sort(x[np.isin(x, flat)])
    q = z2 / (z1 + z2) if (z1 + z2) > 0 else 0.5
    xc = float(np.quantile(xs_flat, q)) if len(xs_flat) else float(np.median(flat))
    xc = min(max(xc, ux[1]), ux[-2])                  # keep at least two levels on each side
    res = interrupted(x, y, xc)
    res.update(flat=flat.tolist(), interim_xc=interim["xc"], u_supported=bool(res["b1"] > 0 and res["b2"] < 0 and res["p1"] < 0.05 and res["p2"] < 0.05))
    return res


def load(name):
    f = f"{ROOT}/{name}/summary.json"
    return json.load(open(f)) if os.path.exists(f) else None


out = {}
# ---------------- H1
cells = {m: load(f"h1_m{m:g}") for m in LEVELS}
have = [m for m in LEVELS if cells[m] is not None]
print(f"H1 arms done: {have}")
if len(have) >= 5:
    conds = [tuple(c) for c in cells[have[0]]["eval_conds"]]
    mat = {m: np.array(cells[m]["auc_per_seed_condition"]) for m in have}      # (seeds, n_cond)
    print("\nAUC matrix (rows: training m_need; columns: evaluation m_need), mean over seeds")
    print("train\\eval " + " ".join(f"{c[0]:>6g}" for c in conds))
    for m in have:
        print(f"{m:>10g} " + " ".join(f"{v:6.2f}" for v in mat[m].mean(0)))
    out["h1_matrix"] = {str(m): mat[m].mean(0).tolist() for m in have}
    out["h1_matrix_sd"] = {str(m): mat[m].std(0, ddof=1).tolist() for m in have}
    out["h1_n_seeds"] = {str(m): int(mat[m].shape[0]) for m in have}
    cols, peaks = [], []
    for j, c in enumerate(conds):
        x = np.concatenate([[m] * mat[m].shape[0] for m in have]).astype(float)
        y = np.concatenate([mat[m][:, j] for m in have])
        r = two_lines(x, y)
        rl = two_lines(np.log2(x), y)
        r["log2_sensitivity"] = dict(xc=2 ** rl["xc"], u_supported=rl["u_supported"], b1=rl["b1"], b2=rl["b2"], p1=rl["p1"], p2=rl["p2"])
        r["eval_m"] = c[0]
        cols.append(r)
        peaks.append((c[0], r["xc"]))
        print(f"eval {c[0]:>4g}: breakpoint {r['xc']:.2f}, slope1 {r['b1']:+.3f} (p {r['p1']:.3g}), slope2 {r['b2']:+.3f} (p {r['p2']:.3g}), "
              f"U {'yes' if r['u_supported'] else 'no'}; log2 x: U {'yes' if rl['u_supported'] else 'no'}")
    out["h1_columns"] = cols
    out["h1_all_columns_pass"] = bool(all(c["u_supported"] for c in cols))
    pe = np.array(peaks)
    slope = stats.linregress(pe[:, 0], pe[:, 1])
    ci = (slope.slope - 1.96 * slope.stderr, slope.slope + 1.96 * slope.stderr)
    out["h1_peak_tracking"] = dict(slope=slope.slope, ci95=ci, home_ruled_out=bool(ci[0] <= 0 <= ci[1] and not (ci[0] <= 1 <= ci[1])))
    print(f"peak tracking: slope {slope.slope:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]; home advantage ruled out: {out['h1_peak_tracking']['home_ruled_out']}")
    print(f"H1 (every column passes and home advantage ruled out): {out['h1_all_columns_pass'] and out['h1_peak_tracking']['home_ruled_out']}")

# ---------------- H3 density x stakes (m_need 1, evaluated at m_need 1)
def auc_at_1(s):
    conds = [tuple(c) for c in s["eval_conds"]]
    j = conds.index((1.0, 1.0))
    return np.array(s["auc_per_seed_condition"])[:, j]

h3 = {"dense_death": cells.get(1), "dense_floor": load("h3_dense_floor"), "sparse_death": load("h3_sparse_death"),
      "sparse_floor": load("h3_sparse_floor")}
if all(v is not None for v in h3.values()):
    A = {k: auc_at_1(v) for k, v in h3.items()}
    print("\nH3 (AUC at 1.0x): " + ", ".join(f"{k} {v.mean():.2f} +- {v.std(ddof=1):.2f} (n {len(v)})" for k, v in A.items()))
    t = stats.ttest_ind(A["sparse_death"], A["sparse_floor"], equal_var=False, alternative="greater")
    td = stats.ttest_ind(A["dense_death"], A["dense_floor"], equal_var=False)
    out["h3"] = dict({k: [float(v.mean()), float(v.std(ddof=1)), len(v)] for k, v in A.items()},
                     stakes_sparse=dict(diff=float(A["sparse_death"].mean() - A["sparse_floor"].mean()), t=float(t.statistic), p_one_sided=float(t.pvalue)),
                     stakes_dense=dict(diff=float(A["dense_death"].mean() - A["dense_floor"].mean()), t=float(td.statistic), p=float(td.pvalue)),
                     density_with_death=float(A["dense_death"].mean() - A["sparse_death"].mean()))
    print(f"stakes effect, sparse row: {out['h3']['stakes_sparse']['diff']:+.3f} (one-sided p {t.pvalue:.3g}); dense row: {out['h3']['stakes_dense']['diff']:+.3f} (p {td.pvalue:.3g})")

# ---------------- H14 input ablations
for name in ("abl_no_dmg", "abl_no_dc"):
    s = load(name)
    if s is not None and cells.get(1) is not None:
        a, b = auc_at_1(cells[1]), auc_at_1(s)
        t = stats.ttest_ind(a, b, equal_var=False)
        out[name] = dict(full=float(a.mean()), ablated=float(b.mean()), diff=float(a.mean() - b.mean()), t=float(t.statistic), p=float(t.pvalue),
                         life_full=cells[1]["mean_lifespan"], life_ablated=s["mean_lifespan"])
        print(f"{name}: full {a.mean():.2f} vs ablated {b.mean():.2f}, diff {a.mean() - b.mean():+.3f} (p {t.pvalue:.3g}); lifespan {cells[1]['mean_lifespan']:.0f} vs {s['mean_lifespan']:.0f}")

# ---------------- yoked lifespans
for m in (6, 0.25):
    s = load(f"yoked1_from_m{m:g}")
    if s is not None and cells.get(m) is not None and cells.get(1) is not None:
        conds = [tuple(c) for c in s["eval_conds"]]
        ya, pa, na = (np.array(x["auc_per_seed_condition"]) for x in (s, cells[m], cells[1]))
        out[f"yoked_from_{m:g}"] = dict(yoked=ya.mean(0).tolist(), pressure_arm=pa.mean(0).tolist(), native=na.mean(0).tolist(),
                                        life=[s["mean_lifespan"], cells[m]["mean_lifespan"], cells[1]["mean_lifespan"]])
        print(f"yoked from {m:g}x (life {s['mean_lifespan']:.0f} vs arm {cells[m]['mean_lifespan']:.0f}): mean AUC over columns "
              f"yoked {ya.mean():.2f}, pressure arm {pa.mean():.2f}, native {na.mean():.2f}")

json.dump(out, open(f"{ROOT}/analysis.json", "w"), indent=1, default=float)

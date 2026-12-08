"""BUILD_v6 Stage 2: the repaired organism (BUILD_v6.md section 6). Run from ~/organism: python src/scripts/analyze_build_s2.py
Arms (20 seeds, seed0 300): ctrl (Line A, fixed temperature), B, F0, F1, F2. Predictions: F1 > F0 and F2 > F1 (one-sided
Welch p < 0.05); F2 >= ctrl - 0.25. Function metrics are the last-20-update means in summary.json "last".
Writes results/v6/s2/analysis.json.
"""
import json
import os

import numpy as np
from scipy import stats

R = "results/v6/s2"
ARMS = ["ctrl", "B", "F0", "F1", "F2"]
FN = ["acc1", "code_acc", "planned", "L_pl", "I", "kappa", "cur_frac", "snr", "snr_ema", "zeta", "att_ent", "approx_kl", "ent", "tau"]


def load(a):
    """One arm; arms split into seed blocks after an out-of-memory error (e.g. F1_s300 + F1_s310, 10 seeds each) are pooled."""
    parts = [f"{R}/{d}" for d in sorted(os.listdir(R)) if d.startswith(f"{a}_s3") and os.path.exists(f"{R}/{d}/summary.json")]
    if not parts:
        return None
    ss = [json.load(open(f"{p}/summary.json")) for p in parts]
    auc = np.concatenate([np.array(s["auc_per_seed_condition"])[:, 0] for s in ss])
    curve = np.concatenate([np.array(s["eval_score"])[:, :, 0] for s in ss]).mean(0)
    s = dict(ss[0], wall_s=sum(x["wall_s"] for x in ss), blocks=[os.path.basename(p) for p in parts])
    return dict(auc=auc, s=s, curve=curve)


A = {a: load(a) for a in ARMS}
out = dict(arms={})
for a, r in A.items():
    if r is None:
        print(f"{a}: missing"); continue
    L = r["s"].get("last", {})
    row = dict(auc_mean=float(r["auc"].mean()), auc_sd=float(r["auc"].std(ddof=1)), n=int(len(r["auc"])), curve=np.round(r["curve"], 2).tolist(),
               life=r["s"]["mean_lifespan"], wall_s=r["s"]["wall_s"], **{k: float(np.mean(L[k])) for k in FN if k in L})
    out["arms"][a] = row
    fn = " ".join(f"{k} {row[k]:.3g}" for k in FN if k in row)
    print(f"{a} | {row['auc_mean']:.3f} ± {row['auc_sd']:.3f} ({row['n']}) | curve {row['curve']} | life {row['life']:.0f} | wall {row['wall_s']:.0f} s | {fn}")


def gt(x, y, name):
    if A[x] is None or A[y] is None:
        return None
    t = stats.ttest_ind(A[x]["auc"], A[y]["auc"], equal_var=False, alternative="greater")
    d = float(A[x]["auc"].mean() - A[y]["auc"].mean())
    print(f"  {name}: {d:+.3f}, one-sided p {t.pvalue:.3g}")
    out[name] = dict(diff=d, p_one=float(t.pvalue), holds=bool(t.pvalue < 0.05))
    return out[name]


print("predictions:")
gt("F1", "F0", "F1 > F0 (the fixes help)")
gt("F2", "F1", "F2 > F1 (planning helps)")
gt("F0", "B", "F0 > B (modules help, unrepaired)")
gt("F2", "B", "F2 > B (the whole repaired organism beats its backbone)")
if A["F2"] is not None and A["ctrl"] is not None:
    d = float(A["F2"]["auc"].mean() - A["ctrl"]["auc"].mean())
    t = stats.ttest_ind(A["F2"]["auc"], A["ctrl"]["auc"], equal_var=False)
    out["F2 vs ctrl"] = dict(diff=d, p_two=float(t.pvalue), within_025=bool(d >= -0.25))
    print(f"  F2 vs ctrl: {d:+.3f} (two-sided p {t.pvalue:.3g}); within 0.25: {d >= -0.25}")
json.dump(out, open(f"{R}/analysis.json", "w"), indent=1)

"""H1 confirmatory test, declared in STAGE_REPORT before launch (28 Sep 00:40 UTC): fresh seeds 30-49, m_need 1, 6, 24,
evaluated at (1, 1). Confirmed iff AUC(6x) > AUC(1x) and AUC(6x) > AUC(24x), each one-sided Welch p < 0.05.
Run from ~/organism; writes results/v5/lineA_conf/confirmatory.json.
"""
import json

import numpy as np
from scipy import stats

R = "results/v5/lineA_conf"
a = {m: np.array(json.load(open(f"{R}/m{m}_s30/summary.json"))["auc_per_seed_condition"])[:, 0] for m in ("1", "6", "24")}
for m, v in a.items():
    print(f"m_need {m}: AUC {v.mean():.3f} ± {v.std(ddof=1):.3f} (n {len(v)})")
out = dict(auc={m: v.tolist() for m, v in a.items()})
for lo in ("1", "24"):
    t = stats.ttest_ind(a["6"], a[lo], equal_var=False, alternative="greater")
    d = float(a["6"].mean() - a[lo].mean())
    print(f"6x > {lo}x: diff {d:+.3f}, Welch t {t.statistic:.2f}, one-sided p {t.pvalue:.3g}")
    out[f"six_gt_{lo}"] = dict(diff=d, t=float(t.statistic), p_one=float(t.pvalue))
out["confirmed"] = bool(out["six_gt_1"]["p_one"] < 0.05 and out["six_gt_24"]["p_one"] < 0.05)
print("confirmed:", out["confirmed"])
json.dump(out, open(f"{R}/confirmatory.json", "w"), indent=1)

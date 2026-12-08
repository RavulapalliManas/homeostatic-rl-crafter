"""Line A extras: H4 (development: weaning on the global clock at T_wean 50k and 200k, vs no development) and the
predation axis (m_pred 0.5, 1, 2 at m_need 1). All 10 seeds (0-9); control = v5/lineA/h1_m1 (m_pred 1, no development).
One-sided Welch tests for H4 (development > none); two-sided for predation. Run from ~/organism.
"""
import json

import numpy as np
from scipy import stats

R = "results/v5/lineA"


def auc(arm, cond):
    s = json.load(open(f"{R}/{arm}/summary.json"))
    conds = [tuple(float(x) for x in c) for c in s["eval_conds"]]
    return np.array(s["auc_per_seed_condition"])[:, conds.index(cond)] if cond in conds else None


out = {}
c = auc("h1_m1", (1.0, 1.0))
print(f"control (no development, m_pred 1): {c.mean():.3f} ± {c.std(ddof=1):.3f} (n {len(c)})")
for arm in ("h4_dev_tw50k", "h4_dev_tw200k"):
    a = auc(arm, (1.0, 1.0))
    t = stats.ttest_ind(a, c, equal_var=False, alternative="greater")
    print(f"{arm}: {a.mean():.3f} ± {a.std(ddof=1):.3f} (n {len(a)}); diff {a.mean() - c.mean():+.3f}, one-sided p {t.pvalue:.3g}")
    out[arm] = dict(auc=a.tolist(), diff=float(a.mean() - c.mean()), p_one=float(t.pvalue))
print("predation axis, rows = training m_pred, columns = evaluation m_pred (m_need 1):")
tab = {}
for tr, arm in ((0.5, "pred_m0.5"), (1.0, "h1_m1"), (2.0, "pred_m2")):
    tab[tr] = {}
    for ev in (0.5, 1.0, 2.0):
        a = auc(arm, (1.0, ev))
        tab[tr][ev] = None if a is None else dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), n=int(len(a)))
    print(f"  train {tr:g}: " + ", ".join(f"eval {ev:g} " + ("n/a" if v is None else f"{v['mean']:.3f} ± {v['sd']:.3f}") for ev, v in tab[tr].items()))
for arm in ("pred_m0.5", "pred_m2"):
    a = auc(arm, (1.0, 1.0))
    t = stats.ttest_ind(a, c, equal_var=False)
    print(f"{arm} vs m_pred 1 at eval (1, 1): diff {a.mean() - c.mean():+.3f}, two-sided p {t.pvalue:.3g}")
    out[f"{arm}_vs_1_at_eval_1"] = dict(diff=float(a.mean() - c.mean()), p_two=float(t.pvalue))
a, b = auc("pred_m0.5", (1.0, 2.0)), auc("pred_m2", (1.0, 2.0))
t = stats.ttest_ind(a, b, equal_var=False)
print(f"at eval m_pred 2: trained 0.5 vs trained 2: diff {a.mean() - b.mean():+.3f}, two-sided p {t.pvalue:.3g}")
out["eval2_train0.5_vs_train2"] = dict(diff=float(a.mean() - b.mean()), p_two=float(t.pvalue))
out["predation_table"] = {str(k): {str(e): v for e, v in r.items()} for k, r in tab.items()}
json.dump(out, open(f"{R}/extras_analysis.json", "w"), indent=1)

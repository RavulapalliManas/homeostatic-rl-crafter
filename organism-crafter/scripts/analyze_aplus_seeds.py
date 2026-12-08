"""Line A+ memory comparison with the replication seeds: AUC at eval condition (1, 1).

Replication = seeds 10-29 (ctrl_s10 vs mem_pos_s10). Pooled = those plus seeds 0-9 (v5/lineA/h1_m1 vs
v5/lineAplus/mem_pos). One-sided Welch t-tests (memory > control). Run from ~/organism.
"""
import json

import numpy as np
from scipy import stats

R = "results/v5"


def auc(path, cond=(1.0, 1.0)):
    s = json.load(open(f"{path}/summary.json"))
    conds = [tuple(float(x) for x in c) for c in s["eval_conds"]]
    j = conds.index(cond)
    a = np.array(s["auc_per_seed_condition"])[:, j]
    final = np.array(s["eval_score"])[:, -1, j]
    return a, final


def compare(name, c, m):
    t = stats.ttest_ind(m, c, equal_var=False, alternative="greater")
    print(f"{name}: control {c.mean():.3f} ± {c.std(ddof=1):.3f} (n {len(c)}), memory {m.mean():.3f} ± {m.std(ddof=1):.3f} "
          f"(n {len(m)}), diff {m.mean() - c.mean():+.3f}, Welch t {t.statistic:.2f}, one-sided p {t.pvalue:.3g}")
    return dict(control=c.tolist(), memory=m.tolist(), diff=float(m.mean() - c.mean()), t=float(t.statistic), p=float(t.pvalue))


c0, cf0 = auc(f"{R}/lineA/h1_m1")
m0, mf0 = auc(f"{R}/lineAplus/mem_pos")
c1, cf1 = auc(f"{R}/lineAplus/ctrl_s10")
m1, mf1 = auc(f"{R}/lineAplus/mem_pos_s10")
out = dict(original=compare("original seeds 0-9, AUC", c0, m0),
           replication=compare("replication seeds 10-29, AUC", c1, m1),
           pooled=compare("pooled seeds 0-29, AUC", np.r_[c0, c1], np.r_[m0, m1]),
           replication_final=compare("replication, final checkpoint", cf1, mf1),
           pooled_final=compare("pooled, final checkpoint", np.r_[cf0, cf1], np.r_[mf0, mf1]))
json.dump(out, open(f"{R}/lineAplus/seeds_analysis.json", "w"), indent=1)

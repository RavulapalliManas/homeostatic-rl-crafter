"""SPEC_v5 Line B analysis: the organism agent vs the model-free organism control (Line A, m_need 1), and removal
ablations (17.6). Reads results/v5/lineB/*/summary.json and results/v5/lineA/h1_m1/summary.json (the control).
Outcome: AUC at evaluation condition (1, 1) per seed; Welch t-tests; also training Crafter score and lifespan.
Writes results/v5/lineB/analysis.json.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/organism/results/v5")


def load(path):
    f = f"{ROOT}/{path}/summary.json"
    return json.load(open(f)) if os.path.exists(f) else None


def auc1(s):
    conds = [tuple(c) for c in s["eval_conds"]]
    return np.array(s["auc_per_seed_condition"])[:, conds.index((1.0, 1.0))]


out = {}
ctrl = load("lineA/h1_m1")
full = load("lineB/full")
arms = ["no_memory", "no_pi", "no_priority", "no_emotion", "no_wm", "no_halting", "no_curiosity", "no_dmg_dc"]
rows = []
if full is not None:
    F = auc1(full)
    rows.append(("organism (full)", F, full))
    if ctrl is not None:
        C = auc1(ctrl)
        rows.insert(0, ("model-free control (Line A, 1.0x)", C, ctrl))
        t = stats.ttest_ind(F, C, equal_var=False)
        out["full_vs_control"] = dict(full=float(F.mean()), control=float(C.mean()), diff=float(F.mean() - C.mean()),
                                      t=float(t.statistic), p=float(t.pvalue), n=[len(F), len(C)])
    for a in arms:
        s = load(f"lineB/{a}")
        if s is None:
            continue
        A = auc1(s)
        rows.append((a, A, s))
        t = stats.ttest_ind(F, A, equal_var=False)
        out[a] = dict(ablated=float(A.mean()), full=float(F.mean()), removal_cost=float(F.mean() - A.mean()), t=float(t.statistic),
                      p=float(t.pvalue), n=len(A), life=s["mean_lifespan"],
                      train_score=float(np.mean(s["train_score_per_seed"])))
print(f"{'arm':38s} {'AUC(1,1)':>16s} {'train score':>12s} {'lifespan':>9s} {'n':>3s}")
for name, v, s in rows:
    print(f"{name:38s} {v.mean():7.2f} +- {v.std(ddof=1):5.2f} {np.mean(s['train_score_per_seed']):12.2f} {s['mean_lifespan']:9.0f} {len(v):3d}")
for k, v in out.items():
    if "p" in v:
        print(f"{k}: diff {v.get('diff', v.get('removal_cost')):+.3f}, p {v['p']:.3g}")
os.makedirs(f"{ROOT}/lineB", exist_ok=True)
json.dump(out, open(f"{ROOT}/lineB/analysis.json", "w"), indent=1)

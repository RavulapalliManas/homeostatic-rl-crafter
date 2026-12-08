"""H1 on the extended pressure range (replication seeds 10-29, eval (1, 1)): levels 0.25, 1, 1.5, 6, 12, 24.

Uses the same two-lines test (Robin Hood breakpoint) as scripts/analyze_v5_lineA.py, loaded from that file so the
algorithm is identical. x = m_need (as specified) and log2 m_need (sensitivity). Also a pooled sensitivity that adds the
original seeds 0-9 at levels 0.25-6. Run from ~/organism; writes results/v5/lineA_rep/h1_extended.json.
"""
import json
import os

import numpy as np

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_v5_lineA.py")).read()
_ns = {}
exec(_src[:_src.index("def load(")], _ns)
two_lines = _ns["two_lines"]
R = "results/v5"


def auc(path):
    s = json.load(open(f"{path}/summary.json"))
    j = [tuple(float(x) for x in c) for c in s["eval_conds"]].index((1.0, 1.0))
    return np.array(s["auc_per_seed_condition"])[:, j]


rep = {0.25: "lineA_rep/m0.25_s10", 1.0: "lineAplus/ctrl_s10", 1.5: "lineA_rep/m1.5_s10", 6.0: "lineA_rep/m6_s10",
       12.0: "lineA_rep/m12_s10", 24.0: "lineA_rep/m24_s10"}
x, y = [], []
for m, p in rep.items():
    a = auc(f"{R}/{p}")
    x += [m] * len(a); y += a.tolist()
    print(f"m_need {m:g}: AUC {a.mean():.3f} ± {a.std(ddof=1):.3f} (n {len(a)})")
x, y = np.array(x), np.array(y)
out = dict(replication_linear=two_lines(x, y), replication_log2=two_lines(np.log2(x), y))
xo, yo = [], []
for m in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]:
    a = auc(f"{R}/lineA/h1_m{m:g}")
    xo += [m] * len(a); yo += a.tolist()
xp, yp = np.r_[x, xo], np.r_[y, yo]
out.update(pooled_linear=two_lines(xp, yp), pooled_log2=two_lines(np.log2(xp), yp), n_rep=int(len(y)), n_pooled=int(len(yp)))
for k in ("replication_linear", "replication_log2", "pooled_linear", "pooled_log2"):
    r = out[k]
    print(f"{k}: breakpoint {r['xc']:.3g}, slope1 {r['b1']:+.3f} (p {r['p1']:.2g}), slope2 {r['b2']:+.3f} (p {r['p2']:.2g}), "
          f"inverted U supported: {r['u_supported']}")
json.dump(out, open(f"{R}/lineA_rep/h1_extended.json", "w"), indent=1)

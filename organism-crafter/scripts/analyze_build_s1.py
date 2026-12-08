"""BUILD_v6 Stage 1: backbone parity (BUILD_v6.md section 3). Run from ~/organism: python src/scripts/analyze_build_s1.py
Screen (seed0 100, 10 seeds): picks the candidate with the highest mean AUC. Confirm (seed0 200, 20 seeds): the gate is
candidate AUC >= control - 0.25 and candidate > bare (one-sided Welch p < 0.05). Control: results/v6/s0/a1_m1.
Writes results/v6/s1/analysis.json.
"""
import json
import os

import numpy as np
from scipy import stats

R = "results/v6/s1"
ARMS = ["bare", "ln", "pool", "skip", "all"]


def load(path):
    if not os.path.exists(f"{path}/summary.json"):
        return None
    s = json.load(open(f"{path}/summary.json"))
    return dict(auc=np.array(s["auc_per_seed_condition"])[:, 0], s=s, curve=np.array(s["eval_score"]).mean(0)[:, 0])


def table(seed0):
    rows = {}
    for a in ARMS:
        r = load(f"{R}/{a}_s{seed0}")
        if r is None:
            continue
        L, s = r["s"]["last"], r["s"]
        g = lambda k: float(np.mean(L[k])) if k in L else float("nan")
        rows[a] = dict(auc_mean=float(r["auc"].mean()), auc_sd=float(r["auc"].std(ddof=1)), n=int(len(r["auc"])), auc=r["auc"].tolist(),
                       curve=np.round(r["curve"], 2).tolist(), approx_kl=g("approx_kl"), clipfrac=g("clipfrac"), ent=g("ent"),
                       g_total=g("g_total"), g_trunk=g("g_trunk"), g_heads=g("g_heads"), g_perception=g("g_perception"),
                       params=s.get("param_count", {}).get("total"), wall_s=s["wall_s"], life=s["mean_lifespan"])
        x = rows[a]
        print(f"{a}_s{seed0} | {x['auc_mean']:.3f} ± {x['auc_sd']:.3f} ({x['n']}) | curve {x['curve']} | KL {x['approx_kl']:.4f} | "
              f"clip {x['clipfrac']:.4f} | ent {x['ent']:.3f} | grad total {x['g_total']:.3f} | params {x['params']} | wall {x['wall_s']:.0f} s")
    return rows


out = {}
print("== screen (seed0 100) ==")
scr = table(100)
out["screen"] = scr
if "bare" in scr:
    for a, x in scr.items():
        if a != "bare":
            t = stats.ttest_ind(x["auc"], scr["bare"]["auc"], equal_var=False)
            x["diff_vs_bare"], x["p_two"] = x["auc_mean"] - scr["bare"]["auc_mean"], float(t.pvalue)
            print(f"  {a} - bare: {x['diff_vs_bare']:+.3f} (two-sided p {t.pvalue:.3g})")
fixes = {a: x for a, x in scr.items() if a != "bare"}
if fixes:
    out["candidate"] = max(fixes, key=lambda a: fixes[a]["auc_mean"])
    print("candidate:", out["candidate"])
print("== confirm (seed0 200) ==")
conf = table(200)
out["confirm"] = conf
ctrl = load("results/v6/s0/a1_m1")
cand = out.get("candidate")
if cand in conf and "bare" in conf and ctrl is not None:
    c, b, k = np.array(conf[cand]["auc"]), np.array(conf["bare"]["auc"]), ctrl["auc"]
    t = stats.ttest_ind(c, b, equal_var=False, alternative="greater")
    tk = stats.ttest_ind(c, k, equal_var=False)
    gate = bool(c.mean() >= k.mean() - 0.25 and t.pvalue < 0.05)
    out["gate"] = dict(candidate=cand, candidate_auc=float(c.mean()), bare_auc=float(b.mean()), control_auc=float(k.mean()),
                       candidate_minus_bare=float(c.mean() - b.mean()), p_one_vs_bare=float(t.pvalue),
                       candidate_minus_control=float(c.mean() - k.mean()), p_two_vs_control=float(tk.pvalue), passes=gate)
    print(f"gate: {cand} {c.mean():.3f} vs bare {b.mean():.3f} ({c.mean() - b.mean():+.3f}, one-sided p {t.pvalue:.3g}); "
          f"control {k.mean():.3f} ({c.mean() - k.mean():+.3f}, two-sided p {tk.pvalue:.3g}); passes: {gate}")
json.dump(out, open(f"{R}/analysis.json", "w"), indent=1)

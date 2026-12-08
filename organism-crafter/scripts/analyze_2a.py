"""Stage 2A analysis (SPEC_v3.md section 9.1, Stage 2A): cheapest H1 check and the sigma pilot.

Reads results/stage2a/p{0.5,2.0}_omega{fixed,price}/summary.json. Outcome per seed and evaluation condition:
the H1 metric (mean Crafter score over the 8 cross-evaluation checkpoints). Reports, with n = seeds per cell:
  1. the 2 x 2 x 2 table (training pressure x omega mode x evaluation pressure), mean and SD;
  2. the pressure effect (0.5x minus 2.0x training) inside each evaluation column, omega fixed and omega(lambda),
     with Welch t-tests; if the difference shrinks with omega fixed, the v1 effect was the payment schedule;
  3. the home-advantage check: does each evaluation column favour the arm trained at that pressure?
  4. the sigma pilot (omega-fixed cells): pooled SD, its 95% upper bound, seeds per arm for candidate effects.
Writes results/stage2a/analysis.json.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/organism/results/stage2a")
cells = {}
for p in ("0.5", "2.0"):
    for om in ("fixed", "price"):
        s = json.load(open(f"{ROOT}/p{p}_omega{om}/summary.json"))
        cells[(p, om)] = dict(auc=np.array(s["auc_per_seed_condition"]), evp=s["eval_pressures"],
                              train=np.array(s["train_score_per_seed"]), life=s["mean_lifespan"],
                              zeta=s["zeta_final"])
evp = cells[("0.5", "fixed")]["evp"]
out = dict(eval_pressures=evp, table={}, pressure_effect={}, home_advantage={}, sigma_pilot={})

print("H1 metric (mean eval score over 8 checkpoints), mean +- SD, n seeds per cell")
for (p, om), c in cells.items():
    row = {f"eval{e}": [float(c["auc"][:, j].mean()), float(c["auc"][:, j].std(ddof=1)), int(len(c["auc"]))] for j, e in enumerate(evp)}
    out["table"][f"train{p}_omega{om}"] = row | {"train_score": float(c["train"].mean()), "lifespan": c["life"]}
    print(f"  train {p}x omega {om:5s}: " + "  ".join(f"eval {e}x {v[0]:.2f} +- {v[1]:.2f}" for e, v in zip(evp, row.values())) +
          f"  | training score {c['train'].mean():.2f}, lifespan {c['life']:.0f}")

print("\nPressure effect (train 0.5x minus train 2.0x) within each evaluation column, Welch t-test")
for om in ("fixed", "price"):
    for j, e in enumerate(evp):
        a, b = cells[("0.5", om)]["auc"][:, j], cells[("2.0", om)]["auc"][:, j]
        t = stats.ttest_ind(a, b, equal_var=False)
        out["pressure_effect"][f"omega{om}_eval{e}"] = dict(diff=float(a.mean() - b.mean()), t=float(t.statistic), p=float(t.pvalue))
        print(f"  omega {om:5s}, eval {e}x: diff {a.mean() - b.mean():+.3f}, t {t.statistic:.2f}, p {t.pvalue:.3g}")

print("\nHome advantage: within each evaluation column, which training arm scores higher? (omega fixed)")
for j, e in enumerate(evp):
    scores = {p: cells[(p, "fixed")]["auc"][:, j].mean() for p in ("0.5", "2.0")}
    best = max(scores, key=scores.get)
    out["home_advantage"][f"eval{e}"] = dict(best_train=best, home=(float(best) == float(e)))
    print(f"  eval {e}x: best training arm {best}x ({'home arm' if float(best) == float(e) else 'not the home arm'})")

print("\nSigma pilot (omega fixed cells), per evaluation condition")
for j, e in enumerate(evp):
    x = [cells[(p, "fixed")]["auc"][:, j] for p in ("0.5", "2.0")]
    df = sum(len(v) - 1 for v in x)
    sd = np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in x) / df)
    upper = sd * np.sqrt(df / stats.chi2.ppf(0.025, df))
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    need = {f"delta{d}": int(np.ceil(max(5, 2 * z ** 2 * upper ** 2 / d ** 2))) for d in (0.1, 0.25, 0.5)}
    out["sigma_pilot"][f"eval{e}"] = dict(pooled_sd=float(sd), df=int(df), upper95=float(upper), seeds_per_arm=need)
    print(f"  eval {e}x: pooled SD {sd:.3f} (df {df}), 95% upper {upper:.3f}; seeds per arm for delta 0.1/0.25/0.5: "
          f"{need['delta0.1']}/{need['delta0.25']}/{need['delta0.5']}")

json.dump(out, open(f"{ROOT}/analysis.json", "w"), indent=1)

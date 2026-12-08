"""H1 rising line, replication (seeds 10-29) pooled with the original seeds (0-9), evaluated at (1, 1).

Per arm: AUC mean, SD, n; Welch tests against m_need 1; per-achievement evaluation rates (mean over the 8
checkpoints) for the achievements that differ most between m_need 6 and 1; evaluation lifespan. Run from ~/organism.
Achievement order is craftax_classic.constants.Achievement.
"""
import json

import numpy as np
from craftax.craftax_classic.constants import Achievement
from scipy import stats

R = "results/v5"
NAMES = [a.name.lower() for a in Achievement]


def load(path, cond=(1.0, 1.0)):
    s = json.load(open(f"{path}/summary.json"))
    j = [tuple(float(x) for x in c) for c in s["eval_conds"]].index(cond)
    e = np.load(f"{path}/evals.npz")
    return np.array(s["auc_per_seed_condition"])[:, j], e["rates"][:, :, j].mean(1), e["life"][:, :, j].mean(1)


arms = {m: [load(f"{R}/lineA/h1_m{m}"), load(f"{R}/lineA_rep/m{m}_s10" if m != "1" else f"{R}/lineAplus/ctrl_s10")]
        for m in ["0.25", "1", "1.5", "6"]}
pooled = {m: tuple(np.concatenate([v[0][i], v[1][i]]) for i in range(3)) for m, v in arms.items()}
out = {}
c = pooled["1"][0]
for m, (a, rates, life) in pooled.items():
    t = stats.ttest_ind(a, c, equal_var=False)
    orig, rep = arms[m][0][0], arms[m][1][0]
    print(f"m_need {m}: pooled AUC {a.mean():.3f} ± {a.std(ddof=1):.3f} (n {len(a)}); seeds 0-9 {orig.mean():.3f}, "
          f"seeds 10-29 {rep.mean():.3f}; vs 1.0: {a.mean() - c.mean():+.3f}, Welch p {t.pvalue:.3g}; eval life {life.mean():.1f}")
    out[m] = dict(auc_mean=float(a.mean()), auc_sd=float(a.std(ddof=1)), n=int(len(a)), orig=float(orig.mean()),
                  rep=float(rep.mean()), diff_vs_1=float(a.mean() - c.mean()), p_two=float(t.pvalue), eval_life=float(life.mean()))
d = pooled["6"][1].mean(0) - pooled["1"][1].mean(0)
order = np.argsort(-np.abs(d))
print("largest per-achievement differences, 6x minus 1x (success rate %, mean over checkpoints, pooled seeds):")
for i in order[:8]:
    print(f"  {NAMES[i]}: 1x {pooled['1'][1][:, i].mean():.1f}, 6x {pooled['6'][1][:, i].mean():.1f}, 0.25x {pooled['0.25'][1][:, i].mean():.1f}")
out["ach_diff_6_minus_1"] = {NAMES[i]: float(d[i]) for i in order}
json.dump(out, open(f"{R}/lineA_rep/pooled_analysis.json", "w"), indent=1)

"""BUILD_v6 Stage 0 on a second metric: reward % (mean achievement unlock rate) next to the Crafter score.

Run from ~/organism: python src/scripts/analyze_s0_reward_pct.py [results/v6/s0]. Prints only; writes nothing.
Both metrics are averaged over the 8 evaluation checkpoints at (1, 1), per seed, from evals.npz `rates`
(seeds x checkpoints x conditions x 22, unlock rates already in percent, ppo_v5.py). The score recomputed here must match
summary.json `eval_score`; the script stops if it does not. Welch tests, two-sided.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

R = sys.argv[1] if len(sys.argv) > 1 else "results/v6/s0"
ARMS = ["a1_m1", "a2_m6", "a3_m24", "a4_m1_fixtau", "a5_m6_fixtau", "a6_m24_fixtau"]
PAIRS = [("a2_m6", "a1_m1"), ("a5_m6_fixtau", "a4_m1_fixtau"), ("a2_m6", "a3_m24"), ("a4_m1_fixtau", "a1_m1"), ("a5_m6_fixtau", "a6_m24_fixtau")]


def load(arm):
    with np.load(f"{R}/{arm}/evals.npz") as e:
        pct = np.asarray(e["rates"][:, :, 0, :])
    if not np.isfinite(pct).all() or np.any((pct < 0) | (pct > 100)):
        raise ValueError(f"{arm}: invalid achievement rates")
    score = np.exp(np.log(1.0 + pct).mean(-1)) - 1.0           # Crafter score, geometric mean over achievements
    ref = np.array(json.load(open(f"{R}/{arm}/summary.json"))["eval_score"])[:, :, 0]
    assert np.abs(score - ref).max() < 1e-4, f"{arm}: recomputed score does not match summary.json"
    return dict(reward_pct=pct.mean(-1).mean(1), score=score.mean(1))


if not Path(R).is_dir():
    raise FileNotFoundError(f"No Stage 0 source results at {R}; no results were reconstructed")
runs = {a: load(a) for a in ARMS if (Path(R) / a / "summary.json").exists()}
if not runs:
    raise FileNotFoundError(f"No Stage 0 arm summaries at {R}")
print("Missing arms:", [a for a in ARMS if a not in runs])
for a, r in runs.items():
    print(f"{a}: n {len(r['score'])}, score {r['score'].mean():.3f}, reward % {r['reward_pct'].mean():.2f}")
for x, y in PAIRS:
    if x not in runs or y not in runs:
        print(f"{x} - {y}: skipped, missing source arm")
        continue
    for m in ("score", "reward_pct"):
        d = runs[x][m].mean() - runs[y][m].mean()
        p = stats.ttest_ind(runs[x][m], runs[y][m], equal_var=False).pvalue
        print(f"{x} - {y}, {m}: {d:+.3f}, two-sided p {p:.3g}")

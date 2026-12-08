"""Retrospective: minimum detectable effect (two-sided alpha 0.05, power 0.8) for the seed counts we used.

delta = (z_0.975 + z_0.8) * sigma * sqrt(2 / n), sigma = pooled within-arm SD of AUC at (1, 1).
Line B sigma from bare + the five add-one arms (n 5 each); Line A sigma from the six 20-seed pressure arms.
Reads summary.json from S3 (tiny files).
"""
import json
import subprocess

import numpy as np
from scipy import stats

B = "s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v5"


def auc(p):
    s = json.loads(subprocess.run(["aws", "s3", "cp", "--quiet", f"{B}/{p}/summary.json", "-"], capture_output=True, check=True).stdout)
    j = [tuple(float(x) for x in c) for c in s["eval_conds"]].index((1.0, 1.0))
    return np.array(s["auc_per_seed_condition"])[:, j]


def pooled(arms):
    xs = [auc(a) for a in arms]
    return float(np.sqrt(sum(((x - x.mean()) ** 2).sum() for x in xs) / sum(len(x) - 1 for x in xs))), sum(len(x) for x in xs)


k = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
sB, nB = pooled([f"lineB/{a}" for a in ("bare", "bare_pri", "bare_mem", "bare_halt", "bare_emo", "bare_pi")])
sA, nA = pooled(["lineAplus/ctrl_s10", "lineA_rep/m0.25_s10", "lineA_rep/m1.5_s10", "lineA_rep/m6_s10", "lineA_rep/m12_s10", "lineA_rep/m24_s10"])
for name, s, ntot in (("Line B (bare + add-ones)", sB, nB), ("Line A (20-seed pressure arms)", sA, nA)):
    print(f"{name}: pooled SD {s:.3f} from {ntot} runs")
    for n in (5, 10, 20, 40):
        print(f"  n {n} per arm: minimum detectable difference {k * s * np.sqrt(2 / n):.2f} AUC")

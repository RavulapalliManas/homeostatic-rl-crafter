"""Does homeostasis trade variance for bias? Test on existing learning curves (Manas's hypothesis, 4 Oct 2026).

If a signal only lowers variance at the cost of bias, its arm should lead early and the lead should shrink or reverse by
1M steps. If the lead holds or grows, the signal is not only a variance-for-bias trade. Per pair: the difference in
evaluation score at each of the 8 checkpoints (125k ... 1M), early half (checkpoints 1-4) vs late half (5-8), and the
across-seed SD of each arm's late-half score (the variance part). Welch tests across seeds. Reads summary.json from S3.
"""
import json
import subprocess

import numpy as np
from scipy import stats

B = "s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results"


def curves(p):
    s = json.loads(subprocess.run(["aws", "s3", "cp", "--quiet", f"{B}/{p}/summary.json", "-"], capture_output=True, check=True).stdout)
    j = [tuple(float(x) for x in c) for c in s["eval_conds"]].index((1.0, 1.0))
    return np.array(s["eval_score"])[:, :, j]                   # (seeds, 8)


PAIRS = [
    ("dense vs sparse reward, death possible (v5, seeds 0-9)", "v5/lineA/h1_m1", "v5/lineA/h3_sparse_death"),
    ("6x vs 1x pressure (seeds 30-49)", "v5/lineA_conf/m6_s30", "v5/lineA_conf/m1_s30"),
    ("6x vs 1x pressure (seeds 200-219)", "v6/s0/a2_m6", "v6/s0/a1_m1"),
    ("6x vs 24x pressure (seeds 200-219)", "v6/s0/a2_m6", "v6/s0/a3_m24"),
    ("fixed vs price-set temperature at 1x (seeds 200-219)", "v6/s0/a4_m1_fixtau", "v6/s0/a1_m1"),
]
out = {}
for name, a, b in PAIRS:
    A, Bc = curves(a), curves(b)
    d = A.mean(0) - Bc.mean(0)
    early = stats.ttest_ind(A[:, :4].mean(1), Bc[:, :4].mean(1), equal_var=False)
    late = stats.ttest_ind(A[:, 4:].mean(1), Bc[:, 4:].mean(1), equal_var=False)
    shrink = stats.ttest_ind(A[:, 4:].mean(1) - A[:, :4].mean(1), Bc[:, 4:].mean(1) - Bc[:, :4].mean(1), equal_var=False)
    r = dict(diff_per_checkpoint=np.round(d, 3).tolist(), early=float(d[:4].mean()), late=float(d[4:].mean()), p_early=float(early.pvalue),
             p_late=float(late.pvalue), p_change=float(shrink.pvalue), sd_late=[float(A[:, 4:].mean(1).std(ddof=1)), float(Bc[:, 4:].mean(1).std(ddof=1))],
             n=[int(len(A)), int(len(Bc))])
    out[name] = r
    print(f"{name} (n {r['n'][0]}, {r['n'][1]})\n  difference per checkpoint: {r['diff_per_checkpoint']}\n"
          f"  early {r['early']:+.3f} (p {r['p_early']:.3g}) | late {r['late']:+.3f} (p {r['p_late']:.3g}) | change late-early p {r['p_change']:.3g} | "
          f"late-half SD {r['sd_late'][0]:.3f} vs {r['sd_late'][1]:.3f}")
json.dump(out, open("/tmp/bias_variance_curves.json", "w"), indent=1)

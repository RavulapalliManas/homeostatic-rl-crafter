"""Temperature implied by the median prior price for the 1x, 6x and 24x Line A arms.

Line A (ppo_v5.py) samples from softmax(logits / tau), tau = tau0 / (1 + lambda / lam_ref). So 1/tau multiplies the
logits: the same parameter step moves the policy 1/tau times as far in logit space. ppo_v5.py does not log approximate KL
or clip fraction, so this is the only step-size quantity available without new runs. Uses the median of lambda over
training (summary.json "median_lambda_prior"); per-step tau varies around it. Reads summary.json from S3 (tiny files).
"""
import json
import subprocess

B = "s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v5"
ARMS = ["lineAplus/ctrl_s10", "lineA_rep/m6_s10", "lineA_rep/m24_s10", "lineA_conf/m1_s30", "lineA_conf/m6_s30", "lineA_conf/m24_s30"]
for p in ARMS:
    s = json.loads(subprocess.run(["aws", "s3", "cp", "--quiet", f"{B}/{p}/summary.json", "-"], capture_output=True, check=True).stdout)
    c, lam = s["config"], s["median_lambda_prior"]
    tau = c.get("tau0", 1.0) / (1 + lam / c["lam_ref"])
    print(f"{p}: m_need {c['m_need']:g}, median lambda {lam:g}, tau {tau:.3f}, 1/tau {1 / tau:.2f}, lifespan {s['mean_lifespan']:.1f}")

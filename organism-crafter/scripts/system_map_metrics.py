"""Per-module function metrics logged overnight, for SYSTEM_MAP.md.

Values are the last logged PPO update of each run (summary.json "last"), mean over the 5 seeds, for three Line B arms:
full (shared world model, freeze at 200k), nofreeze (shared, no freeze) and wmsep_nofreeze (isolated world model, no
freeze). Per-update logs (logs.npz) are on the stopped instances, not on S3, so final-10% averages are not available.
Reads summary.json from S3 (tiny files).
"""
import json
import subprocess

import numpy as np

B = "s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/v5/lineB"
KEYS = ["acc1", "nce", "S", "I", "u", "lam", "L", "att_ent", "writes", "allocs", "slots", "pi_err", "safety", "lc", "lc_frac",
        "zeta", "planned", "ent", "approx_kl", "clipfrac", "vl_loss"]
out = {}
for arm in ("full", "nofreeze", "wmsep_nofreeze"):
    s = json.loads(subprocess.run(["aws", "s3", "cp", "--quiet", f"{B}/{arm}/summary.json", "-"], capture_output=True, check=True).stdout)
    last = s["last"]
    out[arm] = {k: float(np.mean(last[k])) for k in KEYS if k in last}
    out[arm]["mem_slots_M"] = 256 if s["config"]["size"] == "S" else 1024
    print(arm, {k: round(v, 4) for k, v in out[arm].items()})

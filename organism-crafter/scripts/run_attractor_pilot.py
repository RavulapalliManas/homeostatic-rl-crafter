"""Bounded exploratory screen through the existing Line A trainer; never rents GPUs.

Default is a dry run. Execution requires a GPU and a separate approved rental.
Peak nominal rollout: 3 seeds * 32 envs * 64 steps * (1450 input + 784
carry) * 4 bytes = 54,902,784 bytes, before gradients, simulator, and compiler.
Use a 24 GB card with the JAX allocator capped at 8 GB. Shapes are fixed here;
10x more interactions lengthen execution rather than enlarging rollout tensors.
The job deadline does not destroy a rental: use the existing external guard.
Source: Python subprocess.run supports checked exit codes and timeout cleanup.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ARMS = ("off", "fixed", "static", "dynamic", "recurrent", "dynamic_codebook")
ROOT = Path(__file__).resolve().parents[1]


def commands(out):
    common = ["--seeds", "3", "--seed0", "400", "--total_steps", "262144",
              "--n_envs", "32", "--n_steps", "64", "--n_evals", "4", "--n_minibatches", "8",
              "--eval_envs", "32", "--eval_cap", "500", "--eval_seed", "7000",
              "--eval_conds", "1,1", "--pricing", "off", "--lam_bar", "27",
              "--eval_temperature", "0.4065934065934066", "--body_in_encoder", "true",
              "--use_dmg", "false", "--use_dc", "false", "--use_inventory", "true",
              "--use_memory", "false", "--use_position", "false",
              "--save_checkpoints", "true", "--checkpoint_max_mb", "128",
              "--retrieval_slots", "16", "--retrieval_dim", "32", "--retrieval_steps", "4"]
    return {arm: [sys.executable, "-m", "organism.train.ppo_v5", *common,
                  "--retrieval_mode", "dynamic" if arm == "dynamic_codebook" else arm,
                  "--retrieval_bank", "codebook" if arm == "dynamic_codebook" else "episodic",
                  "--out", str(out / arm)] for arm in ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory on the rental")
    parser.add_argument("--execute", action="store_true", help="run only inside an approved GPU lease")
    parser.add_argument("--max-seconds", type=int, default=10800, help="job cap, excluding rental setup and teardown")
    args = parser.parse_args()
    if not 1 <= args.max_seconds <= 10800:
        parser.error("max-seconds must be within the frozen three-hour job allowance")
    out = args.out.resolve()
    plan = dict(question="Does changing retrieval controls within a decision beat static and recurrent retrieval?",
                stage="exploratory", commands=commands(out), replication_unit="independently trained seed",
                root_seed=400, seeds=3, eval_seed=7000, executed_steps_per_seed=262144,
                primary="mean of four checkpoint Crafter scores per seed",
                secondary=["arithmetic achievement percentage", "capped first-life duration", "survival at cap"],
                claim_limits="No confirmation, original Crafter result, or adaptation claim.",
                required_craftax="1.7.0", max_seconds=args.max_seconds,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    # Set allocator settings before importing JAX in this process or its children.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.333"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
    import jax
    if not any(device.platform == "gpu" for device in jax.devices()):
        parser.error("execution requires the approved GPU; CPU training is forbidden")
    if importlib.metadata.version("craftax") != plan["required_craftax"]:
        parser.error("pilot requires Craftax 1.7.0; historical 1.6.1 results are not comparable")
    out.mkdir(parents=True, exist_ok=False)
    from organism.runinfo import code_sha
    plan.update(source_hash=code_sha(), environment=subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
        devices=[str(device) for device in jax.devices()], attempts=[], started_unix=time.time())
    manifest = out / "pilot.json"

    def save():
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(plan, indent=2) + "\n")
        temporary.replace(manifest)

    deadline = time.monotonic() + args.max_seconds
    save()
    jobs = [("optimizer_smoke", [sys.executable, "-m", "pytest", "tests/test_lineA_controls.py",
                                "-q", "-k", "test_retrieval_gpu_optimizer_smoke"])]
    jobs.extend(plan["commands"].items())
    plan["smoke_command"] = jobs[0][1]
    for arm, command in jobs:
        attempt = dict(arm=arm, status="started", started_unix=time.time())
        plan["attempts"].append(attempt)
        save()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            attempt.update(status="not_run_deadline", ended_unix=time.time())
            save()
            raise SystemExit("Job deadline reached; later arms remain unrun")
        try:
            with (out / f"{arm}.log").open("x") as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           timeout=remaining, check=True)
            if arm == "optimizer_smoke":
                attempt.update(status="complete", returncode=completed.returncode, ended_unix=time.time())
                save()
                continue
            summary = json.loads((out / arm / "summary.json").read_text())
            if summary["source_changed_during_run"] or summary["code_sha"] != plan["source_hash"]:
                raise RuntimeError("source changed during pilot")
            metrics = [summary["auc_per_seed_condition"], summary["eval_life"], summary["eval_still_alive"]]
            import numpy as np
            if not all(np.isfinite(np.asarray(metric)).all() for metric in metrics):
                raise RuntimeError("nonfinite pilot outcome; preserve failure and stop")
            attempt.update(status="complete", returncode=completed.returncode,
                           summary=f"{arm}/summary.json")
        except Exception as error:
            attempt.update(status="failed", error=repr(error), ended_unix=time.time())
            save()
            raise
        attempt["ended_unix"] = time.time()
        save()
    plan["status"] = "screen_complete_not_confirmation"
    save()


if __name__ == "__main__":
    main()

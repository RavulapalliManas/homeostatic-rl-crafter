"""Execute bounded integration or continuing training inside an approved lease.

Dry run is the default. This script never rents or destroys hardware. An external
creation-anchored destruction guard remains mandatory. The job timeout includes
all mode processes; the rental deadline also includes setup and output recovery.
One mode/process releases GPU arrays between arms. See the trainer's memory
bound and 16 GiB allocator check. Policy-only checks are the default; --full-cycle
selects one bounded real/world-model/imagined cycle per mode. --training selects
the persistent trainer, with optional production-batch pilots before training.
Children run sequentially, never retaining two model copies. Their shared hard
deadline includes imports, model construction, compilation and evaluation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MODES = ("b0", "attention", "static", "dynamic")


def run_child(command, *, cwd, env, stdout, timeout, log_cap=16 * 1024**2):
    """Drain at most 64 KiB at once; kill and reap on timeout or log overflow."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    errors = []
    def terminate_group():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    def copy_log():
        written = 0
        try:
            while True:
                chunk = process.stdout.read(65536)
                if not chunk:
                    break
                if written + len(chunk) > log_cap:
                    raise OSError("child stdout exceeds its sixteen MiB log allowance")
                stdout.write(chunk)
                stdout.flush()
                written += len(chunk)
        except BaseException as error:
            errors.append(error)
            terminate_group()
    reader = threading.Thread(target=copy_log, daemon=True)
    reader.start()
    try:
        code = process.wait(timeout=timeout)
    except BaseException:
        terminate_group()
        process.wait()
        raise
    finally:
        terminate_group()
        reader.join(timeout=5)
        if reader.is_alive():
            raise TimeoutError("child log drain exceeded the five-second cleanup allowance")
        process.stdout.close()
    if errors:
        raise errors[0]
    if code:
        raise subprocess.CalledProcessError(code, command)


def validate_summary(summary, full_cycle=False):
    if full_cycle:
        expected = {"real_policy": 1, "world_model": 1, "imagined_policy": 1}
        counters = summary.get("counters", {})
        if (summary.get("purpose") != "bounded_scheduler_cycle" or summary.get("stage") != "complete"
                or summary.get("test_backend") is not False or counters != expected
                or any(type(counters.get(key)) is not int for key in expected)):
            raise RuntimeError("child summary does not verify the bounded actual scheduler cycle")
    elif summary["optimizer_updates"] != 1 or summary["world_model_training"]:
        raise RuntimeError("child summary differs from the frozen policy integration scope")


def validate_training(summary, budget, pilot=False):
    cycles = budget // 4608
    warmup = 9216 if pilot else 50000
    imagined_cycles = sum((i + 1) * 4608 >= warmup for i in range(cycles))
    expected = dict(real_policy=cycles * 32, world_model=cycles * 1500,
                    tokenizer=cycles * 25, imagined_policy=imagined_cycles * 300)
    if (summary.get("purpose") != "continuing_corrected_itc_training"
            or summary.get("stage") != "complete" or summary.get("test_backend") is not False
            or summary.get("environment_steps") != cycles * 4608
            or summary.get("completed_cycles") != cycles or summary.get("counters") != expected
            or any(type(summary.get("counters", {}).get(k)) is not int for k in expected)):
        raise RuntimeError("continuing child differs from its declared acquisition/update budget")


def build_jobs(args, out, source):
    """Pure command construction, also used for the immutable dry-run manifest."""
    jobs = []
    def training(mode, seed, pilot):
        name = f"{'pilot' if pilot else 'train'}_{mode}_s{seed}"
        directory = out / name
        budget = 9216 if pilot else args.budget
        command = [sys.executable, "-m", "organism.train.itc_training", "--source", str(source),
            "--out", str(directory), "--mode", mode, "--seed", str(seed), "--budget", str(budget),
            "--accept-budget-floor", "--max-seconds", str(args.max_seconds), "--execute"]
        if pilot:
            command.append("--pilot")
        jobs.append(dict(name=name, mode=mode, seed=seed, kind="training", pilot=pilot,
                         budget=budget, command=command, summary=str(directory / "summary.json")))
        # Restore one pilot checkpoint before spending on the longer branch.
        conditions = ["normal"] if pilot and mode == "dynamic" else []
        if not pilot and args.evaluate:
            conditions = ["normal", "empty"] + (["zero_control"] if mode in ("static", "dynamic") else [])
        for condition in conditions:
            evaluation_name = f"eval_{name}_{condition}"
            checkpoint = directory / f"cycle_{budget // 4608 - 1:06d}" / "policy.flax"
            jobs.append(dict(name=evaluation_name, mode=mode, seed=seed, kind="evaluation",
                condition=condition, summary=str(out / evaluation_name / "summary.json"),
                command=[sys.executable, "-m", "organism.eval.itc_mantle", "--source", str(source),
                    "--config", str(directory / "config.json"), "--checkpoint", str(checkpoint),
                    "--out", str(out / evaluation_name), "--condition", condition, "--execute"]))
    if args.training or args.continuing_pilot:
        if args.pilot_first or args.continuing_pilot:
            for mode in MODES:
                training(mode, args.seeds[0], True)
        if args.training:
            for seed in args.seeds:
                for mode in args.modes:
                    training(mode, seed, False)
        return jobs
    module = "organism.train.itc_world_model" if args.full_cycle else "organism.train.itc_mantle"
    steps = "96" if args.full_cycle else "65"
    for mode in MODES:
        jobs.append(dict(name=mode, mode=mode, kind="gate", summary=str(out / mode / "summary.json"),
            command=[sys.executable, "-m", module, "--source", str(source), "--out", str(out / mode),
                "--mode", mode, "--steps", steps, "--num-envs", "1", "--capacity", "256",
                "--seed", "0", "--execute"]))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--full-cycle", action="store_true", help="run one bounded scheduler cycle per arm")
    profiles.add_argument("--continuing-pilot", action="store_true", help="run two production-batch cycles per arm")
    profiles.add_argument("--training", action="store_true", help="run continuing corrected ITC training")
    parser.add_argument("--pilot-first", action="store_true")
    parser.add_argument("--budget", type=int, default=1000000)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--evaluate", action="store_true", help="evaluate final snapshots on fixed worlds and memory interventions")
    parser.add_argument("--artifact-gib", type=int, default=64, help="aggregate continuing-job artifact allowance")
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()
    continuing = args.training or args.continuing_pilot
    if not 1 <= args.max_seconds <= (172800 if continuing else 7200):
        parser.error("job timeout exceeds its selected profile allowance")
    if args.pilot_first and not args.training or args.evaluate and not continuing:
        parser.error("pilot-first requires training; evaluation requires a continuing profile")
    if args.budget < 4608 or len(set(args.modes)) != len(args.modes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("require a complete collection round and unique modes/seeds")
    if not 1 <= args.artifact_gib <= 512:
        parser.error("aggregate artifact allowance must be within 1..512 GiB")
    if any(not 0 <= seed < 2**31 for seed in args.seeds):
        parser.error("seeds must be unsigned 31-bit integers")
    out, source = args.out.resolve(), args.source.resolve()
    jobs = build_jobs(args, out, source)
    record = dict(purpose="continuing_development" if continuing else ("four_arm_bounded_scheduler_cycle" if args.full_cycle else "four_arm_policy_integration_smoke"),
                  jobs=jobs, max_seconds=args.max_seconds, artifact_cap_gib=args.artifact_gib if continuing else None,
                  world_model_training=continuing or args.full_cycle,
                  imagination_training=continuing or args.full_cycle,
                  efficacy_claim=False, attempts=[],
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not args.execute:
        print(json.dumps(record, indent=2))
        return
    out.mkdir(parents=True, exist_ok=False)
    if continuing and shutil.disk_usage(out).free < (args.artifact_gib + 5) * 1024**3:
        raise OSError("free disk does not cover the aggregate artifacts plus five GiB reserve")
    manifest = out / "run.json"
    environment = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                       XLA_PYTHON_CLIENT_MEM_FRACTION="0.85", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", WANDB_MODE="disabled", WANDB_DISABLED="true",
                       HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    deadline = time.monotonic() + args.max_seconds

    def save():
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(manifest)

    record["started_unix"] = time.time()
    save()
    for job in jobs:
        name, command = job["name"], list(job["command"])
        attempt = dict(name=name, mode=job["mode"], kind=job["kind"], started_unix=time.time(), status="attempted")
        record["attempts"].append(attempt)
        save()
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                raise TimeoutError("job deadline reached before starting this mode")
            if continuing:
                used = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
                available = args.artifact_gib * 1024**3 - used - 1024**3
                if job["kind"] == "training":
                    cap = min(64, available // 1024**3)
                    if cap < 1:
                        raise OSError("aggregate artifact allowance cannot fit another training child")
                    command += ["--artifact-gib", str(cap)]
                elif available < 64 * 1024**2:
                    raise OSError("aggregate artifact allowance cannot fit the evaluation cap")
                attempt.update(artifact_bytes_before=used, executed_command=command)
                save()
            with (out / f"{name}.log").open("xb") as stream:
                run_child(command, cwd=ROOT, env=environment, stdout=stream, timeout=remaining)
            if continuing and sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) > args.artifact_gib * 1024**3:
                raise OSError("child exceeded the aggregate output allowance")
            summary = json.loads(Path(job["summary"]).read_text())
            if job["kind"] == "training":
                validate_training(summary, job["budget"], job["pilot"])
            elif job["kind"] == "evaluation":
                if (summary.get("stage") != "complete" or summary.get("test_backend") is not False
                        or summary.get("episodes") != 100 or summary.get("optimizer_updates") != 0
                        or summary.get("condition") != job["condition"] or summary.get("mode") != job["mode"]):
                    raise RuntimeError("evaluation child differs from its frozen evaluation contract")
            else:
                validate_summary(summary, args.full_cycle)
            attempt.update(status="complete", summary=job["summary"])
        except Exception as error:
            attempt.update(status="failed", error=repr(error), ended_unix=time.time())
            record["status"] = "stopped_after_failure"
            save()
            raise
        attempt["ended_unix"] = time.time()
        save()
    record.update(status="continuing_development_complete_not_confirmatory" if continuing else ("scheduler_cycle_checks_complete_not_efficacy" if args.full_cycle else "integration_checks_complete_not_efficacy"), ended_unix=time.time())
    save()


if __name__ == "__main__":
    main()

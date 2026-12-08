"""Print the time and memory measurements of a baseline reproduction run as JSON.

Usage: python3 measure_run.py <output folder> [--cycles 217] [--steps-per-cycle 4608]

The folder is the OUT folder of run_repro.sh, or a copy of it. The script reads seed*.log,
metrics/seed*.jsonl, gpu_memory_trace.csv and timing.txt. It writes no file. It does not compute scores;
score.py computes the scores.
Memory: text files only, under 10 MB in total for 10 seeds.

Time: the training progress bar in seedK.log shows the elapsed time when each cycle ends. The bar has a
resolution of 1 second. The mean over n cycles is (elapsed at the last cycle - elapsed at cycle 2) / n.
Cycles 1 and 2 include the compilation, so the mean starts after cycle 2.
Host memory: max_rss_kb in each rollout line of metrics/seedK.jsonl. The unit is KiB. The value is the
maximum resident set size of the process up to that line, so it cannot decrease.
GPU memory: gpu_memory_trace.csv holds one nvidia-smi sample every 30 seconds for all seeds of the run.
"""
import argparse
import glob
import json
import os
import re

BAR = re.compile(r"Training:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[((?:\d+:)?\d+:\d+)<")


def seconds(text):
    total = 0
    for part in text.split(":"):
        total = total * 60 + int(part)
    return total


def time_of_seed(path, cycles):
    elapsed = {}
    with open(path, errors="replace") as handle:
        for piece in re.split(r"[\r\n]+", handle.read()):
            match = BAR.search(piece)
            if match and int(match.group(2)) == cycles:
                elapsed.setdefault(int(match.group(1)), seconds(match.group(3)))  # first time the bar shows k
    if not elapsed:
        return {"cycles_done": 0}
    last = max(elapsed)
    out = {"cycles_done": last, "elapsed_s_at_last_cycle": elapsed[last],
           "elapsed_s_at_cycle_2": elapsed.get(2)}
    if 2 in elapsed and last >= 12:
        mean = (elapsed[last] - elapsed[2]) / (last - 2)
        out["mean_s_per_cycle_after_cycle_2"] = round(mean, 3)
        out["n_cycles_in_mean"] = last - 2
        first = max(2, last - 50)
        if first in elapsed:
            recent = (elapsed[last] - elapsed[first]) / (last - first)
            out["mean_s_per_cycle_last_50"] = round(recent, 3)
            out["n_cycles_in_last_50_mean"] = last - first
            out["projected_training_s"] = round(elapsed[last] + recent * (cycles - last), 1)
    return out


def memory_of_seed(path, cycles, steps_per_cycle):
    rows = []
    finished = False
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if "step" in row and "max_rss_kb" in row:
                rows.append(row)
            elif "event" in row:
                finished = True
    out = {"rollout_lines": len(rows), "finished_line": finished}
    if not rows:
        return out
    gib = [row["max_rss_kb"] / 2**20 for row in rows]
    cyc = [row["step"] / steps_per_cycle for row in rows]
    live = [row["live_array_bytes"] / 2**30 for row in rows]
    out.update({
        "last_step": rows[-1]["step"],
        "max_rss_gib_first_line": round(gib[0], 3),
        "max_rss_gib_last_line": round(gib[-1], 3),
        "live_arrays_gib_min": round(min(live), 3),
        "live_arrays_gib_max": round(max(live), 3),
    })
    start = next((i for i, c in enumerate(cyc) if c >= 4), None)
    if start is not None and cyc[-1] - cyc[start] >= 8:
        rise = (gib[-1] - gib[start]) / (cyc[-1] - cyc[start])
        out["max_rss_gib_at_cycle_4_or_first_line_after"] = round(gib[start], 3)
        out["max_rss_rise_gib_per_cycle_from_cycle_4"] = round(rise, 5)
        out["n_cycles_in_rise"] = round(cyc[-1] - cyc[start], 1)
        out["projected_max_rss_gib_at_last_cycle"] = round(gib[-1] + rise * (cycles - cyc[-1]), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--cycles", type=int, default=217)
    parser.add_argument("--steps-per-cycle", type=int, default=4608)
    args = parser.parse_args()

    result = {"folder": os.path.abspath(args.out), "cycles_per_seed": args.cycles, "seeds": {}}
    names = sorted({os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.out, "seed*.log"))}
                   | {os.path.basename(p)[:-6] for p in glob.glob(os.path.join(args.out, "metrics", "seed*.jsonl"))},
                   key=lambda name: int(name[4:]))
    for name in names:
        entry = {}
        log = os.path.join(args.out, name + ".log")
        metrics = os.path.join(args.out, "metrics", name + ".jsonl")
        if os.path.exists(log):
            entry["time"] = time_of_seed(log, args.cycles)
        if os.path.exists(metrics):
            entry["host_memory"] = memory_of_seed(metrics, args.cycles, args.steps_per_cycle)
        result["seeds"][name] = entry

    trace = os.path.join(args.out, "gpu_memory_trace.csv")
    if os.path.exists(trace):
        used = []
        with open(trace) as handle:
            for line in handle:
                match = re.search(r",\s*(\d+)\s*MiB", line)
                if match:
                    used.append(int(match.group(1)))
        result["gpu_memory"] = {"samples": len(used), "max_mib": max(used) if used else None}

    timing = os.path.join(args.out, "timing.txt")
    if os.path.exists(timing):
        with open(timing) as handle:
            result["timing_txt"] = [line.rstrip("\n") for line in handle if line.strip()]
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

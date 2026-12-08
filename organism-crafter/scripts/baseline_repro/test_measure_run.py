"""Known-answer tests for measure_run.py. Pure Python, runs in under one second. No JAX.

Every expected value below was computed by hand from the definitions in measure_run.py, not by measure_run.py.

Usage: python test_measure_run.py
"""
import json
import os
import subprocess
import sys
import tempfile

import measure_run as mr

HERE = os.path.dirname(os.path.abspath(__file__))
CYCLES = 217
STEPS = 4608


def bar(k, elapsed, total=CYCLES):
    """One progress-bar update in the form that the training code prints."""
    minutes, secs = divmod(elapsed, 60)
    hours, minutes = divmod(minutes, 60)
    clock = f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
    return f"Training: {100 * k // total:3d}%|#         | {k}/{total} [{clock}<00:00, 10.00s/it]"


def write_log(path, pieces):
    # The progress bar separates its updates with carriage returns.
    with open(path, "w") as handle:
        handle.write("a setup line\n" + "\r".join(pieces) + "\n")


def write_metrics(path, gib_by_cycle, live_gib=None, finished=False):
    with open(path, "w") as handle:
        for index, gib in enumerate(gib_by_cycle):
            live = 4.0 if live_gib is None else live_gib[index]
            handle.write(json.dumps({"step": STEPS * (index + 1), "max_rss_kb": int(gib * 2**20),
                                     "live_array_bytes": int(live * 2**30), "n_episodes": 10}) + "\n")
        if finished:
            handle.write(json.dumps({"event": "finished"}) + "\n")


def test_clock():
    # 05:40 = 5*60 + 40 = 340 s.  1:02:03 = 3600 + 120 + 3 = 3723 s.
    assert mr.seconds("05:40") == 340
    assert mr.seconds("1:02:03") == 3723


def test_time_excludes_the_first_two_cycles():
    # Cycle 1 ends at 60 s and cycle 2 at 100 s (compilation). Each later cycle takes 5 s, so cycle 30 ends
    # at 100 + 28*5 = 240 s. Mean after cycle 2 = (240 - 100) / 28 = 5.0. A mean over all 30 cycles is 8.0.
    # Projection = 240 + 5.0 * (217 - 30) = 240 + 935 = 1175.0.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.log")
        write_log(path, [bar(1, 60), bar(2, 100)] + [bar(k, 100 + 5 * (k - 2)) for k in range(3, 31)])
        out = mr.time_of_seed(path, CYCLES)
    assert out["cycles_done"] == 30
    assert out["elapsed_s_at_cycle_2"] == 100 and out["elapsed_s_at_last_cycle"] == 240
    assert out["mean_s_per_cycle_after_cycle_2"] == 5.0 and out["n_cycles_in_mean"] == 28, out
    assert out["mean_s_per_cycle_last_50"] == 5.0 and out["n_cycles_in_last_50_mean"] == 28, out
    assert out["projected_training_s"] == 1175.0, out


def test_time_keeps_the_first_update_of_a_cycle_and_ignores_other_bars():
    # Cycle k first shows at 10*k s. Cycles 2 and 14 show again, 5 s and 9 s later. The inner bar and a bar
    # with a different total must not count. Mean = (140 - 20) / 12 = 10.0.
    # With the last update of each cycle, the mean is (149 - 25) / 12 = 10.333.
    pieces = [bar(1, 10), bar(2, 20), "Policy:  25%|##        | 1/4 [00:02<00:06,  2.26s/it]", bar(2, 25),
              bar(2, 7, total=4)]
    pieces += [bar(k, 10 * k) for k in range(3, 15)] + [bar(14, 149)]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.log")
        write_log(path, pieces)
        out = mr.time_of_seed(path, CYCLES)
    assert out["cycles_done"] == 14 and out["elapsed_s_at_cycle_2"] == 20, out
    assert out["elapsed_s_at_last_cycle"] == 140, out
    assert out["mean_s_per_cycle_after_cycle_2"] == 10.0 and out["n_cycles_in_mean"] == 12, out


def test_time_gives_no_mean_below_12_cycles():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.log")
        write_log(path, [bar(k, 10 * k) for k in range(1, 12)])
        out = mr.time_of_seed(path, CYCLES)
        assert out["cycles_done"] == 11 and "mean_s_per_cycle_after_cycle_2" not in out, out
        write_log(path, ["no bar in this log"])
        assert mr.time_of_seed(path, CYCLES) == {"cycles_done": 0}


def test_memory_rise():
    # Lines 1 to 3 hold 2.0, 2.5 and 2.75 GiB. From line 4, the value is 3.0 + 0.25*(k - 4), so line 20
    # holds 7.0 GiB. Rise = (7.0 - 3.0) / (20 - 4) = 0.25 GiB for each cycle over 16 cycles.
    # Projection at cycle 217 = 7.0 + 0.25 * (217 - 20) = 7.0 + 49.25 = 56.25 GiB.
    # Live arrays: 4.0 GiB, with 3.5 GiB in line 5. Minimum 3.5, maximum 4.0.
    gib = [2.0, 2.5, 2.75] + [3.0 + 0.25 * (k - 4) for k in range(4, 21)]
    live = [4.0] * 20
    live[4] = 3.5
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.jsonl")
        write_metrics(path, gib, live)
        out = mr.memory_of_seed(path, CYCLES, STEPS)
    assert out["rollout_lines"] == 20 and out["finished_line"] is False and out["last_step"] == 92160, out
    assert out["max_rss_gib_first_line"] == 2.0 and out["max_rss_gib_last_line"] == 7.0, out
    assert out["live_arrays_gib_min"] == 3.5 and out["live_arrays_gib_max"] == 4.0, out
    assert out["max_rss_gib_at_cycle_4_or_first_line_after"] == 3.0, out
    assert out["max_rss_rise_gib_per_cycle_from_cycle_4"] == 0.25 and out["n_cycles_in_rise"] == 16.0, out
    assert out["projected_max_rss_gib_at_last_cycle"] == 56.25, out


def test_memory_without_rise():
    # 3.5 GiB in line 1, then 5.0 GiB to line 217, and the line of the finished run.
    # Rise = (5.0 - 5.0) / (217 - 4) = 0.0. Projection = 5.0 GiB.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.jsonl")
        write_metrics(path, [3.5] + [5.0] * 216, finished=True)
        out = mr.memory_of_seed(path, CYCLES, STEPS)
    assert out["rollout_lines"] == 217 and out["finished_line"] is True, out
    assert out["max_rss_rise_gib_per_cycle_from_cycle_4"] == 0.0 and out["n_cycles_in_rise"] == 213.0, out
    assert out["projected_max_rss_gib_at_last_cycle"] == 5.0, out


def test_memory_gives_no_rise_below_8_cycles_after_cycle_4():
    # 11 lines: 11 - 4 = 7 cycles, so no rise. 12 lines: 12 - 4 = 8 cycles, so the rise exists.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "seed0.jsonl")
        write_metrics(path, [5.0] * 11)
        assert "max_rss_rise_gib_per_cycle_from_cycle_4" not in mr.memory_of_seed(path, CYCLES, STEPS)
        write_metrics(path, [5.0] * 12)
        assert mr.memory_of_seed(path, CYCLES, STEPS)["max_rss_rise_gib_per_cycle_from_cycle_4"] == 0.0


def test_command_line():
    # Two seeds, 2 and 10. The numeric order is seed2, seed10. The text order is seed10, seed2.
    # GPU trace: 3 samples of 100, 300 and 200 MiB after the header line. Maximum 300.
    timing = ["seed 2 seconds 140 exit 0", "seed 10 seconds 150 exit 0"]
    with tempfile.TemporaryDirectory() as folder:
        os.mkdir(os.path.join(folder, "metrics"))
        for name in ("seed2", "seed10"):
            write_log(os.path.join(folder, name + ".log"), [bar(k, 10 * k) for k in range(1, 15)])
            write_metrics(os.path.join(folder, "metrics", name + ".jsonl"), [5.0] * 14)
        with open(os.path.join(folder, "gpu_memory_trace.csv"), "w") as handle:
            handle.write("timestamp, memory.used [MiB]\n2026/12/08 17:03:01.000, 100 MiB\n"
                         "2026/12/08 17:03:31.000, 300 MiB\n2026/12/08 17:04:01.000, 200 MiB\n")
        with open(os.path.join(folder, "timing.txt"), "w") as handle:
            handle.write("\n".join(timing) + "\n")
        done = subprocess.run([sys.executable, os.path.join(HERE, "measure_run.py"), folder],
                              capture_output=True, text=True, check=True)
        files_after = sorted(os.listdir(folder))
    out = json.loads(done.stdout)
    assert list(out["seeds"]) == ["seed2", "seed10"], list(out["seeds"])
    assert out["cycles_per_seed"] == 217
    assert out["seeds"]["seed10"]["time"]["mean_s_per_cycle_after_cycle_2"] == 10.0
    assert out["seeds"]["seed2"]["host_memory"]["max_rss_gib_last_line"] == 5.0
    assert out["gpu_memory"] == {"samples": 3, "max_mib": 300}, out["gpu_memory"]
    assert out["timing_txt"] == timing, out["timing_txt"]
    # The script writes no file.
    assert files_after == ["gpu_memory_trace.csv", "metrics", "seed10.log", "seed2.log", "timing.txt"], files_after


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} of {len(tests)} tests passed")

"""Known-answer tests for score_arms.py. Every expected value was computed by hand, not by score_arms.py.

Tests 1 to 6 need scipy only. Test 7 imports drive_reward and craftax (JAX on the CPU) to compare protocol.json
with the code and with the run configuration. Memory: under 1 GB. Time: under one minute.

Usage: python test_score_arms.py
"""
import copy
import json
import math
import os
import random
import shutil
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from scipy import stats

import score_arms as sa

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = json.load(open(os.path.join(HERE, "protocol.json")))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def small_protocol():
    p = copy.deepcopy(PROTO)
    p.update(min_env_steps_per_seed=200, body_lines_required=2, steps_per_rollout=100, final_window_steps=100)
    return p


def counts(**kw):
    c = [0.0] * 22
    for k, v in kw.items():
        c[int(k[1:])] = float(v)
    return c


def metric_lines():
    """Two rollout lines of the metrics file. The docstring of test_4 holds the hand calculation."""
    return [
        {"step": 100, "n_episodes": 4, "return_sum": 8.0, "ach_counts": counts(a0=4, a2=2),
         "ach_counts_native": counts(a0=4, a2=2)},
        {"step": 200, "n_episodes": 6, "return_sum": 22.0, "ach_counts": counts(a0=6, a2=4, a5=3),
         "ach_counts_native": counts(a0=6, a2=4, a5=3)},
    ]


def body_lines():
    """Two lines of the body file: two rollouts of 100 steps each."""
    return [
        {"step": 100, "body_steps": 100, "episode_ends": 4,
         "body_food_sum": 700.0, "body_drink_sum": 600.0, "body_energy_sum": 800.0,
         "body_health_sum": 850.0, "body_drive_sum": 50.0, "body_empty_bar_sum": 10.0, "body_sleeping_sum": 5.0,
         "body_own_term_sum": -1.0, "body_added_sum": 2.0, "body_own_term_sq_sum": 3.0, "body_added_sq_sum": 4.0,
         "life_length_sum": 80.0, "end_food_sum": 12.0, "end_drink_sum": 8.0, "end_energy_sum": 20.0,
         "end_health_sum": 4.0, "end_empty_bar_sum": 1.0,
         "age_steps": [40, 30, 20, 10, 0, 0, 0], "age_drive_sum": [4.0, 9.0, 12.0, 25.0, 0.0, 0.0, 0.0],
         "age_empty_bar_sum": [0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 0.0]},
        {"step": 200, "body_steps": 100, "episode_ends": 6,
         "body_food_sum": 650.0, "body_drink_sum": 500.0, "body_energy_sum": 750.0,
         "body_health_sum": 800.0, "body_drive_sum": 30.0, "body_empty_bar_sum": 0.0, "body_sleeping_sum": 15.0,
         "body_own_term_sum": -3.0, "body_added_sum": 0.0, "body_own_term_sq_sum": 5.0, "body_added_sq_sum": 0.0,
         "life_length_sum": 220.0, "end_food_sum": 30.0, "end_drink_sum": 24.0, "end_energy_sum": 42.0,
         "end_health_sum": 12.0, "end_empty_bar_sum": 3.0,
         "age_steps": [50, 20, 15, 5, 10, 0, 0], "age_drive_sum": [5.0, 6.0, 3.0, 10.0, 6.0, 0.0, 0.0],
         "age_empty_bar_sum": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    ]


def write_seed(root, arm, k, metrics, body, mode, weight, env_steps=200, n_devices=1):
    """Writes the two files of one seed. Returns (metrics path, body path)."""
    paths = []
    for kind, lines in (("metrics", metrics), ("body", body)):
        path = os.path.join(root, kind, arm, f"seed{k}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for row in lines:
                f.write(json.dumps(row) + "\n")
            if kind == "metrics":
                f.write(json.dumps({"event": "finished", "drive_mode": mode, "drive_weight": weight,
                                    "n_devices": n_devices, "env_steps": env_steps}) + "\n")
        paths.append(path)
    return tuple(paths)


def test_1_geo_score():
    # 18 achievements at 30%: the geometric mean is 30.
    # 9 at 0% and 9 at 99%: mean ln(1 + s) = ln(100) / 2 = ln(10). Score = 10 - 1 = 9.
    assert close(sa.geo_score([30.0] * 18), 30.0)
    assert close(sa.geo_score([0.0] * 9 + [99.0] * 9), 9.0)


def test_2_welch():
    # a = 1, 2, 3 and b = 2, 4, 6. Means 2 and 4. Variances 1 and 4 (ddof 1). se^2 = 1/3 + 4/3 = 5/3.
    # t = -2 / sqrt(5/3) = -1.5491933. df = (5/3)^2 / ((1/3)^2 / 2 + (4/3)^2 / 2) = (25/9) / (17/18) = 50/17.
    w = sa.welch([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    assert close(w["diff"], -2.0) and close(w["t"], -2.0 / math.sqrt(5.0 / 3.0)) and close(w["df"], 50.0 / 17.0)
    assert close(w["t"], -1.5491933, 1e-7)
    # p and the interval, from scipy functions that welch() does not call.
    ref = stats.ttest_ind([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], equal_var=False)
    assert close(w["p"], float(ref.pvalue), 1e-12)
    lo, hi = ref.confidence_interval(0.95)
    assert close(w["ci95"][0], float(lo), 1e-9) and close(w["ci95"][1], float(hi), 1e-9)
    rng = random.Random(7)
    for _ in range(20):
        a = [rng.gauss(16.0, 2.0) for _ in range(10)]
        b = [rng.gauss(15.0, 3.0) for _ in range(rng.choice([3, 10]))]
        ref = stats.ttest_ind(a, b, equal_var=False)
        w = sa.welch(a, b)
        assert close(w["p"], float(ref.pvalue), 1e-12) and close(w["t"], float(ref.statistic), 1e-9)
    # No spread in both arms: the test is undefined and returns no p-value.
    assert math.isnan(sa.welch([1.0, 1.0], [2.0, 2.0])["p"]) and math.isnan(sa.welch([1.0], [2.0, 3.0])["p"])


def test_3_labels():
    c = lambda diff, p: {"diff": diff, "p": p}

    def con(dp, dy=c(0.0, 1.0), d18=c(0.0, 1.0), mc=c(0.0, 1.0)):
        return {"score": {"drive-plain": dp, "drive-yoked": dy}, "score18": {"drive-plain": d18},
                "drive_age_100_199": {"drive-plain": mc}}

    fell, not_fell, rose = c(-0.2, 0.001), c(-0.01, 0.7), c(0.2, 0.001)
    cases = [
        (con(c(-3.0, 0.01), mc=fell), "HARM"),
        (con(c(3.0, 0.01), c(2.5, 0.02), c(1.0, 0.3), fell), "GAIN_SUPPORTED"),
        (con(c(3.0, 0.01), c(2.5, 0.02), c(1.0, 0.3), not_fell), "GAIN_SUPPORTED"),
        (con(c(3.0, 0.01), c(0.5, 0.6), c(1.0, 0.3), fell), "GAIN_NOT_SEPARATED"),     # yoked gains as much
        (con(c(3.0, 0.01), c(2.5, 0.02), c(-0.1, 0.9), fell), "GAIN_NOT_SEPARATED"),   # the gain is in the 4 need achievements
        (con(c(0.5, 0.6), mc=fell), "NULL_DRIVE_FELL"),
        (con(c(-0.5, 0.6), mc=fell), "NULL_DRIVE_FELL"),
        (con(c(0.5, 0.6), mc=not_fell), "NO_CONCLUSION"),
        (con(c(0.5, 0.6), mc=rose), "NO_CONCLUSION"),                                  # the drive rose: the check fails
        (con(c(3.0, 0.05), c(2.5, 0.02), c(1.0, 0.3), fell), "NULL_DRIVE_FELL"),       # p = alpha is not below alpha
        (con(c(3.0, float("nan"))), "INVALID"),
    ]
    for contrasts, expected in cases:
        got, detail = sa.label(contrasts, 0.05)
        assert got == expected, (got, expected, detail)
    got, detail = sa.label(cases[3][0], 0.05)
    assert len(detail["failed_conditions"]) == 1 and "yoked" in detail["failed_conditions"][0]
    got, detail = sa.label(cases[4][0], 0.05)
    assert len(detail["failed_conditions"]) == 1 and "score18" in detail["failed_conditions"][0]


def test_4_seed_values():
    """Hand calculation for metric_lines() and body_lines(): 10 episodes and 200 steps in total.

    success rates   achievement 0: 100 * 10/10 = 100. Achievement 2 (EAT_COW): 100 * 6/10 = 60.
                    Achievement 5: 100 * 3/10 = 30. All others 0.
    score           exp((ln 101 + ln 61 + ln 31) / 22) - 1
    score18         without achievements 2, 4, 11, 15: exp((ln 101 + ln 31) / 18) - 1
    final window    steps above 200 - 100: the second line only. 6 episodes, return 22.
    reward_pct      100 * (22 / 6) / 22 = 100 / 6
    final_score     rates 100, 100 * 4/6, 100 * 3/6: exp((ln 101 + ln(1 + 200/3) + ln 51) / 22) - 1
    life_length     (80 + 220) / 10 = 30. final_life_length = 220 / 6.
    drive_all_steps (50 + 30) / 200 = 0.4
    drive_age_100_199   bins 2 and 3: (12 + 25 + 3 + 10) / (20 + 10 + 15 + 5) = 50 / 50 = 1
    empty_bar_share 10 / 200 = 0.05. sleeping_share = 20 / 200 = 0.1.
    end_*           empty bar 4/10; food 42/10; drink 32/10; energy 62/10; health 16/10
    added           mean 2/200 = 0.01; SD sqrt(4/200 - 0.01^2) = sqrt(0.0199)
    own term        mean -4/200 = -0.02; SD sqrt(8/200 - 0.02^2) = sqrt(0.0396)
    """
    d = tempfile.mkdtemp()
    try:
        path, body_path = write_seed(d, "drive", 10, metric_lines(), body_lines(), "own", 1.0)
        v = sa.seed_values(path, body_path, "drive", small_protocol())
        expected = {
            "score": math.exp((math.log(101) + math.log(61) + math.log(31)) / 22) - 1,
            "score18": math.exp((math.log(101) + math.log(31)) / 18) - 1,
            "score_native": math.exp((math.log(101) + math.log(61) + math.log(31)) / 22) - 1,
            "reward_pct": 100.0 / 6.0,
            "final_score": math.exp((math.log(101) + math.log(1 + 200.0 / 3.0) + math.log(51)) / 22) - 1,
            "n_episodes": 10, "life_length": 30.0, "final_life_length": 220.0 / 6.0,
            "drive_all_steps": 0.4, "drive_age_100_199": 1.0, "empty_bar_share": 0.05, "sleeping_share": 0.1,
            "end_empty_bar_share": 0.4, "end_food": 4.2, "end_drink": 3.2, "end_energy": 6.2, "end_health": 1.6,
            "added_mean": 0.01, "added_sd": math.sqrt(0.0199), "own_term_mean": -0.02, "own_term_sd": math.sqrt(0.0396),
            "rate_EAT_COW": 60.0, "rate_COLLECT_DRINK": 0.0, "rate_EAT_PLANT": 0.0, "rate_WAKE_UP": 0.0,
        }
        assert set(v) == set(expected), sorted(set(v) ^ set(expected))
        for k, e in expected.items():
            assert close(v[k], e, 1e-9), (k, v[k], e)
    finally:
        shutil.rmtree(d)


def test_5_validation():
    d = tempfile.mkdtemp()
    try:
        proto = small_protocol()

        def fails(metrics, body, mode, weight, **kw):
            path, body_path = write_seed(d, "drive", 10, metrics, body, mode, weight, **kw)
            try:
                sa.seed_values(path, body_path, "drive", proto)
            except ValueError:
                return True
            return False

        m, b = metric_lines, body_lines
        assert not fails(m(), b(), "own", 1.0)
        assert fails(m(), b(), "plain", 0.0)                            # a Plain file in the Drive folder
        assert fails(m(), b(), "own", 0.5)                            # another weight
        assert fails(m(), b(), "yoked", 1.0)
        assert fails(m(), b(), "own", 1.0, n_devices=2)               # the run saw two GPUs
        assert fails(m(), b(), "own", 1.0, env_steps=199)             # fewer steps than the protocol asks for
        assert fails(m(), b()[:1], "own", 1.0)                        # the body line of one rollout is missing
        assert fails(m()[:1], b(), "own", 1.0)                        # 6 ended lives in the body file, 0 in the metrics
        lines = b(); lines[0]["episode_ends"] = 5
        assert fails(m(), lines, "own", 1.0)                          # the two files disagree on one rollout
        lines = b(); lines[1]["step"] = 300
        assert fails(m(), lines, "own", 1.0)                          # a body line with a wrong step
        lines = b(); del lines[1]["body_drive_sum"]
        assert fails(m(), lines, "own", 1.0)                          # a body line without one sum
        lines = b(); lines[0]["age_steps"][0] += 1
        assert fails(m(), lines, "own", 1.0)                          # the age bins do not add up to the steps
        # A rollout with no ended life has a body line and no metrics line. That is a valid seed.
        lines = b(); lines[0].update(episode_ends=0, life_length_sum=0.0)
        only_second = [dict(m()[1], n_episodes=6)]
        assert not fails(only_second, lines, "own", 1.0)
    finally:
        shutil.rmtree(d)


def arm_lines(arm, k):
    """Synthetic seed k of an arm. All arms: a spread over seeds. Drive: one more achievement and a lower drive."""
    metrics, body = metric_lines(), body_lines()
    metrics[0]["ach_counts"][9] = metrics[0]["ach_counts_native"][9] = float(k % 3)
    body[0]["age_drive_sum"][2] += 0.1 * (k % 4)
    if arm == "drive":
        metrics[1]["ach_counts"][13] = metrics[1]["ach_counts_native"][13] = 4.0
        body[1]["age_drive_sum"][3] -= 8.0
    return metrics, body


def test_6_end_to_end():
    d = tempfile.mkdtemp()
    try:
        proto = small_protocol()
        proto_path = os.path.join(d, "protocol.json")
        json.dump(proto, open(proto_path, "w"))
        runs = os.path.join(d, "runs")
        for arm, cfg in proto["arms"].items():
            for k in proto["seeds"]:
                write_seed(runs, arm, k, *arm_lines(arm, k), cfg["drive_mode"], cfg["drive_weight"])
        args = ["--runs", runs, "--protocol", proto_path, "--out", os.path.join(d, "result.json")]
        r = sa.main(args)
        # Drive has one more achievement (number 13, not a need achievement) in every seed, and a lower drive at
        # life ages 100 to 199. Plain and Yoked are equal. The label must be GAIN_SUPPORTED.
        assert r["label"] == "GAIN_SUPPORTED", (r["label"], r["detail"])
        assert r["n_seeds"] == {"plain": 10, "drive": 10, "yoked": 10}
        assert r["primary"]["diff"] > 0 and r["manipulation_check"]["diff"] < 0
        assert close(r["contrasts"]["score"]["yoked-plain"]["diff"], 0.0)
        assert json.load(open(os.path.join(d, "result.json")))["label"] == "GAIN_SUPPORTED"
        # One metrics file removed: 9 seeds in an arm give INVALID, with the missing file named.
        os.remove(os.path.join(runs, "metrics", "yoked", "seed19.jsonl"))
        r = sa.main(args)
        assert r["label"] == "INVALID" and "metrics/yoked/seed19.jsonl: missing" in r["problems"], r["problems"]
        # A file of another arm in the folder: INVALID.
        cfg = proto["arms"]["plain"]
        write_seed(runs, "yoked", 19, *arm_lines("plain", 19), cfg["drive_mode"], cfg["drive_weight"])
        r = sa.main(args)
        assert r["label"] == "INVALID" and any("do not fit the arm" in p for p in r["problems"])
        # The right files again, then one body file removed: INVALID.
        cfg = proto["arms"]["yoked"]
        write_seed(runs, "yoked", 19, *arm_lines("yoked", 19), cfg["drive_mode"], cfg["drive_weight"])
        assert sa.main(args)["label"] == "GAIN_SUPPORTED"
        os.remove(os.path.join(runs, "body", "drive", "seed12.jsonl"))
        r = sa.main(args)
        assert r["label"] == "INVALID" and "body/drive/seed12.jsonl: missing" in r["problems"], r["problems"]
    finally:
        shutil.rmtree(d)


def test_7_protocol_matches_code():
    import yaml
    import drive_reward as dr
    from craftax.craftax_classic.constants import Achievement
    assert list(dr.AGE_EDGES) == PROTO["age_edges"]
    lo, hi = PROTO["manipulation_age_bins"][0], PROTO["manipulation_age_bins"][-1]
    assert PROTO["age_edges"][lo] == 100 and PROTO["age_edges"][hi + 1] == 200       # the bins hold ages 100 to 199
    assert PROTO["need_achievements"] == {a.name: a.value for a in Achievement if a.name in PROTO["need_achievements"]}
    assert len(PROTO["need_achievements"]) == 4 and len(Achievement) == 22
    for cfg in PROTO["arms"].values():
        dr.check_arm(cfg["drive_mode"], cfg["drive_weight"])
    assert len(PROTO["seeds"]) == PROTO["n_seeds_required"] == 10
    assert set(sa.PAIRS) == {("drive", "plain"), ("drive", "yoked"), ("yoked", "plain")}
    # The run configuration: 48 environments x 96 steps for each rollout, 217 rollouts below 1,000,000 steps.
    run = yaml.safe_load(open(os.path.join(HERE, "..", "baseline_repro", "mfrl_dedieu.yaml")))
    per = run["batch_size"] * run["rollout_horizon"]
    assert per == PROTO["steps_per_rollout"] == 4608
    assert len(range(per, run["total_env_interactions"], per)) == PROTO["body_lines_required"] == 217
    assert PROTO["body_lines_required"] * per == PROTO["min_env_steps_per_seed"] == 999936


if __name__ == "__main__":
    import contextlib
    import io
    test_1_geo_score(); test_2_welch(); test_3_labels(); test_4_seed_values(); test_5_validation()
    with contextlib.redirect_stdout(io.StringIO()):
        test_6_end_to_end()
    test_7_protocol_matches_code()
    print("7 of 7 score_arms tests passed")

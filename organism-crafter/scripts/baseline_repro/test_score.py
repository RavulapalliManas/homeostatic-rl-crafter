"""Known-answer tests for score.py. Pure Python, runs in under one second. No JAX.

Every expected value below was computed by hand from the formula, not by score.py.

Usage: python test_score.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import score as sc

HERE = os.path.dirname(os.path.abspath(__file__))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_formula_known_answers():
    # 1. 11 achievements at 0%, 11 at 99%.
    #    mean ln(1+s) = (11*ln(1) + 11*ln(100)) / 22 = ln(100)/2 = ln(10). Score = 10 - 1 = 9 exactly.
    #    Arithmetic mean = (11*0 + 11*99)/22 = 49.5.
    rates = [0.0] * 11 + [99.0] * 11
    assert close(sc.crafter_score(rates), 9.0), sc.crafter_score(rates)
    assert close(sc.reward_pct_from_rates(rates), 49.5)

    # 2. One achievement at 100%, 21 at 0%. Score = 101^(1/22) - 1.
    #    ln(101) = 4.615121; / 22 = 0.209778; exp = 1.233404. Score = 0.233404.
    #    Arithmetic mean = 100/22 = 4.545455. The score is far below the mean: the two metrics differ.
    rates = [100.0] + [0.0] * 21
    assert close(sc.crafter_score(rates), 0.233404, 1e-5), sc.crafter_score(rates)
    assert close(sc.reward_pct_from_rates(rates), 4.545455, 1e-6)

    # 3. Equal rates: the geometric and arithmetic means agree. All at 30% -> score 30, reward 30.
    rates = [30.0] * 22
    assert close(sc.crafter_score(rates), 30.0), sc.crafter_score(rates)
    assert close(sc.reward_pct_from_rates(rates), 30.0)

    # 4. Negative case: nothing unlocked -> 0. Upper bound: everything unlocked -> 100.
    assert close(sc.crafter_score([0.0] * 22), 0.0)
    assert close(sc.crafter_score([100.0] * 22), 100.0)

    # 5. The metric must separate two agents with the same reward %.
    #    A: 2 achievements at 50%, 20 at 0%. mean ln = 2*ln(51)/22 = 2*3.931826/22 = 0.357439; score 0.429663.
    #    B: 22 achievements at 100/22 = 4.545455%. score = 4.545455.
    a = sc.crafter_score([50.0] * 2 + [0.0] * 20)
    b = sc.crafter_score([100.0 / 22] * 22)
    assert close(a, 0.429663, 1e-5), a
    assert close(b, 4.545455, 1e-6), b
    assert b > a


def test_reward_from_return():
    # 10 episodes, summed return 55. Mean return 5.5. 100 * 5.5 / 22 = 25%.
    assert close(sc.reward_pct_from_return(55.0, 10), 25.0)


def test_bad_inputs_fail():
    for bad in (lambda: sc.success_rates([1.0] * 22, 0),            # no episodes
                lambda: sc.success_rates([3.0] + [0.0] * 21, 2),    # 150% success
                lambda: sc.crafter_score([10.0] * 21)):             # wrong achievement count
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("bad input was accepted")


def write_seed(path, rows, env_steps=999936, finished=True):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        if finished:
            f.write(json.dumps({"event": "finished", "env_steps": env_steps}) + "\n")


def test_end_to_end_windows():
    # Early rollout (step 4,608): 10 episodes, none unlock anything, summed return 0.
    # Late rollout (step 999,936, inside the final 50,000 steps): 10 episodes, summed return 110;
    #   achievements 0..10 unlocked in all 10 episodes, achievements 11..21 in none.
    # Cumulative: 20 episodes; 11 achievements at 50%, 11 at 0%.
    #   score = exp(11*ln(51)/22) - 1 = sqrt(51) - 1 = 6.141428.  reward (rates) = 25.  reward (return) = 100*5.5/22 = 25.
    # Final window: 10 episodes; 11 achievements at 100%, 11 at 0%.
    #   score = sqrt(101) - 1 = 9.049876.  reward (rates) = 50.  reward (return) = 100*11/22 = 50.
    rows = [dict(step=4608, n_episodes=10, return_sum=0.0, ach_counts=[0.0] * 22),
            dict(step=999936, n_episodes=10, return_sum=110.0, ach_counts=[10.0] * 11 + [0.0] * 11)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "seed0.jsonl")
        write_seed(p, rows)
        m = sc.seed_metrics(*sc.load_seed(p), 50000)
        assert m["cumulative"]["n_episodes"] == 20 and m["final"]["n_episodes"] == 10
        assert close(m["cumulative"]["score"], 6.141428, 1e-5), m["cumulative"]["score"]
        assert close(m["cumulative"]["reward_pct_rates"], 25.0)
        assert close(m["cumulative"]["reward_pct_return"], 25.0)
        assert close(m["final"]["score"], 9.049876, 1e-5), m["final"]["score"]
        assert close(m["final"]["reward_pct_rates"], 50.0)
        assert close(m["final"]["reward_pct_return"], 50.0)

        # An unfinished run must fail, not score.
        q = os.path.join(d, "seed1.jsonl")
        write_seed(q, rows, finished=False)
        try:
            sc.load_seed(q)
        except ValueError:
            pass
        else:
            raise AssertionError("an unfinished run was scored")


def test_native_counts():
    # One rollout, 10 episodes. Upstream logger: achievements 0..10 in all 10 episodes, 11..21 in none.
    #   score = sqrt(101) - 1 = 9.049876.
    # Native counts: the same, plus achievement 11 in 1 episode (10%). That is one unlock on a terminal transition.
    #   score = sqrt(101) * 11^(1/22) - 1.  11^(1/22) = exp(2.397895 / 22) = exp(0.108995) = 1.115157.
    #   10.049876 * 1.115157 = 11.207190. Score = 10.207190.
    logger = [10.0] * 11 + [0.0] * 11
    native = [10.0] * 11 + [1.0] + [0.0] * 10
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "seed0.jsonl")
        write_seed(p, [dict(step=999936, n_episodes=10, return_sum=110.0, ach_counts=logger, ach_counts_native=native)])
        m = sc.seed_metrics(*sc.load_seed(p), 50000)
        assert close(m["cumulative"]["score"], 9.049876, 1e-5), m["cumulative"]["score"]
        assert close(m["cumulative"]["score_native"], 10.207190, 1e-5), m["cumulative"]["score_native"]
        assert close(m["cumulative"]["native_minus_logger_unlocks"], 1.0)
        # A file without the native counts must not report a native score.
        q = os.path.join(d, "seed1.jsonl")
        write_seed(q, [dict(step=999936, n_episodes=10, return_sum=110.0, ach_counts=logger)])
        assert "score_native" not in sc.seed_metrics(*sc.load_seed(q), 50000)["cumulative"]


def test_native_verdict_beside_primary():
    # 10 seeds, each with one rollout of 10 episodes and return sum 122: reward = 100 * 12.2 / 22 = 55.454545.
    # Upstream logger: achievements 0..12 in all 10 episodes, 13..21 in none.
    #   score = 101^(13/22) - 1 = exp(13/22 * 4.615121) - 1 = exp(2.727117) - 1 = 14.288741. Inside [13.63, 19.91].
    # Native counts: the same, plus achievements 13..21 in 1 episode each (10%).
    #   score = 101^(13/22) * 11^(9/22) - 1 = 15.288741 * 2.667008 - 1 = 39.775191. Outside the interval.
    # The primary verdict is REPRODUCED. The verdict with the native counts is PARTIAL.
    logger = [10.0] * 13 + [0.0] * 9
    native = [10.0] * 13 + [1.0] * 9
    with tempfile.TemporaryDirectory() as d:
        for k in range(10):
            write_seed(os.path.join(d, f"seed{k}.jsonl"), [dict(
                step=999936, n_episodes=10, return_sum=122.0, ach_counts=logger, ach_counts_native=native)])
        out = os.path.join(d, "result.json")
        subprocess.run([sys.executable, os.path.join(HERE, "score.py"), "--runs", d,
                        "--pass-rule", os.path.join(HERE, "pass_rule.json"), "--out", out],
                       check=True, capture_output=True)
        primary = json.load(open(out))["primary"]
        assert close(primary["reward_pct"], 55.454545, 1e-5), primary["reward_pct"]
        assert close(primary["score"], 14.288741, 1e-5), primary["score"]
        assert close(primary["score_native"], 39.775191, 1e-5), primary["score_native"]
        assert primary["verdict"] == "REPRODUCED", primary["verdict"]
        assert primary["verdict_native_counts"] == "PARTIAL", primary["verdict_native_counts"]


def test_mean_se():
    # Values 1, 2, 3: mean 2, sample variance 1, standard error sqrt(1/3) = 0.577350.
    m, se = sc.mean_se([1.0, 2.0, 3.0])
    assert close(m, 2.0) and close(se, 0.577350, 1e-6), (m, se)


def test_pass_rule():
    rule = json.load(open(os.path.join(HERE, "pass_rule.json")))
    # The stored intervals must equal published mean +/- 2*sqrt(2)*SE, rounded to 2 decimals.
    #   reward: 2*1.414214*1.33 = 3.761808 -> [51.73, 59.25].  score: 2*1.414214*1.11 = 3.139554 -> [13.63, 19.91].
    for key, lo, hi in (("reward_pct", 51.73, 59.25), ("score", 13.63, 19.91)):
        pub = rule["published"][key]
        tol = 2.0 * math.sqrt(2.0) * pub["standard_error"]
        got = rule["primary_metrics"][key]["interval"]
        assert got == [lo, hi], got
        assert close(round(pub["mean"] - tol, 2), lo) and close(round(pub["mean"] + tol, 2), hi)
    steps = rule["min_env_steps_per_seed"]
    assert steps == 4608 * 217 == 999936
    assert sc.verdict(55.49, 16.77, 10, steps, rule)[0] == "REPRODUCED"
    assert sc.verdict(51.73, 19.91, 10, steps, rule)[0] == "REPRODUCED"      # interval ends are inside
    assert sc.verdict(55.49, 5.89, 10, steps, rule)[0] == "PARTIAL"          # score of our own symbolic agent
    assert sc.verdict(25.2, 5.89, 10, steps, rule)[0] == "NOT_REPRODUCED"
    assert sc.verdict(55.49, 16.77, 9, steps, rule)[0] == "INVALID"          # a missing seed
    assert sc.verdict(55.49, 16.77, 10, steps - 4608, rule)[0] == "INVALID"  # a short run
    assert sc.verdict(float("nan"), 16.77, 10, steps, rule)[0] == "INVALID"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} of {len(tests)} tests passed")

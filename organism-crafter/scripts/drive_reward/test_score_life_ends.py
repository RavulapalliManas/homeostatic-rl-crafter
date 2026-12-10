"""Known-answer tests for score_life_ends.py. Every expected value was computed by hand from the planted lines.

Test 1  the values of one seed, from two planted body lines.
Test 2  each validation rule rejects its planted fault, and the unchanged seed passes.
Test 3  the three labels from planted intervals, and INVALID with a missing seed.
Test 4  end to end: 5 seeds for each arm with a planted needs share and a planted asleep share.
Test 5  protocol_life_ends.json matches drive_reward.py and run_arms.sh.
Memory: a few kB of JSON in a temporary folder. No JAX computation.
"""
import copy
import json
import math
import os
import re
import shutil
import tempfile

import score_life_ends as sl
import test_score_arms as tsa

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "protocol_life_ends.json")) as f:
    PROTO = json.load(f)
close = lambda a, b, tol=1e-12: abs(a - b) <= tol


def small_protocol():
    p = copy.deepcopy(PROTO)
    p.update(min_env_steps_per_seed=200, body_lines_required=2, steps_per_rollout=100, final_window_steps=100,
             late_window_steps=100)
    return p


def life_lines():
    """The two body lines of test_score_arms.py with planted life-log sums. Line 1 has 4 life ends, line 2 has 6."""
    a, b = tsa.body_lines()
    z = [0, 0, 0, 0, 0, 0]
    a.update(life_creature_loss_sum=30.0, life_needs_loss_sum=10.0, life_recover_gain_sum=5.0, life_early_loss_sum=0.0,
             age_creature_loss_sum=[0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0],
             age_needs_loss_sum=[0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 0.0], dark_steps=20, dark_asleep_steps=5,
             end_cause=[0, 3, 1, 0, 0, 0], end_cause_asleep=[0, 1, 0, 0, 0, 0], end_cause_dark=[0, 2, 0, 0, 0, 0],
             end_cause_empty_bar=[0, 0, 1, 0, 0, 0],            # end_empty_bar_sum of this line is 1
             end_age_cause=[z, [0, 1, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], z, z, z],
             end_hit_7_or_more=1, end_needs_loss=1)
    b.update(life_creature_loss_sum=50.0, life_needs_loss_sum=10.0, life_recover_gain_sum=2.0, life_early_loss_sum=0.0,
             age_creature_loss_sum=[10.0, 20.0, 0.0, 10.0, 10.0, 0.0, 0.0],
             age_needs_loss_sum=[0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0], dark_steps=30, dark_asleep_steps=15,
             end_cause=[0, 4, 1, 1, 0, 0], end_cause_asleep=[0, 2, 0, 0, 0, 0], end_cause_dark=[0, 3, 1, 0, 0, 0],
             end_cause_empty_bar=[0, 2, 1, 0, 0, 0],            # end_empty_bar_sum of this line is 3
             end_age_cause=[[0, 0, 0, 1, 0, 0], [0, 2, 0, 0, 0, 0], z, [0, 1, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0], z, z],
             end_hit_7_or_more=2, end_needs_loss=2)
    return [a, b]


def write_seed(root, arm, k, body, mode, weight, life_log=True, n_devices=1, env_steps=200):
    paths = []
    for kind, lines in (("metrics", tsa.metric_lines()), ("body", body)):
        path = os.path.join(root, kind, arm, f"seed{k}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for row in lines:
                f.write(json.dumps(row) + "\n")
            if kind == "metrics":
                f.write(json.dumps({"event": "finished", "drive_mode": mode, "drive_weight": weight,
                                    "life_log": life_log, "n_devices": n_devices, "env_steps": env_steps}) + "\n")
        paths.append(path)
    return tuple(paths)


def test_1_seed_values():
    # 10 life ends in 200 steps. Health loss: creatures 30 + 50 = 80, needs rule 10 + 10 = 20.
    #   needs_loss_share = 20 / 100 = 0.2; for each 1,000 steps: creatures 400, needs rule 100.
    #   causes: creature 3 + 4 = 7, needs 1 + 1 = 2, lava 1.  asleep 1 + 2 = 3.  dark 2 + 4 = 6.  empty bar 1 + 3 = 4.
    #   creature with an empty bar 0 + 2 = 2.  hit of 7 or more 1 + 2 = 3.  ends on a needs-loss step 1 + 2 = 3.
    #   dark and asleep 20 of 50 dark steps = 0.4.  sleeping 20 of 200 steps = 0.1.  life length 300 / 10 = 30.
    #   age bin 0: 1 end in 40 + 50 = 90 steps.  bin 1: 3 ends in 50 steps.  bin 3: 3 ends in 15 steps (line 1: 1 needs;
    #   line 2: 1 creature and 1 needs; so creature 1, needs 2).  bin 4: 1 end in 10 steps.  bins 5 and 6: no step.
    #   late window = line 2: needs share 10 / 60; creature 4 / 6; asleep 2 / 6; empty bar 3 / 6; life length 220 / 6.
    root = tempfile.mkdtemp()
    try:
        m, b = write_seed(root, "plain", 20, life_lines(), "plain", 0.0)
        v = sl.seed_values(m, b, "plain", small_protocol())
    finally:
        shutil.rmtree(root)
    want = {"n_ends": 10, "needs_loss_share": 0.2, "creature_loss_per_1000_steps": 400.0,
            "needs_loss_per_1000_steps": 100.0, "end_share_creature": 0.7, "end_share_needs": 0.2,
            "end_share_lava": 0.1, "end_share_time": 0.0, "end_share_other": 0.0, "end_asleep_share": 0.3,
            "end_dark_share": 0.6, "end_empty_bar_share": 0.4, "end_creature_empty_bar_share": 0.2,
            "end_hit_7_share": 0.3, "end_needs_loss_share": 0.3, "dark_asleep_share": 0.4, "sleeping_share": 0.1,
            "life_length": 30.0, "end_rate_age_0": 1 / 90, "end_rate_age_1": 3 / 50, "end_rate_age_3": 3 / 15,
            "end_rate_creature_age_3": 1 / 15, "end_rate_needs_age_3": 2 / 15, "end_rate_age_4": 1 / 10,
            "late_needs_loss_share": 10 / 60, "late_end_share_creature": 4 / 6, "late_end_asleep_share": 2 / 6,
            "late_end_empty_bar_share": 3 / 6, "late_life_length": 220 / 6}
    for k, x in want.items():
        assert close(v[k], x), (k, v[k], x)
    assert v["end_rate_age_5"] is None and v["end_rate_age_6"] is None
    assert v["score"] > 0


def test_2_validation():
    proto = small_protocol()

    def fails(change=None, **kw):
        body = life_lines()
        if change:
            change(body)
        root = tempfile.mkdtemp()
        try:
            m, b = write_seed(root, "plain", 20, body, kw.pop("mode", "plain"), kw.pop("weight", 0.0), **kw)
            try:
                sl.seed_values(m, b, "plain", proto)
            except ValueError:
                return True
            return False
        finally:
            shutil.rmtree(root)

    assert not fails()                                                      # negative control: the planted seed passes
    assert fails(lambda b: b[0].pop("end_cause"))                           # a life-log sum is missing
    assert fails(lambda b: b[0].update(end_cause=[0, 2, 1, 0, 0, 0]))       # 3 causes for 4 life ends
    assert fails(lambda b: b[0].update(end_cause=[1, 2, 1, 0, 0, 0]))       # a life end with the cause none
    assert fails(lambda b: b[1].update(life_early_loss_sum=1.0))            # health changed before the mob update
    assert fails(lambda b: b[1].update(end_cause_dark=[0, 3, 1, 0, 0]))     # a list of the wrong length
    assert fails(life_log=False)
    assert fails(n_devices=2)
    assert fails(mode="own", weight=1.0)
    assert fails(env_steps=100)


def test_3_labels():
    th = PROTO["thresholds"]
    assert (th["minor_below"], th["major_above"]) == (0.25, 0.5)
    assert sl.label([0.10, 0.24], th) == "NEEDS_MINOR"
    assert sl.label([0.10, 0.25], th) == "NEEDS_MIXED"                      # the upper end is not below 0.25
    assert sl.label([0.30, 0.60], th) == "NEEDS_MIXED"
    assert sl.label([0.50, 0.80], th) == "NEEDS_MIXED"                      # the lower end is not above 0.50
    assert sl.label([0.51, 0.80], th) == "NEEDS_MAJOR"
    assert sl.label([float("nan"), float("nan")], th) == "INVALID"
    # interval(): values 1, 2, 3, 4, 5 -> mean 3, SD sqrt(2.5), SE sqrt(0.5), t(0.975, 4) = 2.7764451
    iv = sl.interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert close(iv["mean"], 3.0) and close(iv["se"], math.sqrt(0.5))
    assert close(iv["ci95"][0], 3.0 - 2.7764451 * math.sqrt(0.5), 1e-6)


def planted(arm, k):
    """Seed k = 20 to 24. Needs loss of line 1: 10 + (k - 20), so the share is (20 + k - 20) / (100 + k - 20).
    Drive: one more life end with a sleeping agent in line 1 (asleep 4 of 10 against 3 of 10 in plain)."""
    body = life_lines()
    body[0]["life_needs_loss_sum"] += k - 20
    if arm == "drive":
        body[0]["end_cause_asleep"] = [0, 2, 0, 0, 0, 0]
    return body


def test_4_end_to_end():
    proto = small_protocol()
    root = tempfile.mkdtemp()
    try:
        for arm, want in proto["arms"].items():
            for k in proto["seeds"]:
                write_seed(root, arm, k, planted(arm, k), want["drive_mode"], want["drive_weight"])
        out = sl.score_runs(root, proto)
        shares = [(20 + i) / (100 + i) for i in range(5)]
        mean = math.fsum(shares) / 5
        assert out["problems"] == [] and out["n_seeds"] == {"plain": 5, "drive": 5}
        assert close(out["primary"]["mean"], mean) and out["primary"]["n"] == 5
        assert out["label"] == "NEEDS_MINOR", out["label"]                 # mean 0.2153, interval far below 0.25
        assert out["primary"]["ci95"][1] < 0.25
        assert close(out["summary"]["plain"]["end_asleep_share"]["mean"], 0.3)
        assert close(out["summary"]["drive"]["end_asleep_share"]["mean"], 0.4)
        assert close(out["registered_contrast"]["diff"], 0.1)
        assert "end_rate_age_5" not in out["contrasts"]                    # no step at that life age: no test
        os.remove(os.path.join(root, "body", "drive", "seed22.jsonl"))
        bad = sl.score_runs(root, proto)
        assert bad["label"] == "INVALID" and len(bad["problems"]) == 1 and bad["primary"] is None
    finally:
        shutil.rmtree(root)


def test_5_protocol_matches_code():
    with open(os.path.join(HERE, "drive_reward.py")) as f:
        src = f.read()
    causes = re.search(r"^CAUSES = \((.*?)\)", src, re.M).group(1)
    assert tuple(x.strip().strip('"') for x in causes.split(",")) == sl.CAUSES
    edges = re.search(r"^AGE_EDGES = \((.*?)\)", src, re.M).group(1)
    assert [int(x) for x in edges.split(",")] == PROTO["age_edges"]
    with open(os.path.join(HERE, "run_arms.sh")) as f:
        sh = f.read()
    block = sh[sh.index("  life_ends)"):sh.index("  *) echo \"unknown PLAN")]
    jobs = re.findall(r"(plain|drive):(\d+)", block)
    want = sorted((a, str(k)) for a in PROTO["arms"] for k in PROTO["seeds"])
    assert sorted(jobs) == want, jobs
    assert "--life_log=True" in block
    assert PROTO["steps_per_rollout"] * PROTO["body_lines_required"] == PROTO["min_env_steps_per_seed"]
    assert PROTO["primary"]["metric"] == "needs_loss_share" and PROTO["registered_contrast"]["metric"] == "end_asleep_share"


if __name__ == "__main__":
    test_1_seed_values(); test_2_validation(); test_3_labels(); test_4_end_to_end(); test_5_protocol_matches_code()
    print("5 of 5 score_life_ends tests passed")

"""Life-end summary of the drive-reward screen, from the stored body logs. Exploratory; no arm label depends on it.

Usage   python life_end_summary.py <runs> <result.json> <out.json>
Input   <runs>/body/<arm>/seed<k>.jsonl for the arms plain, drive, yoked and the seeds 10 to 19 (read only), and the
        result.json of score_arms.py (read only, for two equality checks).
Output  <out.json>. For each arm and seed, and as mean and standard error over the 10 seeds:
  end_*            the state before the last step of a life: mean health, food, drink, energy, and the share of
                   lives with an empty bar in that state.
  age_step_share   share of all steps at each life-age bin (edges 0, 50, 100, 150, 200, 300, 500; last bin open).
  age_empty_bar    share of the steps of a life-age bin with an empty bar.
  end_prob         per-step probability that a life ends, for each life-age bin (model below).
  reach            share of lives that reach the lower edge of each life-age bin (same model).
  reach_low, reach_high   bounds of that share with no model. A life adds at most w steps to a bin of w steps, so
                   lives at the lower edge of bin j >= S_j / w_j. A life that reaches that edge adds all w steps to
                   bin j - 1, so lives at that edge <= S_{j-1} / w_{j-1}. The open last bin has no lower bound.
Welch tests (two-sided) compare Drive and Yoked with Plain. The script applies no multiplicity correction.

Model for end_prob. The log holds the number of steps at each life-age bin, not the life lengths. The script assumes
one end probability p_j for each step of bin j. With N_j lives at the lower edge and a bin of w steps, the expected
step count is S_j = N_j (1 - (1 - p_j)^w) / p_j, and N_{j+1} = N_j (1 - p_j)^w. The script solves p_j from S_j bin
by bin, with N_0 = ended lives + environments (each environment holds one life that has not ended at the last step).
For the open last bin, p = N / S. A bin that fewer than 20 lives reach gets no value. self_test() checks the solver
on simulated lives with a known p_j, and on lives with one constant p, before the script reads a file.

Memory: 30 files of 217 JSON lines, below 10 MB in total.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

ARMS = ("plain", "drive", "yoked")
SEEDS = tuple(range(10, 20))
EDGES = (0, 50, 100, 150, 200, 300, 500)
ROLLOUTS, STEPS = 217, 4608
MIN_LIVES = 20
END_KEYS = ("health", "food", "drink", "energy")


def solve_p(n_start, steps, width):
    """p with n_start * (1 - (1 - p)^width) / p = steps. The left side falls as p rises."""
    if steps >= n_start * width:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if n_start * (1.0 - (1.0 - mid) ** width) / mid > steps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def end_probs(age_steps, n_lives):
    p, reach, n = [], [], float(n_lives)
    for j, s in enumerate(age_steps):
        reach.append(n / n_lives)
        if n < MIN_LIVES or s <= 0:
            p.append(None)
            n = 0.0
            continue
        if j == len(EDGES) - 1:
            p.append(min(n / s, 1.0))
            continue
        w = EDGES[j + 1] - EDGES[j]
        pj = solve_p(n, s, w)
        p.append(pj)
        n *= (1.0 - pj) ** w
    return p, reach


def self_test():
    rng = np.random.default_rng(0)
    for truth in ((0.002, 0.004, 0.008, 0.012, 0.006, 0.004, 0.010), (0.005,) * 7):
        per_age = np.repeat(truth[:-1], np.diff(EDGES))
        steps, n = np.zeros(len(EDGES)), 200000
        alive = np.ones(n, dtype=bool)
        for age in range(4000):
            pj = per_age[age] if age < EDGES[-1] else truth[-1]
            steps[np.digitize(age, EDGES) - 1] += alive.sum()
            alive &= rng.random(n) >= pj
        got, reach = end_probs(list(steps), n)
        worst = max(abs(g / t - 1.0) for g, t in zip(got, truth))
        assert worst < 0.03, (truth, got)
        assert abs(reach[3] - float(np.prod((1.0 - per_age[:150])))) < 0.005, reach
    return "self test passed: known and constant end probabilities recovered within 3 percent"


def one_seed(runs, arm, seed):
    with open(os.path.join(runs, "body", arm, f"seed{seed}.jsonl")) as f:
        body = [json.loads(x) for x in f if x.strip()]
    assert len(body) == ROLLOUTS and all(b["body_steps"] == STEPS for b in body), (arm, seed)
    tot = lambda k: math.fsum(b[k] for b in body)
    n = int(tot("episode_ends"))
    age_steps = [sum(b["age_steps"][j] for b in body) for j in range(len(EDGES))]
    age_empty = [math.fsum(b["age_empty_bar_sum"][j] for b in body) for j in range(len(EDGES))]
    assert sum(age_steps) == ROLLOUTS * STEPS, (arm, seed)
    p, reach = end_probs(age_steps, n + ENVS)
    assert all(age_empty[j] == 0 for j in range(3)), (arm, seed)    # no step before life age 150 has an empty bar
    out = {"n_lives": n, "life_length": tot("life_length_sum") / n,
           "end_empty_bar_share": tot("end_empty_bar_sum") / n}
    for k in END_KEYS:
        out[f"end_{k}"] = tot(f"end_{k}_sum") / n
    for j in range(len(EDGES)):
        out[f"age_step_share_{j}"] = age_steps[j] / (ROLLOUTS * STEPS)
        out[f"age_empty_bar_{j}"] = age_empty[j] / age_steps[j] if age_steps[j] else None
        out[f"end_prob_{j}"] = p[j]
        out[f"reach_{j}"] = reach[j]
        if 0 < j:
            out[f"reach_high_{j}"] = age_steps[j - 1] / ((EDGES[j] - EDGES[j - 1]) * (n + ENVS))
        if 0 < j < len(EDGES) - 1:
            out[f"reach_low_{j}"] = age_steps[j] / ((EDGES[j + 1] - EDGES[j]) * (n + ENVS))
    return out


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = t.confidence_interval(0.95)
    return {"diff": float(np.mean(a) - np.mean(b)), "t": float(t.statistic), "df": float(t.df),
            "p": float(t.pvalue), "ci95": [float(lo), float(hi)], "n": [len(a), len(b)]}


def main(runs, result_path, out_path):
    note = self_test()
    per_seed = {a: {str(s): one_seed(runs, a, s) for s in SEEDS} for a in ARMS}
    with open(result_path) as f:
        res = json.load(f)
    for a in ARMS:
        for s in SEEDS:
            mine, theirs = per_seed[a][str(s)], res["per_seed"][a][f"seed{s}.jsonl"]
            assert mine["n_lives"] == theirs["n_episodes"], (a, s)
            assert abs(mine["end_empty_bar_share"] - theirs["end_empty_bar_share"]) < 1e-9, (a, s)
    keys = list(per_seed["plain"]["10"])
    summary, contrasts = {a: {} for a in ARMS}, {}
    vals = lambda a, k: [per_seed[a][str(s)][k] for s in SEEDS]
    for k in keys:
        if any(v is None for a in ARMS for v in vals(a, k)):
            for a in ARMS:
                summary[a][k] = {"mean": None, "se": None, "n": sum(v is not None for v in vals(a, k))}
            continue
        for a in ARMS:
            v = vals(a, k)
            summary[a][k] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / math.sqrt(len(v))),
                             "n": len(v)}
        if len({v for a in ARMS for v in vals(a, k)}) == 1:     # one value in all 30 seeds: no test
            continue
        contrasts[k] = {"drive_minus_plain": welch(vals("drive", k), vals("plain", k)),
                        "yoked_minus_plain": welch(vals("yoked", k), vals("plain", k))}
    out = {"note": "Exploratory. No multiplicity correction. end_prob and reach come from the model in the docstring.",
           "self_test": note, "age_edges": list(EDGES), "environments": ENVS, "min_lives_for_end_prob": MIN_LIVES,
           "summary": summary, "contrasts": contrasts, "per_seed": per_seed}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(note)
    print(f"wrote {out_path}: {len(keys)} values, {len(contrasts)} with contrasts, "
          f"{sum(len(v) for v in per_seed.values())} seed rows")


if __name__ == "__main__":
    ENVS = 48
    main(*sys.argv[1:4])

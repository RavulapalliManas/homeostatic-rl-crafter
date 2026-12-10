"""Scorer of the life-end diagnostic (BUILD_v6.md section 13.9, protocol_life_ends.json).

Input   <runs>/metrics/<arm>/seed<k>.jsonl   the baseline log format, with the "finished" line of the drive patch
        <runs>/body/<arm>/seed<k>.jsonl      one line for each rollout, with the sums of drive_reward.life_stats
Output  For each seed, each arm (mean, standard error, 95% t interval over seeds) and Drive minus Plain (Welch):
  needs_loss_share        health that the needs rule took / health that the needs rule and creatures took. PRIMARY.
  *_loss_per_1000_steps   health that creatures, and the needs rule, took for each 1,000 steps.
  end_share_<cause>       share of life ends for each cause of drive_reward.CAUSES (creature, needs, lava, time, other).
  end_asleep_share        share of life ends with a sleeping agent before the last step. REGISTERED CONTRAST.
  end_dark_share          share of life ends with a light level below 0.5 before the last step.
  end_empty_bar_share     share of life ends with an empty bar before the last step.
  end_creature_empty_bar_share   share of life ends with the cause creature and an empty bar before the last step.
  end_hit_7_share         share of life ends with a creature loss of 7 or more on the last step.
  end_needs_loss_share    share of life ends on a step on which the needs rule took health.
  dark_asleep_share       share of the dark steps on which the agent sleeps. sleeping_share: of all steps.
  end_rate_age_<j>        life ends / steps, for each life-age bin; also for the causes creature and needs.
  late_*                  the same values for the last late_window_steps steps of the run.
  score, life_length      cumulative Crafter score and mean life length, for the record.
Label (protocol_life_ends.json): INVALID, NEEDS_MINOR, NEEDS_MAJOR or NEEDS_MIXED, from the 95% t interval of
needs_loss_share over the seeds of the Plain arm. The other values are secondary, with no multiplicity correction.

Memory: 10 files of 217 JSON lines of about 2 kB: under 10 MB.
Usage: python score_life_ends.py --runs <dir> --protocol protocol_life_ends.json --out result.json
"""
import argparse
import json
import math
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseline_repro"))
import score as sc  # noqa: E402
import score_arms as sa  # noqa: E402

CAUSES = ("none", "creature", "needs", "lava", "time", "other")       # drive_reward.CAUSES; test 5 compares them
LIFE_SUMS = ("life_creature_loss_sum", "life_needs_loss_sum", "life_recover_gain_sum", "life_early_loss_sum",
             "dark_steps", "dark_asleep_steps", "end_hit_7_or_more", "end_needs_loss")
LIFE_LISTS = ("age_creature_loss_sum", "age_needs_loss_sum", "end_cause", "end_cause_asleep", "end_cause_dark",
              "end_cause_empty_bar", "end_age_cause")
LATE_KEYS = ("needs_loss_share", "end_share_creature", "end_share_needs", "end_share_lava", "end_asleep_share",
             "end_empty_bar_share", "life_length")


def window_values(body, n_bins):
    """Values of a list of body lines. Raises ValueError when the lines are not a consistent life log."""
    total = lambda key: math.fsum(r[key] for r in body)
    col = lambda key, c: sum(r[key][c] for r in body)
    n, steps = int(total("episode_ends")), total("body_steps")
    cause = [col("end_cause", c) for c in range(len(CAUSES))]
    if n <= 0:
        raise ValueError("no life end in the window")
    if sum(cause) != n or cause[0] != 0:
        raise ValueError(f"{n} life ends, and causes {cause}")
    if total("life_early_loss_sum") != 0:
        raise ValueError("health changed before the mob update: the replay does not describe the game")
    creature, needs = total("life_creature_loss_sum"), total("life_needs_loss_sum")
    if creature + needs <= 0 or total("dark_steps") <= 0:
        raise ValueError("no health loss, or no dark step, in the window")
    out = {"n_ends": n, "needs_loss_share": needs / (needs + creature),
           "creature_loss_per_1000_steps": 1000.0 * creature / steps,
           "needs_loss_per_1000_steps": 1000.0 * needs / steps}
    for c in range(1, len(CAUSES)):
        out[f"end_share_{CAUSES[c]}"] = cause[c] / n
    out["end_asleep_share"] = sum(col("end_cause_asleep", c) for c in range(len(CAUSES))) / n
    out["end_dark_share"] = sum(col("end_cause_dark", c) for c in range(len(CAUSES))) / n
    out["end_empty_bar_share"] = total("end_empty_bar_sum") / n
    out["end_creature_empty_bar_share"] = col("end_cause_empty_bar", 1) / n
    out["end_hit_7_share"] = total("end_hit_7_or_more") / n
    out["end_needs_loss_share"] = total("end_needs_loss") / n
    out["dark_asleep_share"] = total("dark_asleep_steps") / total("dark_steps")
    out["sleeping_share"] = total("body_sleeping_sum") / steps
    out["life_length"] = total("life_length_sum") / n
    for j in range(n_bins):
        s = sum(r["age_steps"][j] for r in body)
        ends = [sum(r["end_age_cause"][j][c] for r in body) for c in range(len(CAUSES))]
        out[f"end_rate_age_{j}"] = sum(ends) / s if s else None
        out[f"end_rate_creature_age_{j}"] = ends[1] / s if s else None
        out[f"end_rate_needs_age_{j}"] = ends[2] / s if s else None
    return out


def seed_values(path, body_path, arm, proto):
    """Values of one seed. Raises ValueError when its two files do not satisfy the protocol."""
    rows, env_steps = sc.load_seed(path)
    if env_steps < proto["min_env_steps_per_seed"]:
        raise ValueError(f"{path}: {env_steps} steps, fewer than {proto['min_env_steps_per_seed']}")
    fin, want = sa.finished_line(path), proto["arms"][arm]
    if fin.get("drive_mode") != want["drive_mode"] or float(fin.get("drive_weight", "nan")) != want["drive_weight"]:
        raise ValueError(f"{path}: mode {fin.get('drive_mode')!r} and weight {fin.get('drive_weight')!r} "
                         f"do not fit the arm {arm!r}")
    if fin.get("n_devices") != 1:
        raise ValueError(f"{path}: the run saw {fin.get('n_devices')!r} devices, not 1")
    if fin.get("life_log") is not True:
        raise ValueError(f"{path}: the run did not set the life log")
    body = sa.load_body(body_path, env_steps, proto)
    n_bins = len(proto["age_edges"])
    for i, r in enumerate(body):
        missing = [k for k in LIFE_SUMS + LIFE_LISTS if k not in r]
        if missing:
            raise ValueError(f"{body_path}: line {i + 1} has no {missing[0]}")
        if any(len(r[k]) != len(CAUSES) for k in LIFE_LISTS[2:6]) or len(r["end_age_cause"]) != n_bins:
            raise ValueError(f"{body_path}: line {i + 1} has a list of the wrong length")
        if sum(r["end_cause"]) != r["episode_ends"]:
            raise ValueError(f"{body_path}: line {i + 1} has {r['episode_ends']} life ends and causes {r['end_cause']}")
    logged = {r["step"]: r["n_episodes"] for r in rows}
    for r in body:
        if r["episode_ends"] != logged.get(r["step"], 0):
            raise ValueError(f"{path}: step {r['step']} has {logged.get(r['step'], 0)} ended lives; "
                             f"the body file has {r['episode_ends']}")
    try:
        out = window_values(body, n_bins)
        late = window_values([r for r in body if r["step"] > env_steps - proto["late_window_steps"]], n_bins)
    except ValueError as e:
        raise ValueError(f"{body_path}: {e}")
    out.update({f"late_{k}": late[k] for k in LATE_KEYS})
    out["score"] = sc.seed_metrics(rows, env_steps, proto["final_window_steps"])["cumulative"]["score"]
    return out


def interval(values):
    """Mean, standard error and the 95% t interval over seeds."""
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return {"mean": mean, "se": float("nan"), "ci95": [float("nan")] * 2, "n": n}
    se = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1) / n)
    half = float(stats.t.ppf(0.975, n - 1)) * se
    return {"mean": mean, "se": se, "ci95": [mean - half, mean + half], "n": n}


def label(ci95, thresholds):
    lo, hi = ci95
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "INVALID"
    if hi < thresholds["minor_below"]:
        return "NEEDS_MINOR"
    if lo > thresholds["major_above"]:
        return "NEEDS_MAJOR"
    return "NEEDS_MIXED"


def score_runs(runs, proto):
    per_seed, problems = {}, []
    for arm in proto["arms"]:
        per_seed[arm] = {}
        for k in proto["seeds"]:
            m = os.path.join(runs, "metrics", arm, f"seed{k}.jsonl")
            b = os.path.join(runs, "body", arm, f"seed{k}.jsonl")
            try:
                per_seed[arm][str(k)] = seed_values(m, b, arm, proto)
            except (OSError, ValueError, KeyError, TypeError) as e:
                problems.append(f"{arm} seed {k}: {type(e).__name__}: {e}")
    summary, contrasts = {a: {} for a in proto["arms"]}, {}
    keys = sorted({k for a in per_seed for v in per_seed[a].values() for k in v})
    vals = lambda a, k: [v[k] for v in per_seed[a].values()]
    for k in keys:
        if any(x is None for a in per_seed for x in vals(a, k)) or any(not vals(a, k) for a in per_seed):
            continue
        for a in per_seed:
            summary[a][k] = interval(vals(a, k))
        contrasts[k] = {"drive-plain": sa.welch(vals("drive", k), vals("plain", k))}
    pm, rc = proto["primary"], proto["registered_contrast"]
    out = {"label": "INVALID", "problems": problems, "primary": None, "registered_contrast": None,
           "n_seeds": {a: len(per_seed[a]) for a in per_seed}, "summary": summary, "contrasts": contrasts,
           "per_seed": per_seed}
    if not problems:
        out["primary"] = {"arm": pm["arm"], "metric": pm["metric"], **summary[pm["arm"]][pm["metric"]]}
        out["registered_contrast"] = {"metric": rc["metric"], **contrasts[rc["metric"]]["drive-plain"]}
        out["label"] = label(out["primary"]["ci95"], proto["thresholds"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.protocol) as f:
        proto = json.load(f)
    out = score_runs(args.runs, proto)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"label {out['label']}; seeds {out['n_seeds']}; problems {len(out['problems'])}")
    for p in out["problems"]:
        print("  problem:", p)
    if out["primary"]:
        p, c = out["primary"], out["registered_contrast"]
        print(f"needs_loss_share, plain: {p['mean']:.4f} +- {p['se']:.4f} (n = {p['n']}), "
              f"95% interval {p['ci95'][0]:.4f} to {p['ci95'][1]:.4f}")
        print(f"end_asleep_share, drive minus plain: {c['diff']:+.4f}, p = {c['p']:.4g}, "
              f"95% interval {c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}")
        for a in out["summary"]:
            s = out["summary"][a]
            print(f"  {a}: ends by creature {s['end_share_creature']['mean']:.3f}, needs {s['end_share_needs']['mean']:.3f}, "
                  f"lava {s['end_share_lava']['mean']:.3f}; asleep at the end {s['end_asleep_share']['mean']:.3f}; "
                  f"score {s['score']['mean']:.2f}")


if __name__ == "__main__":
    main()

"""Scores the arms of the drive-reward experiment and applies protocol.json. No JAX.

Input   For each arm of protocol.json and each seed k, two files that the patched train.py writes:
          <runs>/metrics/<arm>/seed<k>.jsonl   the log format of the baseline run: one line for each rollout in which
                                               a life ends, and a last "finished" line (../baseline_repro/score.py)
          <runs>/body/<arm>/seed<k>.jsonl      one line for each rollout: the sums of drive_reward.rollout_stats
        Optional: <runs>/metrics/replay/seed<k>.jsonl, the stored baseline result.json, the stored baseline seed files.
Output  For each seed: the baseline metrics of ../baseline_repro/score.py and the body metrics below.
        For each arm: mean, standard error (ddof 1) and n of every metric.
        For each pair of arms: difference of means, Welch t, degrees of freedom, two-sided p, 95% interval.
        One label from protocol.json.

Per-seed metrics (the game reward only; the added term enters no metric)
  score               Crafter score over all training episodes, upstream logger counts (score.py, cumulative.score)
  reward_pct          100 * mean episode return / 22 over the final window (score.py, final.reward_pct_return)
  score_native        the score from the Craftax episode-end counts
  final_score         the score over the final window
  score18             the Crafter-score formula over the 18 achievements that are not need achievements
  n_episodes          lives that ended in the run
  life_length         sum of the lengths of the ended lives / n_episodes; final_life_length: final window
  drive_all_steps     mean drive over all steps
  drive_age_100_199   mean drive over the steps at life ages 100 to 199 (the manipulation check)
  empty_bar_share     share of steps with food, drink or energy at 0; sleeping_share: share of steps asleep
  end_*               state before the last step of a life: share with an empty bar, and the mean of each bar
  added_mean, added_sd, own_term_mean, own_term_sd      the added term and the own term, for each step
  rate_<NAME>         success rate of each need achievement, in percent

Welch test: t = (m_a - m_b) / sqrt(v_a/n_a + v_b/n_b), df by Welch-Satterthwaite, p from the t distribution.
Memory: at most 62 files of 217 lines of about 1 kB. Peak under 5 MB.

Usage: python score_arms.py --runs <dir> --protocol protocol.json [--baseline-result result.json]
                            [--baseline-seeds <dir with the stored seed*.jsonl>] [--out result.json]
"""
import argparse
import glob
import json
import math
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseline_repro"))
import score as sc  # noqa: E402

SUM_KEYS = ("body_steps", "episode_ends", "body_food_sum", "body_drink_sum", "body_energy_sum", "body_health_sum",
            "body_drive_sum", "body_empty_bar_sum", "body_sleeping_sum", "body_own_term_sum", "body_added_sum",
            "body_own_term_sq_sum", "body_added_sq_sum", "life_length_sum", "end_food_sum", "end_drink_sum",
            "end_energy_sum", "end_health_sum", "end_empty_bar_sum")
LIST_KEYS = ("age_steps", "age_drive_sum", "age_empty_bar_sum")
PAIRS = (("drive", "plain"), ("drive", "yoked"), ("yoked", "plain"))


def geo_score(rates):
    """The Crafter-score formula for any number of achievements. rates in percent."""
    return math.exp(math.fsum(math.log(1.0 + r) for r in rates) / len(rates)) - 1.0


def finished_line(path):
    last = None
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("event") == "finished":
                    last = row
    return last


def load_body(path, env_steps, proto):
    """The body lines of one seed. Raises ValueError unless the file holds one valid line for each rollout."""
    with open(path) as f:
        body = [json.loads(line) for line in f if line.strip()]
    per, n_bins = proto["steps_per_rollout"], len(proto["age_edges"])
    if len(body) != proto["body_lines_required"] or per * len(body) != env_steps:
        raise ValueError(f"{path}: {len(body)} lines for {env_steps} steps; the protocol asks for "
                         f"{proto['body_lines_required']} lines of {per} steps")
    for i, r in enumerate(body):
        missing = [k for k in ("step",) + SUM_KEYS + LIST_KEYS if k not in r]
        if missing:
            raise ValueError(f"{path}: line {i + 1} has no {missing[0]}")
        if r["step"] != per * (i + 1) or r["body_steps"] != per:
            raise ValueError(f"{path}: line {i + 1} has step {r['step']} and {r['body_steps']} steps")
        if any(len(r[k]) != n_bins for k in LIST_KEYS) or sum(r["age_steps"]) != per:
            raise ValueError(f"{path}: line {i + 1} has wrong life-age sums")
    return body


def seed_values(path, body_path, arm, proto):
    """Metrics of one seed. Raises ValueError when its two files do not satisfy protocol.json."""
    rows, env_steps = sc.load_seed(path)
    if env_steps < proto["min_env_steps_per_seed"]:
        raise ValueError(f"{path}: {env_steps} steps, fewer than {proto['min_env_steps_per_seed']}")
    fin = finished_line(path)
    want = proto["arms"][arm]
    if fin.get("drive_mode") != want["drive_mode"] or float(fin.get("drive_weight", "nan")) != want["drive_weight"]:
        raise ValueError(f"{path}: mode {fin.get('drive_mode')!r} and weight {fin.get('drive_weight')!r} "
                         f"do not fit the arm {arm!r}")
    if fin.get("n_devices") != 1:
        raise ValueError(f"{path}: the run saw {fin.get('n_devices')!r} devices, not 1")
    body = load_body(body_path, env_steps, proto)
    # The two files count the ended lives of a rollout from the same array. They must agree for every rollout.
    logged = {r["step"]: r["n_episodes"] for r in rows}
    if len(logged) != len(rows) or set(logged) - {r["step"] for r in body}:
        raise ValueError(f"{path}: a rollout line has a step that the body file does not hold, or a step twice")
    for r in body:
        if r["episode_ends"] != logged.get(r["step"], 0):
            raise ValueError(f"{path}: step {r['step']} has {logged.get(r['step'], 0)} ended lives; "
                             f"the body file has {r['episode_ends']}")

    window = proto["final_window_steps"]
    m = sc.seed_metrics(rows, env_steps, window)
    final_body = [r for r in body if r["step"] > env_steps - window]
    total = lambda key, sel=body: math.fsum(r[key] for r in sel)
    n_ep, steps = m["cumulative"]["n_episodes"], total("body_steps")
    need = proto["need_achievements"]
    rates = m["cumulative"]["success_rates"]
    bins = proto["manipulation_age_bins"]
    age_steps = sum(r["age_steps"][j] for r in body for j in bins)
    if age_steps <= 0:
        raise ValueError(f"{body_path}: no step at the life ages of the manipulation check")

    def mean_sd(key):
        mean = total(f"body_{key}_sum") / steps
        return mean, math.sqrt(max(total(f"body_{key}_sq_sum") / steps - mean * mean, 0.0))

    added_mean, added_sd = mean_sd("added")
    own_mean, own_sd = mean_sd("own_term")
    out = {
        "score": m["cumulative"]["score"],
        "reward_pct": m["final"]["reward_pct_return"],
        "score_native": m["cumulative"]["score_native"],
        "final_score": m["final"]["score"],
        "score18": geo_score([r for i, r in enumerate(rates) if i not in need.values()]),
        "n_episodes": n_ep,
        "life_length": total("life_length_sum") / n_ep,
        "final_life_length": total("life_length_sum", final_body) / m["final"]["n_episodes"],
        "drive_all_steps": total("body_drive_sum") / steps,
        "drive_age_100_199": math.fsum(r["age_drive_sum"][j] for r in body for j in bins) / age_steps,
        "empty_bar_share": total("body_empty_bar_sum") / steps,
        "sleeping_share": total("body_sleeping_sum") / steps,
        "end_empty_bar_share": total("end_empty_bar_sum") / n_ep,
        "added_mean": added_mean, "added_sd": added_sd, "own_term_mean": own_mean, "own_term_sd": own_sd,
    }
    for k in ("food", "drink", "energy", "health"):
        out[f"end_{k}"] = total(f"end_{k}_sum") / n_ep
    for name, i in need.items():
        out[f"rate_{name}"] = rates[i]
    return out


def welch(a, b):
    """a minus b. Returns the difference of means, t, df, the two-sided p and the 95% interval of the difference."""
    na, nb = len(a), len(b)
    ma, mb = math.fsum(a) / na, math.fsum(b) / nb
    nan = float("nan")
    if na < 2 or nb < 2:
        return {"diff": ma - mb, "t": nan, "df": nan, "p": nan, "ci95": [nan, nan], "n": [na, nb]}
    va = math.fsum((x - ma) ** 2 for x in a) / (na - 1)
    vb = math.fsum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    if se2 <= 0.0:
        return {"diff": ma - mb, "t": nan, "df": nan, "p": nan, "ci95": [nan, nan], "n": [na, nb]}
    se = math.sqrt(se2)
    t = (ma - mb) / se
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    half = float(stats.t.ppf(0.975, df)) * se
    return {"diff": ma - mb, "t": t, "df": df, "p": float(2.0 * stats.t.sf(abs(t), df)),
            "ci95": [ma - mb - half, ma - mb + half], "n": [na, nb]}


def label(contrasts, alpha):
    """Applies the labels of protocol.json. contrasts[metric]["a-b"] is a welch() result."""
    dp, dy = contrasts["score"]["drive-plain"], contrasts["score"]["drive-yoked"]
    d18, mc = contrasts["score18"]["drive-plain"], contrasts["drive_age_100_199"]["drive-plain"]
    if not all(math.isfinite(x["p"]) for x in (dp, dy, mc)):
        return "INVALID", {"reason": "a test has no finite p-value"}
    manipulation = bool(mc["diff"] < 0 and mc["p"] < alpha)
    detail = {"manipulation_check_passes": manipulation}
    if dp["p"] < alpha and dp["diff"] < 0:
        return "HARM", detail
    if dp["p"] < alpha and dp["diff"] > 0:
        failed = []
        if not (dy["diff"] > 0 and dy["p"] < alpha):
            failed.append("score: drive minus yoked is not above 0 with p < alpha")
        if not d18["diff"] > 0:
            failed.append("score18: drive minus plain is not above 0")
        detail["failed_conditions"] = failed
        return ("GAIN_NOT_SEPARATED" if failed else "GAIN_SUPPORTED"), detail
    return ("NULL_DRIVE_FELL" if manipulation else "NO_CONCLUSION"), detail


def replay_compare(replay_path, stored_path, window):
    """How far is a second run of one seed from the stored run? Descriptive."""
    (a, steps_a), (b, steps_b) = sc.load_seed(replay_path), sc.load_seed(stored_path)
    same = 0
    for x, y in zip(a, b):
        if any(x[k] != y[k] for k in ("step", "n_episodes", "return_sum", "ach_counts")):
            break
        same += 1
    out = {"rollout_lines": [len(a), len(b)], "identical_leading_lines": same,
           "first_different_step": a[same]["step"] if same < min(len(a), len(b)) else None}
    for name, rows, steps in (("replay", a, steps_a), ("stored", b, steps_b)):
        m = sc.seed_metrics(rows, steps, window)
        out[name] = {"score": m["cumulative"]["score"], "reward_pct": m["final"]["reward_pct_return"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--baseline-result", default="")
    ap.add_argument("--baseline-seeds", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    proto = json.load(open(args.protocol))
    alpha, want = proto["alpha"], [f"seed{k}.jsonl" for k in proto["seeds"]]

    arms, problems = {}, []
    for arm in proto["arms"]:
        arms[arm] = {}
        for kind in ("metrics", "body"):
            found = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.runs, kind, arm, "seed*.jsonl")))
            for name in sorted(set(found) - set(want)):
                problems.append(f"{kind}/{arm}/{name}: not a seed of the protocol")
        for name in want:
            path, body_path = os.path.join(args.runs, "metrics", arm, name), os.path.join(args.runs, "body", arm, name)
            absent = [kind for kind, p in (("metrics", path), ("body", body_path)) if not os.path.exists(p)]
            if absent:
                problems.extend(f"{kind}/{arm}/{name}: missing" for kind in absent)
                continue
            try:
                arms[arm][name] = seed_values(path, body_path, arm, proto)
            except (ValueError, KeyError) as e:
                problems.append(f"{arm}/{name}: {e}")

    metrics = sorted({k for a in arms.values() for v in a.values() for k in v})
    summary, contrasts = {}, {}
    for arm, seeds in arms.items():
        summary[arm] = {}
        for k in metrics:
            vals = [v[k] for v in seeds.values()]
            if vals:
                mean, se = sc.mean_se(vals)
                summary[arm][k] = {"mean": mean, "standard_error": se, "n": len(vals)}
    for k in metrics:
        contrasts[k] = {}
        for a, b in PAIRS:
            va, vb = [v[k] for v in arms[a].values()], [v[k] for v in arms[b].values()]
            if va and vb:
                contrasts[k][f"{a}-{b}"] = welch(va, vb)

    complete = not problems and all(len(arms[a]) == proto["n_seeds_required"] for a in proto["arms"])
    name, detail = label(contrasts, alpha) if complete else ("INVALID", {"problems": problems})
    result = {"label": name, "detail": detail, "alpha": alpha, "primary": None, "manipulation_check": None,
              "n_seeds": {a: len(s) for a, s in arms.items()}, "summary": summary, "contrasts": contrasts,
              "per_seed": arms, "problems": problems}
    if "score" in contrasts and "drive-plain" in contrasts["score"]:
        result["primary"] = contrasts["score"]["drive-plain"]
        result["manipulation_check"] = contrasts["drive_age_100_199"]["drive-plain"]

    if args.baseline_result and arms["plain"]:
        stored = json.load(open(args.baseline_result))["per_seed"]
        result["plain_against_stored_baseline"] = {
            "note": "descriptive; plain minus the stored baseline seeds of 8 Dec 2026",
            "score": welch([v["score"] for v in arms["plain"].values()],
                           [v["cumulative"]["score"] for v in stored.values()]),
            "reward_pct": welch([v["reward_pct"] for v in arms["plain"].values()],
                                [v["final"]["reward_pct_return"] for v in stored.values()])}
    if args.baseline_seeds:
        result["replay"] = {}
        for path in sorted(glob.glob(os.path.join(args.runs, "metrics", "replay", "seed*.jsonl"))):
            stored_path = os.path.join(args.baseline_seeds, os.path.basename(path))
            try:
                result["replay"][os.path.basename(path)] = replay_compare(path, stored_path, proto["final_window_steps"])
            except (ValueError, OSError) as e:
                result["replay"][os.path.basename(path)] = {"problem": str(e)}

    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)
    show = ("score", "reward_pct", "score18", "life_length", "drive_age_100_199", "added_mean", "added_sd")
    print(json.dumps({
        "label": name, "detail": detail, "n_seeds": result["n_seeds"],
        "summary": {a: {k: s[k] for k in show if k in s} for a, s in summary.items()},
        "contrasts": {k: contrasts[k] for k in ("score", "score18", "drive_age_100_199", "reward_pct") if k in contrasts},
        "plain_against_stored_baseline": result.get("plain_against_stored_baseline"),
        "replay": result.get("replay")}, indent=1))
    return result


if __name__ == "__main__":
    main()

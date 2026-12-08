"""Reward % and Crafter score from the per-rollout JSONL logs of the reproduction run. Pure Python, no JAX.

Formulas
  success rate  s_i = 100 * (episodes that unlocked achievement i) / (episodes), in percent
  Crafter score S   = exp( (1/N) * sum_i ln(1 + s_i) ) - 1          (Hafner 2021, arXiv 2109.06780, Sec. 3;
                                                                     danijar/crafter analysis/common.py line 54)
  reward %, return form       = 100 * (mean episode return) / 22    (Dedieu 2025 Sec. 4.1: "the reward divided by
                                                                     the maximum reward of 22")
  reward %, success-rate form = (1/N) * sum_i s_i                   (Dedieu 2025 footnote 1; ignores health reward)

Input: one file seed<k>.jsonl for each seed. Each rollout line holds
  {"step": env steps at the end of the rollout, "n_episodes": int, "return_sum": float, "ach_counts": [22 floats]}
and the last line is {"event": "finished", "env_steps": int}.
A rollout line can also hold "ach_counts_native": [22 floats], the counts from the Craftax episode-end info.
A line can also hold the memory fields max_rss_kb and live_array_bytes. The scorer does not read them.
ach_counts is the upstream ITC logger. The numbers of the ITC paper use it, and it sets the verdict.
The logger of Dedieu et al. is unknown, because we found no public code for it.
When every line has the native counts, the report adds score_native, the count difference, and
verdict_native_counts: the verdict that the same rule gives with the native score. All three are descriptive.

Windows
  cumulative   : all episodes that end within the budget (the Crafter definition).
  final window : episodes that end in rollouts with step > env_steps - final_window_steps.

Each metric is computed per seed. The report gives the mean and the standard error over seeds
(sample standard deviation, ddof = 1, divided by sqrt(n)).

Memory: one seed file is at most 217 lines of about 600 bytes. Peak under 1 MB.

Usage: python score.py --runs <dir with seed*.jsonl> --pass-rule pass_rule.json [--out result.json]
"""
import argparse
import glob
import json
import math
import os

N_ACHIEVEMENTS = 22
MAX_REWARD = 22.0


def success_rates(ach_counts, n_episodes):
    """Counts of episodes that unlocked each achievement -> percent in [0, 100]."""
    if n_episodes <= 0:
        raise ValueError("no finished episodes: success rates are undefined")
    rates = [100.0 * c / n_episodes for c in ach_counts]
    if any((not math.isfinite(r)) or r < -1e-6 or r > 100.0 + 1e-6 for r in rates):
        raise ValueError(f"success rate outside [0, 100]: {rates}")
    return rates


def crafter_score(rates):
    """Geometric mean with a 1% offset. rates in percent."""
    if len(rates) != N_ACHIEVEMENTS:
        raise ValueError(f"expected {N_ACHIEVEMENTS} achievements, got {len(rates)}")
    return math.exp(sum(math.log(1.0 + r) for r in rates) / len(rates)) - 1.0


def reward_pct_from_rates(rates):
    if len(rates) != N_ACHIEVEMENTS:
        raise ValueError(f"expected {N_ACHIEVEMENTS} achievements, got {len(rates)}")
    return sum(rates) / len(rates)


def reward_pct_from_return(return_sum, n_episodes):
    if n_episodes <= 0:
        raise ValueError("no finished episodes: mean return is undefined")
    return 100.0 * (return_sum / n_episodes) / MAX_REWARD


def load_seed(path):
    """Returns (rollout lines, env_steps). Fails when the run did not write its 'finished' line."""
    rows, env_steps = [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("event") == "finished":
                env_steps = int(row["env_steps"])
            else:
                if len(row["ach_counts"]) != N_ACHIEVEMENTS:
                    raise ValueError(f"{path}: expected {N_ACHIEVEMENTS} achievement counts")
                rows.append(row)
    if env_steps is None:
        raise ValueError(f"{path}: no 'finished' line. The run is incomplete.")
    if any(r["step"] > env_steps for r in rows):
        raise ValueError(f"{path}: a rollout line is beyond env_steps")
    return rows, env_steps


def aggregate(rows, key="ach_counts"):
    n = sum(r["n_episodes"] for r in rows)
    ret = sum(r["return_sum"] for r in rows)
    counts = [sum(r[key][i] for r in rows) for i in range(N_ACHIEVEMENTS)]
    return n, ret, counts


def seed_metrics(rows, env_steps, final_window_steps):
    out = {"env_steps": env_steps}
    windows = {"cumulative": rows,
               "final": [r for r in rows if r["step"] > env_steps - final_window_steps]}
    for name, sel in windows.items():
        n, ret, counts = aggregate(sel)
        rates = success_rates(counts, n)
        out[name] = dict(n_episodes=n, score=crafter_score(rates),
                         reward_pct_return=reward_pct_from_return(ret, n),
                         reward_pct_rates=reward_pct_from_rates(rates), success_rates=rates)
        if all("ach_counts_native" in r for r in sel):
            native = aggregate(sel, "ach_counts_native")[2]
            out[name]["score_native"] = crafter_score(success_rates(native, n))
            out[name]["native_minus_logger_unlocks"] = sum(native) - sum(counts)
    return out


def mean_se(values):
    n = len(values)
    m = sum(values) / n
    if n < 2:
        return m, float("nan")
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m, math.sqrt(var / n)


def verdict(reward_mean, score_mean, n_seeds, min_steps, rule):
    """Applies pass_rule.json. Returns (verdict, detail)."""
    r_lo, r_hi = rule["primary_metrics"]["reward_pct"]["interval"]
    s_lo, s_hi = rule["primary_metrics"]["score"]["interval"]
    if (n_seeds != rule["n_seeds_required"] or min_steps < rule["min_env_steps_per_seed"]
            or not math.isfinite(reward_mean) or not math.isfinite(score_mean)):
        return "INVALID", dict(n_seeds=n_seeds, min_env_steps=min_steps)
    r_ok = r_lo <= reward_mean <= r_hi
    s_ok = s_lo <= score_mean <= s_hi
    name = {2: "REPRODUCED", 1: "PARTIAL", 0: "NOT_REPRODUCED"}[int(r_ok) + int(s_ok)]
    return name, dict(reward_in_interval=r_ok, score_in_interval=s_ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pass-rule", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rule = json.load(open(args.pass_rule))
    window = rule["primary_metrics"]["reward_pct"]["final_window_steps"]

    paths = sorted(glob.glob(os.path.join(args.runs, "seed*.jsonl")))
    if not paths:
        raise SystemExit(f"no seed*.jsonl files in {args.runs}")
    per_seed = {os.path.basename(p): seed_metrics(*load_seed(p), window) for p in paths}
    vals = list(per_seed.values())

    summary = {"n_seeds": len(vals), "per_seed": per_seed, "summary": {}}
    for win in ("cumulative", "final"):
        keys = ["score", "reward_pct_return", "reward_pct_rates"]
        if all("score_native" in v[win] for v in vals):
            keys += ["score_native", "native_minus_logger_unlocks"]
        for key in keys:
            m, se = mean_se([v[win][key] for v in vals])
            summary["summary"][f"{win}.{key}"] = {"mean": m, "standard_error": se}
    reward_mean = summary["summary"]["final.reward_pct_return"]["mean"]      # primary, pass_rule.json
    score_mean = summary["summary"]["cumulative.score"]["mean"]              # primary, pass_rule.json
    name, detail = verdict(reward_mean, score_mean, len(vals), min(v["env_steps"] for v in vals), rule)
    summary["primary"] = dict(reward_pct=reward_mean, score=score_mean, verdict=name, detail=detail,
                              published=rule["published"],
                              reward_interval=rule["primary_metrics"]["reward_pct"]["interval"],
                              score_interval=rule["primary_metrics"]["score"]["interval"])
    if "cumulative.score_native" in summary["summary"]:
        native_mean = summary["summary"]["cumulative.score_native"]["mean"]
        summary["primary"]["score_native"] = native_mean
        summary["primary"]["verdict_native_counts"] = verdict(
            reward_mean, native_mean, len(vals), min(v["env_steps"] for v in vals), rule)[0]
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("n_seeds", "summary", "primary")}, indent=1))


if __name__ == "__main__":
    main()

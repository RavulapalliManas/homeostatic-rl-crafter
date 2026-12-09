"""Second calculation of the drive-reward result from the raw run files. It imports no project code.

Purpose  Check result.json of score_arms.py with separate code, and test whether the label depends on the Welch test.
Input    <runs>/metrics/<arm>/seed<k>.jsonl and <runs>/body/<arm>/seed<k>.jsonl for the arms plain, drive, yoked and
         the seeds 10 to 19. The definitions come from BUILD_v6 section 13.8 and the docstring of score_arms.py.
Output   A JSON file: per-seed values, arm means, the registered Welch contrasts (scipy.stats.ttest_ind), the label
         from the registered rule, the largest gap to result.json, and three sensitivity tests of the primary contrast
         that the protocol does not register: an exact permutation test, a Mann-Whitney test and a paired t-test.
Memory   62 files of at most 200 kB and one array of 184,756 x 10 int8 indices. Peak under 100 MB.
Usage    python independent_recount.py <runs> <result.json> <out.json>
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

ARMS, SEEDS = ("plain", "drive", "yoked"), tuple(range(10, 20))
WINDOW, ALPHA, N_ACH = 50000, 0.05, 22
NEED = (2, 4, 11, 15)          # EAT_COW, COLLECT_DRINK, EAT_PLANT, WAKE_UP
AGE_BINS = (2, 3)              # life ages 100 to 149 and 150 to 199


def crafter(rates):
    return float(np.exp(np.mean(np.log1p(np.asarray(rates, dtype=np.float64)))) - 1.0)


def one_seed(runs, arm, seed):
    lines = [json.loads(x) for x in open(os.path.join(runs, "metrics", arm, f"seed{seed}.jsonl")) if x.strip()]
    rows = [r for r in lines if "event" not in r]
    fin = [r for r in lines if r.get("event") == "finished"]
    assert len(fin) == 1 and fin[0]["env_steps"] == 999936 and fin[0]["n_devices"] == 1, (arm, seed, fin)
    body = [json.loads(x) for x in open(os.path.join(runs, "body", arm, f"seed{seed}.jsonl")) if x.strip()]
    assert len(body) == 217 and [b["step"] for b in body] == [4608 * (i + 1) for i in range(217)], (arm, seed)
    n = sum(r["n_episodes"] for r in rows)
    assert n == sum(b["episode_ends"] for b in body), (arm, seed)
    counts = np.sum([r["ach_counts"] for r in rows], axis=0)
    native = np.sum([r["ach_counts_native"] for r in rows], axis=0)
    assert counts.shape == (N_ACH,)
    rates = 100.0 * counts / n
    last = [r for r in rows if r["step"] > fin[0]["env_steps"] - WINDOW]
    age_steps = sum(b["age_steps"][j] for b in body for j in AGE_BINS)
    return {
        "mode": fin[0]["drive_mode"], "weight": fin[0]["drive_weight"], "n_episodes": n,
        "score": crafter(rates),
        "score_native": crafter(100.0 * native / n),
        "score18": crafter([r for i, r in enumerate(rates) if i not in NEED]),
        "reward_pct": 100.0 * sum(r["return_sum"] for r in last) / sum(r["n_episodes"] for r in last) / 22.0,
        "drive_age_100_199": sum(b["age_drive_sum"][j] for b in body for j in AGE_BINS) / age_steps,
        "life_length": sum(b["life_length_sum"] for b in body) / n,
    }


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    t = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = t.confidence_interval(0.95)
    return {"diff": float(a.mean() - b.mean()), "t": float(t.statistic), "df": float(t.df), "p": float(t.pvalue),
            "ci95": [float(lo), float(hi)]}


def exact_permutation(a, b):
    """Two-sided exact permutation p of the difference of means over all splits of the pooled values."""
    pooled = np.concatenate([a, b])
    idx = np.array(list(itertools.combinations(range(len(pooled)), len(a))), dtype=np.int8)
    sums = pooled[idx].sum(axis=1)
    diffs = sums / len(a) - (pooled.sum() - sums) / len(b)
    obs = np.mean(a) - np.mean(b)
    return {"n_splits": int(len(idx)), "p": float(np.mean(np.abs(diffs) >= abs(obs) - 1e-12))}


def main(runs, result_path, out_path):
    per = {arm: {s: one_seed(runs, arm, s) for s in SEEDS} for arm in ARMS}
    want = {"plain": ("plain", 0.0), "drive": ("own", 1.0), "yoked": ("yoked", 1.0)}
    for arm in ARMS:
        assert all((v["mode"], v["weight"]) == want[arm] for v in per[arm].values()), arm
    col = lambda arm, k: np.array([per[arm][s][k] for s in SEEDS], dtype=np.float64)
    keys = ("score", "score_native", "score18", "reward_pct", "drive_age_100_199", "life_length")
    summary = {arm: {k: {"mean": float(col(arm, k).mean()), "standard_error": float(stats.sem(col(arm, k))), "n": len(SEEDS)}
                     for k in keys} for arm in ARMS}
    contrasts = {k: {f"{a}-{b}": welch(col(a, k), col(b, k))
                     for a, b in (("drive", "plain"), ("drive", "yoked"), ("yoked", "plain"))} for k in keys}

    dp, dy = contrasts["score"]["drive-plain"], contrasts["score"]["drive-yoked"]
    d18, mc = contrasts["score18"]["drive-plain"], contrasts["drive_age_100_199"]["drive-plain"]
    manipulation = mc["diff"] < 0 and mc["p"] < ALPHA
    if dp["p"] < ALPHA and dp["diff"] < 0:
        label = "HARM"
    elif dp["p"] < ALPHA and dp["diff"] > 0:
        separated = dy["diff"] > 0 and dy["p"] < ALPHA and d18["diff"] > 0
        label = "GAIN_SUPPORTED" if separated else "GAIN_NOT_SEPARATED"
    else:
        label = "NULL_DRIVE_FELL" if manipulation else "NO_CONCLUSION"

    ref = json.load(open(result_path))
    gap = 0.0
    for arm in ARMS:
        for s in SEEDS:
            for k in keys:
                gap = max(gap, abs(per[arm][s][k] - ref["per_seed"][arm][f"seed{s}.jsonl"][k]))
    for k in keys:
        for pair, c in contrasts[k].items():
            for f in ("diff", "t", "df", "p"):
                gap = max(gap, abs(c[f] - ref["contrasts"][k][pair][f]))
            gap = max(gap, max(abs(x - y) for x, y in zip(c["ci95"], ref["contrasts"][k][pair]["ci95"])))

    a, b = col("drive", "score"), col("plain", "score")
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    sd_pooled = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0))

    def detectable(n):
        """Difference with 80% power in a two-sided 5% test at n seeds for each arm, at the pooled SD seen here."""
        df = 2 * n - 2
        return float((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * sd_pooled * np.sqrt(2.0 / n))

    paired = stats.ttest_rel(a, b)
    mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    out = {
        "label": label, "label_in_result_json": ref["label"], "manipulation_check_passes": bool(manipulation),
        "largest_absolute_gap_to_result_json": gap,
        "summary": summary, "contrasts": contrasts,
        "primary_sensitivity_not_registered": {
            "exact_permutation": exact_permutation(a, b),
            "mann_whitney": {"U": float(mwu.statistic), "p": float(mwu.pvalue)},
            "paired_by_seed": {"mean_diff": float(np.mean(a - b)), "t": float(paired.statistic), "p": float(paired.pvalue),
                               "pearson_r_between_arms": float(np.corrcoef(a, b)[0, 1])},
            "seeds_with_drive_above_plain": int(np.sum(a > b)),
        },
        "resolution_post_hoc": {
            "standard_error_of_difference": se, "pooled_sd": sd_pooled,
            "difference_with_80pct_power_n10": detectable(10), "difference_with_80pct_power_n20": detectable(20),
            "plain_mean": float(b.mean()),
        },
        "per_seed": {arm: {str(s): per[arm][s] for s in SEEDS} for arm in ARMS},
    }
    json.dump(out, open(out_path, "w"), indent=1)
    show = dict(out)
    del show["per_seed"], show["summary"]
    show["contrasts"] = {k: contrasts[k]["drive-plain"] for k in keys}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

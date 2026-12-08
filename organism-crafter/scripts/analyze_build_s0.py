"""BUILD_v6 Stage 0: score the declared predictions P0.1-P0.4 (BUILD_v6.md section 2) from results/v6/s0/*.

Run from ~/organism: python src/scripts/analyze_build_s0.py. Prints by default; --out writes a new file without overwriting historical analysis.
AUC = mean Crafter score over the 8 evaluation checkpoints at (1, 1), per seed. Welch tests, one-sided where declared.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from craftax.craftax_classic.constants import Achievement
from scipy import stats

R = "results/v6/s0"
ARMS = ["a1_m1", "a2_m6", "a3_m24", "a4_m1_fixtau", "a5_m6_fixtau", "a6_m24_fixtau", "a7_m1_inv"]
NAMES = [a.name.lower() for a in Achievement]


def load(arm):
    if not os.path.exists(f"{R}/{arm}/summary.json"):
        return None
    s = json.load(open(f"{R}/{arm}/summary.json"))
    with np.load(f"{R}/{arm}/evals.npz") as e:
        rates = np.asarray(e["rates"][:, :, 0])
        score = np.expm1(np.log1p(rates).mean(-1))
        auc = np.asarray(s["auc_per_seed_condition"])[:, 0]
        if rates.ndim != 3 or rates.shape[-1] != 22 or auc.shape != (rates.shape[0],):
            raise ValueError(f"{arm}: source shapes do not match seeds/checkpoints/22 achievements")
        if s.get("n_seeds", len(auc)) != len(auc):
            raise ValueError(f"{arm}: source seed count disagrees with summary")
        if not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 100)):
            raise ValueError(f"{arm}: invalid achievement rates")
        if not np.allclose(score, np.asarray(s["eval_score"])[:, :, 0], atol=1e-4) or not np.allclose(score.mean(1), auc, atol=1e-4):
            raise ValueError(f"{arm}: raw rates disagree with summary AUC")
        return dict(auc=auc, s=s, rates=rates.mean(1), life=np.asarray(e["life"][:, :, 0]))


def gt(a, b, name, out):
    t = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    d = float(a.mean() - b.mean())
    print(f"  {name}: diff {d:+.3f}, Welch t {t.statistic:.2f}, one-sided p {t.pvalue:.3g}")
    out[name] = dict(diff=d, t=float(t.statistic), p_one=float(t.pvalue))
    return t.pvalue < 0.05


def interaction_contrast(a, b, c, d, paired=True):
    """Difference of pressure effects, with uncertainty at the training-seed unit.

    Paired: (a-b)-(c-d) per common seed. Independent: four independent arm means,
    Welch-Satterthwaite degrees of freedom. Neither identifies causal mediation.
    """
    xs = [np.asarray(x, dtype=float) for x in (a, b, c, d)]
    if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() for x in xs):
        raise ValueError("interaction requires finite one-dimensional per-seed vectors with n >= 2")
    delta = float(xs[0].mean() - xs[1].mean() - xs[2].mean() + xs[3].mean())
    if paired:
        if len({len(x) for x in xs}) != 1:
            raise ValueError("paired interaction requires equal seed counts")
        z = xs[0] - xs[1] - xs[2] + xs[3]
        variance, df = z.var(ddof=1) / len(z), len(z) - 1
    else:
        terms = np.array([x.var(ddof=1) / len(x) for x in xs])
        variance = terms.sum()
        denom = sum(v * v / (len(x) - 1) for v, x in zip(terms, xs))
        df = variance * variance / denom if denom else float("inf")
    se = float(np.sqrt(variance))
    width = float(stats.t.ppf(.975, df) * se) if se else 0.0
    p = float(2 * stats.t.sf(abs(delta / se), df)) if se else (1.0 if delta == 0 else 0.0)
    return dict(contrast="(6x-1x)_price_set - (6x-1x)_fixed", estimate=delta, se=se,
                ci95=[delta - width, delta + width], p_two=p, df=float(df) if np.isfinite(df) else None,
                design="paired_by_training_seed" if paired else "independent_arms",
                n=[len(x) for x in xs], causal_mediation=False)


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=R)
    ap.add_argument("--out", help="new JSON output; existing files are never overwritten")
    ap.add_argument("--interaction-design", choices=("paired", "independent"), default="paired")
    args = ap.parse_args()
    R = args.results
    if not Path(R).is_dir() or not any((Path(R) / a / "summary.json").exists() for a in ARMS):
        raise FileNotFoundError(f"No Stage 0 source results at {R}; no results were reconstructed")
    A = {a: load(a) for a in ARMS}
    out = dict(arms={})
    print("arm | AUC mean ± sd (n) | lifespan | sleep share | deaths asleep | approx KL | clip frac | entropy | tau | grad norm")
    for a, r in A.items():
        if r is None:
            print(f"{a}: missing"); continue
        s, ss = r["s"], r["s"]["step_size"]
        m = lambda k: float(np.mean(ss[k]))
        row = dict(auc_mean=float(r["auc"].mean()), auc_sd=float(r["auc"].std(ddof=1)), n=int(len(r["auc"])), life=s["mean_lifespan"],
                   sleep=s["sleep_frac"], asleep_death_share=s["asleep_deaths"] / max(s["deaths"], 1), approx_kl=m("approx_kl"),
                   clipfrac=m("clipfrac"), ent=m("ent"), tau=m("tau"), gnorm=m("gnorm"), wall_s=s["wall_s"], code_sha=s.get("code_sha"))
        out["arms"][a] = row
        print(f"{a} | {row['auc_mean']:.3f} ± {row['auc_sd']:.3f} ({row['n']}) | {row['life']:.1f} | {row['sleep']:.3f} | "
              f"{row['asleep_death_share']:.3f} | {row['approx_kl']:.5f} | {row['clipfrac']:.4f} | {row['ent']:.3f} | {row['tau']:.3f} | {row['gnorm']:.3f}")

    have = lambda *xs: all(A[x] is not None for x in xs)
    if have("a1_m1", "a2_m6", "a3_m24"):
        print("P0.1 inverted U, price-set temperature:")
        p = {}
        ok = gt(A["a2_m6"]["auc"], A["a1_m1"]["auc"], "6x > 1x", p) & gt(A["a2_m6"]["auc"], A["a3_m24"]["auc"], "6x > 24x", p)
        out["P0.1"] = dict(tests=p, holds=bool(ok)); print("  holds:", bool(ok))
        kl = [out["arms"][a]["approx_kl"] for a in ("a1_m1", "a2_m6", "a3_m24")]
        cf = [out["arms"][a]["clipfrac"] for a in ("a1_m1", "a2_m6", "a3_m24")]
        steady = bool(kl[2] > kl[1] > kl[0] and kl[2] / kl[0] >= 1.5)
        out["P0.3"] = dict(approx_kl=kl, clipfrac=cf, ratio_24_over_1=kl[2] / kl[0], rises_steadily=steady)
        print(f"P0.3 step size: approx KL at 1x, 6x, 24x = {kl[0]:.5f}, {kl[1]:.5f}, {kl[2]:.5f}; ratio 24x/1x {kl[2] / kl[0]:.2f}; "
              f"clip fraction {cf[0]:.4f}, {cf[1]:.4f}, {cf[2]:.4f}; rises steadily: {steady}")
    if have("a4_m1_fixtau", "a5_m6_fixtau", "a6_m24_fixtau"):
        print("P0.2 inverted U, fixed temperature 0.407:")
        p = {}
        ok = gt(A["a5_m6_fixtau"]["auc"], A["a4_m1_fixtau"]["auc"], "6x > 1x (fixed tau)", p) & \
            gt(A["a5_m6_fixtau"]["auc"], A["a6_m24_fixtau"]["auc"], "6x > 24x (fixed tau)", p)
        out["P0.2"] = dict(tests=p, holds=bool(ok)); print("  holds:", bool(ok))
    if have("a1_m1", "a7_m1_inv"):
        print("P0.4 inventory as input:")
        p = {}
        ok = gt(A["a7_m1_inv"]["auc"], A["a1_m1"]["auc"], "inventory > none", p)
        d = A["a7_m1_inv"]["rates"].mean(0) - A["a1_m1"]["rates"].mean(0)
        top = np.argsort(-np.abs(d))[:6]
        out["P0.4"] = dict(tests=p, holds=bool(ok), ach_diff={NAMES[i]: float(d[i]) for i in top})
        print("  holds:", bool(ok), "| largest achievement-rate changes (points):", {NAMES[i]: round(float(d[i]), 1) for i in top})
    for a in ("a1_m1", "a2_m6"):                     # parent candidates: survivor = longest evaluation life, achiever = highest AUC
        if A[a] is not None:
            life = A[a]["life"][:, -2:].mean(1)
            out.setdefault("parents", {})[a] = dict(survivor_seed_index=int(life.argmax()), survivor_life=float(life.max()),
                                                    achiever_seed_index=int(A[a]["auc"].argmax()), achiever_auc=float(A[a]["auc"].max()))
    print("parents:", out.get("parents"))
    if have("a1_m1", "a2_m6", "a4_m1_fixtau", "a5_m6_fixtau"):
        xs = [A[a] for a in ("a2_m6", "a1_m1", "a5_m6_fixtau", "a4_m1_fixtau")]
        if args.interaction_design == "paired":
            signatures = [(x["s"].get("seed0"), x["s"].get("n_seeds")) for x in xs]
            if signatures[0][0] is None or signatures[0][1] is None or len(set(signatures)) != 1:
                raise ValueError("paired interaction requires matching explicit seed0/n_seeds metadata")
        for metric in ("auc", "reward_pct"):
            vectors = [x["auc"] if metric == "auc" else x["rates"].mean(-1) for x in xs]
            out.setdefault("interaction", {})[metric] = interaction_contrast(*vectors, paired=args.interaction_design == "paired")
        rise = xs[0]["auc"].mean() - xs[1]["auc"].mean()
        rise_fix = xs[2]["auc"].mean() - xs[3]["auc"].mean()
        out["descriptive_noncausal_ratio"] = dict(value=float(1 - rise_fix / rise) if abs(rise) > 1e-12 else None,
            definition="1 - fixed_temperature_rise / price_set_rise", causal_interpretation=False,
            limitation="training and evaluation action selection differ; this is not a mediation estimate")
        print("Pressure-by-temperature interaction:", json.dumps(out["interaction"]))
    out["missing_arms"] = [a for a in ARMS if A[a] is None]
    out["analysis_scope"] = "descriptive reanalysis; original declared tests retained; new interaction is exploratory"
    if args.out:
        with open(args.out, "x") as f:
            json.dump(out, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()

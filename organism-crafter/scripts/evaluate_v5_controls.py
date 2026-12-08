"""Evaluate existing Line A weights under crossed action-selection and mortality settings.

Run on the analysis host, not the Mac. No learning or optimizer updates occur.
Peak memory: one batched parameter file (capped by --max-param-mb), one seed's
evaluation states (eval_envs * roughly 1,400 floats plus Craftax states), and small
seed x checkpoint x condition x achievement summaries. Curve mode requires every
registered checkpoint; final-only files never produce a curve AUC.
"""
import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from organism.eval.crafter_metrics import crafter_score, reward_percent
from organism.runinfo import code_sha
from organism.train.ppo_v5 import LineAV5Config, executed_schedule, make_train


def checkpoint_sources(run, summary, scope):
    """Validate the complete curve before loading a single weight file."""
    if scope == "final":
        return [dict(index=-1, executed_steps=summary.get("executed_steps"), path="params.msgpack")]
    path = run / "checkpoints.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: full-curve evaluation requires saved checkpoint weights; final weights are insufficient")
    manifest = json.loads(path.read_text())
    entries = manifest["checkpoints"]
    cfg = LineAV5Config(**summary["config"])
    expected = summary.get("checkpoint_steps", executed_schedule(cfg)["checkpoint_steps"])
    if [e["executed_steps"] for e in entries] != expected or [e["index"] for e in entries] != list(range(cfg.n_evals)):
        raise ValueError(f"{path}: incomplete or misordered checkpoint curve")
    if manifest.get("config") != summary["config"] or manifest.get("seed0") != summary.get("seed0"):
        raise ValueError(f"{path}: checkpoint provenance differs from summary")
    missing = []
    for field in ("code_sha", "n_seeds"):
        a, b = manifest.get(field), summary.get(field)
        if a is not None and b is not None and a != b:
            raise ValueError(f"{path}: checkpoint {field} differs from summary")
        missing.extend(f"{owner}.{field}" for owner, value in (("manifest", a), ("summary", b)) if value is None)
    for entry in entries:
        target = (run / entry["path"]).resolve()
        if not target.is_relative_to(run.resolve()) or not target.is_file():
            raise FileNotFoundError(f"Missing or invalid checkpoint: {target}")
    return [dict(entry, missing_provenance=missing) for entry in entries]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="new output directory; never overwrites")
    ap.add_argument("--eval-seed", type=int, required=True, help="common seed for every weight family")
    ap.add_argument("--scope", choices=("final", "curve"), default="final")
    ap.add_argument("--temperatures", default="train,0.407", help="comma-separated train or positive fixed temperatures")
    ap.add_argument("--eval-pricing", choices=("train", "on", "off"), default="train")
    ap.add_argument("--mortality", default="death,health_floor")
    ap.add_argument("--eval-conds", default="1,1")
    ap.add_argument("--retrieval-eval-mode", choices=("train", "fixed", "static", "empty", "codebook"), default="train",
                    help="no-update intervention on dynamic retrieval checkpoints")
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-cap", type=int, default=500)
    ap.add_argument("--max-param-mb", type=float, default=256.0)
    args = ap.parse_args()
    evaluator_sha = code_sha()
    evaluator_script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.eval_seed < 0 or min(args.eval_envs, args.eval_cap) < 1 or args.max_param_mb <= 0:
        ap.error("explicit nonnegative eval-seed and positive evaluation bounds are required")
    if args.eval_envs > 256 or args.eval_cap > 10000:
        ap.error("bounded evaluator supports at most 256 lives and 10000 steps")
    temperatures = [-1.0 if x == "train" else float(x) for x in args.temperatures.split(",")]
    if any(not np.isfinite(x) or (x != -1 and x <= 0) for x in temperatures):
        ap.error("temperatures must be train or positive finite values")
    mortalities = args.mortality.split(",")
    if any(x not in ("death", "health_floor", "train") for x in mortalities):
        ap.error("mortality must contain death, health_floor, or train")
    sources = []
    for name in args.runs:
        run = Path(name).resolve()
        summary_path = run / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing source summary: {summary_path}")
        summary = json.loads(summary_path.read_text())
        entries = checkpoint_sources(run, summary, args.scope)
        for entry in entries:
            p = run / entry["path"]
            if not p.is_file():
                raise FileNotFoundError(f"Missing saved weights: {p}")
            if p.stat().st_size > args.max_param_mb * 1024 ** 2:
                raise ValueError(f"{p}: exceeds max-param-mb")
        sources.append((run, summary, entries))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    for ri, (run, summary, entries) in enumerate(sources):
        base = LineAV5Config(**summary["config"])
        for mortality in mortalities:
            for ti, temperature in enumerate(temperatures):
                cfg = replace(base, eval_seed=args.eval_seed, eval_pricing=args.eval_pricing,
                              eval_temperature=temperature, eval_mortality=mortality,
                              eval_conds=args.eval_conds, eval_envs=args.eval_envs, eval_cap=args.eval_cap,
                              save_checkpoints=False, retrieval_eval_mode=args.retrieval_eval_mode)
                evaluate = jax.jit(make_train(cfg, evaluation_only=True))
                rows, weight_sources = [], []
                for entry in entries:
                    path = run / entry["path"]
                    raw = path.read_bytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    params = serialization.msgpack_restore(raw)
                    del raw
                    n = int(summary["n_seeds"])
                    if any(x.shape[0] != n for x in jax.tree.leaves(params)):
                        raise ValueError(f"{path}: parameter seed dimension disagrees with summary")
                    index = entry["index"] if entry["index"] >= 0 else base.n_evals - 1
                    key = jax.random.fold_in(jax.random.PRNGKey(args.eval_seed), index)
                    seed_rows = []
                    for seed in range(n):
                        one = jax.tree.map(lambda x: x[seed], params)
                        seed_rows.append(jax.tree.map(np.asarray, jax.block_until_ready(evaluate(one, key))))
                    rows.append(jax.tree.map(lambda *xs: np.stack(xs), *seed_rows))
                    weight_sources.append(dict(**entry, sha256=digest))
                    del params
                evs = jax.tree.map(lambda *xs: np.stack(xs, axis=1), *rows)
                scores = crafter_score(evs["rates"])
                result = dict(scope="full_curve" if args.scope == "curve" else "final_checkpoint",
                              source_run=str(run), source_code_sha=summary.get("code_sha"), evaluator_code_sha=evaluator_sha,
                              evaluator_script_sha256=evaluator_script_sha,
                              ending_evaluator_code_sha=code_sha(), source_changed_during_evaluation=code_sha() != evaluator_sha,
                              source_config=summary["config"], evaluation_config=asdict(cfg), seed0=summary.get("seed0"),
                              n_seeds=summary["n_seeds"], common_eval_seed=args.eval_seed,
                              checkpoint_sources=weight_sources, score_per_seed_checkpoint_condition=scores.tolist(),
                              reward_pct_per_seed_checkpoint_condition=reward_percent(evs["rates"]).tolist(),
                              no_learning=True, uncertainty_unit="training_seed")
                if args.scope == "curve":
                    result["auc_per_seed_condition"] = scores.mean(1).tolist()
                stem = f"run{ri}_{mortality}_temperature{ti}"
                with (out / f"{stem}.json").open("x") as f:
                    json.dump(result, f, indent=1, allow_nan=False)
                np.savez_compressed(out / f"{stem}.npz", **evs)
                del rows, evs


if __name__ == "__main__":
    main()

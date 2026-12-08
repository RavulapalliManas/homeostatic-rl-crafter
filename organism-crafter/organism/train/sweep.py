"""Stage 1 tuning sweep for the PPO + GRU baseline (standard track).

Runs every config in the grid on tuning seeds (seed0 = 1000, never used for reported results), one config at a
time, and writes results/stage1/sweep/<name>/summary.json plus a combined table. Skips configs already done,
so the sweep can resume after a stop.

Memory: one config at a time; per seed about 25 MB of rollout buffer plus params. GPU memory well under 10 GB.
"""
import argparse
import itertools
import json
import os
import time
from dataclasses import asdict, replace

import jax
import numpy as np

from organism.envs.craftax_wrappers import OrganismConfig
from organism.train.ppo import PPOConfig, make_train, summarize

GRID = dict(
    lr=[1e-4, 3e-4, 1e-3],
    ent_coef=[0.003, 0.01, 0.03],
    gae_lambda=[0.8, 0.95],
    envs_steps=[(48, 96), (128, 64)],
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/stage1/sweep")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for lr, ent, lam, (ne, ns) in itertools.product(*GRID.values()):
        name = f"lr{lr:g}_ent{ent:g}_lam{lam:g}_e{ne}x{ns}"
        d = f"{args.out}/{name}"
        if os.path.exists(f"{d}/summary.json"):
            rows.append(json.load(open(f"{d}/summary.json")) | {"name": name})
            continue
        os.makedirs(d, exist_ok=True)
        cfg = replace(PPOConfig(), lr=lr, ent_coef=ent, gae_lambda=lam, n_envs=ne, n_steps=ns)
        train, n_updates = make_train(cfg, OrganismConfig(track="standard"))
        rngs = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
        t0 = time.time()
        logs = jax.tree.map(np.asarray, jax.block_until_ready(jax.jit(jax.vmap(train))(rngs)))
        s = summarize(logs, cfg)
        s.update(config=asdict(cfg), seed0=args.seed0, n_updates=n_updates, wall_s=time.time() - t0)
        json.dump(s, open(f"{d}/summary.json", "w"), indent=1)
        rows.append(s | {"name": name})
        print(f"{name}: score {s['score_mean']:.2f} +- {s['score_std']:.2f}, reward% {s['reward_pct_mean']:.1f}, {s['wall_s']:.0f} s", flush=True)
    rows.sort(key=lambda r: -r["score_mean"])
    json.dump([{k: r[k] for k in ("name", "score_mean", "score_std", "reward_pct_mean", "score_per_seed")} for r in rows],
              open(f"{args.out}/table.json", "w"), indent=1)
    print("DONE", rows[0]["name"], rows[0]["score_mean"], flush=True)


if __name__ == "__main__":
    main()

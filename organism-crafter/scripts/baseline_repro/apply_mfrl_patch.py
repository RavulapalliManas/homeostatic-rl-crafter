"""Patch the ITC repository (pinned commit) so that it can run the model-free agent of Dedieu et al. 2025.

Target: github.com/snu-mllab/Identifiable-Token-Correspondence, commit
4dfa22a770bfca8871ca77144c98adf8d372b79e, folder crafter_and_craftax/.

The patch adds two things and changes no default behaviour:
  1. ac_config.anneal_lr (default False). Dedieu Table 3 lists "Learning rate annealing (MFRL): True (linear
     schedule)". The ITC code has a constant learning rate, which is the Dedieu model-based setting.
     The schedule follows purejaxrl ppo.py, the code Dedieu et al. name as their base (Appendix A.1.2):
     lr * (1 - (count // (minibatches * epochs)) / n_rollouts).
  2. metrics_jsonl (default None). One JSON line for each rollout that ends an episode, plus a final
     "finished" line. The ITC code logs these values to Weights & Biases only; this run disables that service.

Every replacement must match exactly once. A different upstream commit makes this script fail, not guess.
Memory: reads two source files of about 60 kB. No JAX import.

Usage: python apply_mfrl_patch.py /path/to/Identifiable-Token-Correspondence/crafter_and_craftax
"""
import ast
import sys
from pathlib import Path


def replace_once(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"patch '{label}': expected exactly 1 match, found {n}. Wrong commit?")
    return text.replace(old, new)


def main(root):
    root = Path(root)

    cfg_path = root / "configs.py"
    cfg = cfg_path.read_text()
    cfg = replace_once(
        cfg,
        "    learning_rate: float = 0.00045\n",
        "    learning_rate: float = 0.00045\n    anneal_lr: bool = False\n",
        "config anneal_lr")
    cfg = replace_once(
        cfg,
        "    burn_in_horizon: int = 5\n",
        "    burn_in_horizon: int = 5\n\n    metrics_jsonl: Optional[str] = None\n",
        "config metrics_jsonl")

    tr_path = root / "train.py"
    tr = tr_path.read_text()
    tr = replace_once(tr, "import functools\n", "import functools\nimport json\n", "import json")
    tr = replace_once(
        tr,
        "        tx = optax.chain(\n"
        "            optax.clip_by_global_norm(cfg.max_grad_norm),\n"
        "            optax.adam(learning_rate=cfg.ac_config.learning_rate, eps=1e-5),\n"
        "        )\n"
        "        policy_train_state = nnx.Optimizer(agent, tx)\n",
        "        policy_lr = cfg.ac_config.learning_rate\n"
        "        if cfg.ac_config.anneal_lr:\n"
        "            _step_size = cfg.batch_size * cfg.rollout_horizon\n"
        "            _n_rollouts = len(range(_step_size, cfg.total_env_interactions, _step_size))\n"
        "            _per_rollout = cfg.ac_config.num_real_epochs * cfg.ac_config.num_real_minibatches\n"
        "            _base_lr = cfg.ac_config.learning_rate\n"
        "            policy_lr = lambda count: _base_lr * (1.0 - (count // _per_rollout) / _n_rollouts)\n"
        "        tx = optax.chain(\n"
        "            optax.clip_by_global_norm(cfg.max_grad_norm),\n"
        "            optax.adam(learning_rate=policy_lr, eps=1e-5),\n"
        "        )\n"
        "        policy_train_state = nnx.Optimizer(agent, tx)\n",
        "linear lr schedule")
    tr = replace_once(
        tr,
        "            acc_score = jnp.exp(jnp.mean(jnp.log(1 + self.success_rates * 100.0))) - 1.0\n",
        "            acc_score = jnp.exp(jnp.mean(jnp.log(1 + self.success_rates * 100.0))) - 1.0\n"
        "\n"
        "            if cfg.metrics_jsonl is not None:\n"
        "                with open(cfg.metrics_jsonl, \"a\") as _f:\n"
        "                    _f.write(json.dumps({\n"
        "                        \"step\": int(step),\n"
        "                        \"n_episodes\": int(num_episode_ends),\n"
        "                        \"return_sum\": float(avg_episode_returns * num_episode_ends),\n"
        "                        \"ach_counts\": [float(x) for x in (avg_episode_achievements * num_episode_ends)],\n"
        "                    }) + \"\\n\")\n",
        "jsonl rollout line")
    tr = replace_once(
        tr,
        "    trainer.train()\n",
        "    trainer.train()\n"
        "\n"
        "    if cfg.metrics_jsonl is not None:\n"
        "        _step_size = cfg.batch_size * cfg.rollout_horizon\n"
        "        with open(cfg.metrics_jsonl, \"a\") as _f:\n"
        "            _f.write(json.dumps({\n"
        "                \"event\": \"finished\",\n"
        "                \"env_steps\": _step_size * len(range(_step_size, cfg.total_env_interactions, _step_size)),\n"
        "            }) + \"\\n\")\n",
        "jsonl finished line")

    for name, text in (("configs.py", cfg), ("train.py", tr)):
        ast.parse(text, filename=name)      # syntax check only; nothing is imported or executed
    cfg_path.write_text(cfg)
    tr_path.write_text(tr)
    print("patched configs.py and train.py (5 replacements, syntax check passed)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

"""Second patch of the ITC repository: a drive-reduction reward and a body log. Apply it after apply_mfrl_patch.py.

Target: github.com/snu-mllab/Identifiable-Token-Correspondence, commit
4dfa22a770bfca8871ca77144c98adf8d372b79e, folder crafter_and_craftax/, with ../baseline_repro/apply_mfrl_patch.py
already applied.

The patch adds four configuration fields and changes no default behaviour:
  drive_mode    "plain" (default), "own" or "yoked". drive_reward.py defines the three modes.
  drive_weight  0.0 (default). The weight of the added term.
  body_jsonl    None (default). A file that receives one JSON line for each rollout: the step count and the sums
                of drive_reward.rollout_stats. The line is written for every rollout. The metrics file of the first
                patch has a line only for a rollout in which a life ends, and its lines do not change.
  life_log      False (default). True adds the life log of drive_reward.install_life_log to the environment:
                what takes health on each step and what ends each life. The body line gains the sums of
                drive_reward.life_stats. The log changes no state, reward, key or observation.
With the defaults, the training reward is the game reward, as in the reproduction run of 8 Dec 2026.
The "finished" line of the metrics file gains drive_mode, drive_weight, life_log and n_devices. n_devices is the number of
devices that JAX sees. With more than one device the ITC code takes its multi-GPU path (train.py, self.multi_gpu),
which the reproduction run did not use.

The patch copies drive_reward.py beside train.py. train.py runs from that folder, so the import works.
Every replacement must match exactly once. A different source makes this script fail, not guess.
Memory: reads two source files of about 60 kB. No JAX import.

Usage: python apply_drive_patch.py /path/to/Identifiable-Token-Correspondence/crafter_and_craftax
"""
import ast
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace_once(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"patch '{label}': expected exactly 1 match, found {n}. Is the first patch applied?")
    return text.replace(old, new)


def main(root):
    root = Path(root)

    cfg_path = root / "configs.py"
    cfg = cfg_path.read_text()
    cfg = replace_once(
        cfg,
        "    metrics_jsonl: Optional[str] = None\n",
        "    metrics_jsonl: Optional[str] = None\n"
        "    body_jsonl: Optional[str] = None\n"
        "    drive_mode: str = \"plain\"\n"
        "    drive_weight: float = 0.0\n"
        "    life_log: bool = False\n",
        "config drive fields")

    tr_path = root / "train.py"
    tr = tr_path.read_text()
    tr = replace_once(tr, "import json\nimport resource\n", "import json\nimport resource\n\nimport drive_reward\n",
                      "import")
    tr = replace_once(
        tr,
        "                \"Craftax-Classic-Pixels-v1\", auto_reset=True\n"
        "            )\n",
        "                \"Craftax-Classic-Pixels-v1\", auto_reset=True\n"
        "            )\n"
        "            if cfg.life_log:\n"
        "                drive_reward.install_life_log(env)\n",
        "life log on the environment")
    tr = replace_once(
        tr,
        "    def build_rollout(self, env, env_params):\n",
        "    def build_rollout(self, env, env_params):\n"
        "        _drive_mode, _drive_weight = self.cfg.drive_mode, float(self.cfg.drive_weight)\n"
        "        drive_reward.check_arm(_drive_mode, _drive_weight)\n"
        "\n",
        "arm check")
    tr = replace_once(
        tr,
        "                next_obs, env_state, reward, done, info = env.step(\n"
        "                    step_rng, env_state, action, env_params\n"
        "                )\n",
        "                _body_before = drive_reward.body_of(env_state)\n"
        "                next_obs, env_state, reward, done, info = env.step(\n"
        "                    step_rng, env_state, action, env_params\n"
        "                )\n"
        "                reward, info = drive_reward.apply(\n"
        "                    reward, done, info, _body_before, drive_reward.body_of(env_state),\n"
        "                    _drive_mode, _drive_weight,\n"
        "                )\n",
        "reward in the environment step")
    tr = replace_once(
        tr,
        "        if info[\"returned_episode\"].any():\n",
        "        if cfg.body_jsonl is not None:\n"
        "            with open(cfg.body_jsonl, \"a\") as _f:\n"
        "                _f.write(json.dumps({\"step\": int(step), **drive_reward.rollout_stats(info)}) + \"\\n\")\n"
        "\n"
        "        if info[\"returned_episode\"].any():\n",
        "body line for every rollout")
    tr = replace_once(
        tr,
        "                \"event\": \"finished\",\n",
        "                \"event\": \"finished\",\n"
        "                \"drive_mode\": cfg.drive_mode,\n"
        "                \"drive_weight\": float(cfg.drive_weight),\n"
        "                \"life_log\": bool(cfg.life_log),\n"
        "                \"n_devices\": len(jax.devices()),\n",
        "jsonl finished line")

    for name, text in (("configs.py", cfg), ("train.py", tr)):
        ast.parse(text, filename=name)      # syntax check only; nothing is imported or executed
    cfg_path.write_text(cfg)
    tr_path.write_text(tr)
    shutil.copyfile(HERE / "drive_reward.py", root / "drive_reward.py")
    print("patched configs.py and train.py (7 replacements, syntax check passed); copied drive_reward.py")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

"""Inspect the pinned ITC contract and execute one terminal-scoring counterexample.

Run on cpu-angad, never training. The fake environment has one terminal-only
achievement. The upstream logger must retain it to satisfy the known answer.
Peak allocation is below 10 MB of test arrays, excluding Python/JAX import costs.
An executed audit can return a failed scientific gate; it does not reproduce ITC.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


PIN = "4dfa22a770bfca8871ca77144c98adf8d372b79e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="official cloned ITC repository")
    parser.add_argument("--out", type=Path, required=True, help="new JSON audit output")
    args = parser.parse_args()
    source = args.source.resolve()
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        parser.error("source revision differs from the audited pin")
    project = source / "crafter_and_craftax"
    owners = [project / name for name in ("env/wrapper.py", "configs.py", "train.py", "requirements.txt",
                                          "nets/agent.py", "config/itc.yaml")]
    hashes = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in owners}
    requirements = (project / "requirements.txt").read_text().splitlines()
    versions = [line for line in requirements if line.startswith(("craftax==", "jax==", "jaxlib==", "flax=="))]
    configs = ast.parse((project / "configs.py").read_text())
    train_class = next(node for node in configs.body if isinstance(node, ast.ClassDef) and node.name == "TrainConfig")
    wanted = {"total_env_interactions", "batch_size", "rollout_horizon", "wm_rollout_horizon", "burn_in_horizon"}
    defaults = {node.target.id: ast.literal_eval(node.value) for node in train_class.body
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted}

    import jax
    import jax.numpy as jnp
    from flax import struct

    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("pinned_itc_wrapper", project / "env/wrapper.py")
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)

    @struct.dataclass
    class State:
        achievements: object

    class TerminalAchievementEnv:
        def reset(self, key, params=None):
            return jnp.zeros(1), State(jnp.zeros(1, bool))

        def step(self, key, state, action, params=None):
            return jnp.ones(1), State(jnp.ones(1, bool)), jnp.float32(1), jnp.bool_(True), {}

    logger = wrapper.LogWrapper(TerminalAchievementEnv())
    _, initial = logger.reset(jax.random.PRNGKey(0))
    _, final, reward, done, info = logger.step(jax.random.PRNGKey(1), initial, 0)
    observed = bool(info["returned_episode_achievements"][0])
    result = dict(source_commit=commit, source_hashes=hashes, pinned_dependencies=versions,
                  audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  analysis_jax=jax.__version__, defaults=defaults,
                  sample_sequence_length=max(defaults["wm_rollout_horizon"] + 1, defaults["burn_in_horizon"]),
                  terminal_case=dict(input="one achievement first occurs on the terminal transition",
                                     expected=True, logged=observed, done=bool(done), reward=float(reward),
                                     final_native_achievement=bool(final.env_state.achievements[0]),
                                     passes=observed),
                  interpretation="Known-answer logger gate only; no training or benchmark reproduction executed.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["terminal_case"]))
    print("Replay sample length:", result["sample_sequence_length"])
    if not observed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Frozen corrected-ITC evaluation; dry-run CLI, with no optimizer or world model.

World seeds 10000..10099 and a 1000-transition first-life cap are fixed before
training outcomes. Each condition restores the same checkpoint in a fresh CLI
process. Episode-specific environment and action PRNG streams match conditions.
The horizon achievement score is secondary, not ITC's training cumulative score.
Worlds are paired observations within a training seed, not training replications.

Only the first declared episode retains full uint8 frames: at most
1001*63*63*3 = 11,918,907 bytes. Other episodes retain compact transition rows
and SHA256 observation hashes. Raw live memory and journal each cap at 64 MiB.
The default artifact cap is 64 MiB; parameter inputs cap at 250 MiB. Encoding a
single compressed artifact adds one bounded in-memory byte buffer. Official
Agent construction is GPU-only; tests inject tiny policies and environments.

Restoration follows public Flax 0.10.4 serialization and NNX State APIs. Explicit
tree/shape/dtype checks precede replacement because those APIs permit partial
state replacement and do not validate all array shapes automatically.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx, serialization

from organism.eval.crafter_metrics import crafter_score, success_rates
from organism.models.event_replay import EventReplayJournal
from organism.models.itc_mantle import ITC_PIN
from organism.train.itc_mantle import (_decision_memory, _infer, _pixels,
                                       collect_real, init_collector)

WORLD_SEEDS = tuple(range(10000, 10100))
HORIZON = 1000
MODES = ("b0", "attention", "static", "dynamic")
CONDITIONS = ("normal", "empty", "zero_control")


def _check_tree(expected, actual, path="parameters"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"checkpoint keys differ at {path}")
        for key in expected:
            _check_tree(expected[key], actual[key], path + "/" + str(key))
        return
    want, got = np.asarray(expected), np.asarray(actual)
    if want.shape != got.shape or want.dtype != got.dtype:
        raise ValueError(f"checkpoint shape or dtype differs at {path}")
    if not np.issubdtype(got.dtype, np.number) or not np.isfinite(got).all():
        raise ValueError(f"checkpoint is nonfinite or nonnumeric at {path}")


def restore_parameters(agent, checkpoint, *, max_bytes=250 * 1024 ** 2, expected_sha256=None):
    """Validate the complete target before changing any NNX parameter."""
    path = Path(checkpoint)
    if not 0 < path.stat().st_size <= max_bytes:
        raise ValueError("policy checkpoint exceeds its input byte cap or is empty")
    payload = path.read_bytes()
    identity = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and identity != expected_sha256:
        raise ValueError("checkpoint changed after provenance validation")
    state = nnx.state(agent, nnx.Param)
    template = state.to_pure_dict()
    raw = serialization.msgpack_restore(payload)
    _check_tree(serialization.to_state_dict(template), raw)
    restored = serialization.from_state_dict(template, raw)
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, restored))
    nnx.update(agent, state)
    return dict(sha256=identity, bytes=len(payload),
                parameter_count=sum(x.size for x in jax.tree.leaves(template)),
                format="Flax target-template state dictionary and NNX parameter update")


def parameter_digest(agent):
    """Stream parameter leaves; never assemble a second complete host policy."""
    digest = hashlib.sha256()
    for path, variable in nnx.state(agent, nnx.Param).flat_state():
        array = np.asarray(variable.value)
        digest.update(repr((path, array.shape, array.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(array)))
    return digest.hexdigest()


def apply_condition(agent, mode, condition):
    if mode not in MODES or condition not in CONDITIONS:
        raise ValueError("unknown mode or evaluation condition")
    if condition != "zero_control":
        return
    if mode not in ("static", "dynamic"):
        raise ValueError("zero_control applies only to static and dynamic readers")
    output = agent.branch.reader.control_out
    state = nnx.state(output, nnx.Param)
    state.replace_by_pure_dict(jax.tree.map(jnp.zeros_like, state.to_pure_dict()))
    nnx.update(output, state)


class _FinalAchievements:
    """Route explicit final-state diagnostics to the collector's compact column."""
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, key, state, action, params):
        obs, native, reward, done, info = self.env.step(key, state, action, params)
        if "final_achievements" not in info or "truncated" not in info:
            raise ValueError("evaluation needs explicit final achievements and boundary classification")
        return obs, native, reward, done, dict(info, returned_episode_achievements=info["final_achievements"])


class _Artifacts:
    def __init__(self, out, maximum):
        if type(maximum) is not int or maximum < 1:
            raise ValueError("artifact cap must be a positive integer")
        self.out, self.maximum, self.sizes, self.hashes = Path(out), maximum, {}, {}

    def write(self, name, payload):
        size = len(payload)
        if sum(self.sizes.values()) - self.sizes.get(name, 0) + size > self.maximum:
            raise MemoryError("evaluation artifact byte cap would be exceeded")
        temporary = self.out / (name + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(payload)
        temporary.replace(self.out / name)
        self.sizes[name] = size
        self.hashes[name] = hashlib.sha256(payload).hexdigest()

    def json(self, name, data):
        self.write(name, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())

    def npz(self, name, **arrays):
        encoded = io.BytesIO()
        np.savez_compressed(encoded, **arrays)
        self.write(name, encoded.getbuffer())


def _observation_hash(obs):
    return hashlib.sha256(_pixels(obs).tobytes()).hexdigest()


def evaluate(agent, env, params, out, *, mode, condition="normal", seeds=WORLD_SEEDS,
             max_steps=HORIZON, capacity=256, byte_cap=64 * 1024 ** 2,
             max_artifact_bytes=64 * 1024 ** 2, policy=None, test_backend=False,
             provenance=None):
    """Evaluate each world's first life; no optimization, target fitting, or tuning.

    Noncanonical seeds/horizons require the explicit tiny-test seam. A new agent
    must be restored for each condition; zero_control mutates only control_out.
    The action sampler and environment keys come from the reused collector.
    """
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 100
            or any(type(s) is not int or not 0 <= s < 2 ** 31 for s in seeds)
            or type(max_steps) is not int or not 1 <= max_steps <= HORIZON
            or type(capacity) is not int or not 2 <= capacity <= 256
            or type(byte_cap) is not int or not 1 <= byte_cap <= 64 * 1024 ** 2):
        raise ValueError("evaluation seeds, horizon, slots or archive cap exceed bounds")
    if not test_backend and (seeds != WORLD_SEEDS or max_steps != HORIZON):
        raise ValueError("actual evaluation must retain the predeclared worlds and horizon")
    apply_condition(agent, mode, condition)
    before = parameter_digest(agent)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    artifacts, summaries = _Artifacts(out, max_artifact_bytes), []
    plan = dict(purpose="frozen_checkpoint_evaluation", mode=mode, condition=condition,
        world_seeds=list(seeds), horizon=max_steps, first_full_frame_episode=seeds[0],
        action_selection="categorical sample with episode-specific shared PRNG",
        outer_replication_unit="independently trained seed", test_backend=test_backend,
        official_training_cumulative_score=False, optimizer_updates=0, provenance=provenance)
    artifacts.json("config.json", plan)
    env = _FinalAchievements(env)
    columns, frames, episode_saved = None, None, True
    try:
        for episode, seed in enumerate(seeds):
            episode_saved = False
            columns, frames = None, None
            journal = EventReplayJournal(max_archive_bytes=byte_cap)
            state = init_collector(agent, env, params, seed=seed, capacity=capacity,
                                   max_archive_bytes=byte_cap)
            columns = {k: [] for k in ("actions", "rewards", "values", "done", "truncated", "resets",
                "achievements", "life_steps", "decision_observation_hash", "final_observation_hash")}
            frames = [_pixels(state["obs"][0])] if episode == 0 else None

            def bank_builder(journal, state):
                bank = _decision_memory(journal, state)
                if condition == "empty":
                    bank = dict(bank, valid=jnp.zeros_like(bank["valid"]))
                return bank

            for t in range(max_steps):
                raw = collect_real(agent, env, params, journal, state, steps=1,
                    memory_enabled=mode != "b0", policy=policy, memory_builder=bank_builder)
                achievements = np.asarray(raw["episode_achievements"])[0, 0]
                if (not np.isin(achievements, [0, 1]).all()
                        or int(raw["steps"][0, 0]) != t or not np.isfinite(raw["rewards"]).all()
                        or bool(raw["truncated"][0, 0]) and not bool(raw["done"][0, 0])):
                    raise ValueError("evaluation transition contains invalid achievements, reward or life anchor")
                for key in ("actions", "rewards", "values", "done", "truncated", "resets"):
                    columns[key].append(raw[key][0, 0])
                columns["achievements"].append(achievements.astype(bool))
                columns["life_steps"].append(t)
                columns["decision_observation_hash"].append(_observation_hash(raw["obs"][0, 0]))
                columns["final_observation_hash"].append(_observation_hash(raw["final_obs"][0, 0]))
                if frames is not None:
                    frames.append(_pixels(raw["final_obs"][0, 0]))
                if raw["done"][0, 0]:
                    break
            arrays = {k: np.asarray(v) for k, v in columns.items()}
            boundary, truncated = bool(arrays["done"][-1]), bool(arrays["truncated"][-1])
            death = boundary and not truncated
            reason = "death" if death else ("environment_time_limit" if boundary else "administrative_cap")
            arrays["terminated"] = arrays["done"] & ~arrays["truncated"]
            artifacts.npz(f"episode_{seed}.npz", **arrays)
            if frames is not None:
                artifacts.npz("first_episode_frames.npz", frames=np.stack(frames))
            summaries.append(dict(world_seed=seed, length=len(arrays["actions"]),
                episode_return=float(arrays["rewards"].sum()), death=death, censored=not death,
                end_reason=reason, achievements=arrays["achievements"][-1].astype(int).tolist()))
            artifacts.json("episodes.json", summaries)
            episode_saved = True
            # No later world keeps the previous world's raw archive or journal.
            del state, journal, frames, arrays, raw
        if parameter_digest(agent) != before:
            raise RuntimeError("frozen evaluation changed policy parameters")
        achievement_rows = np.asarray([r["achievements"] for r in summaries])
        early_censoring = any(r["end_reason"] == "environment_time_limit" and r["length"] < max_steps
                              for r in summaries)
        summary = dict(plan, stage="complete", episodes=len(summaries),
            deaths=sum(r["death"] for r in summaries), censored=sum(r["censored"] for r in summaries),
            mean_capped_life_length=float(np.mean([r["length"] for r in summaries])),
            horizon_success_rates_percent=success_rates(achievement_rows).tolist(),
            horizon_achievement_score=float(crafter_score(success_rates(achievement_rows))),
            mean_return=float(np.mean([r["episode_return"] for r in summaries])),
            fixed_parameter_sha256=before,
            survival_readout="mean observed capped first-life length",
            restricted_mean_survival_identified=not early_censoring,
            early_native_censoring=early_censoring,
            artifacts={name: dict(bytes=size, sha256=artifacts.hashes[name]) for name, size in artifacts.sizes.items()})
        artifacts.json("summary.json", summary)
        return summary
    except BaseException as error:
        failure = dict(stage="failed", error_type=type(error).__name__, error=str(error), completed_episodes=len(summaries))
        if not episode_saved and columns is not None and columns["actions"]:
            failure.update(partial_world_seed=seed, saved_transition_rows=len(columns["actions"]),
                           failing_collector_call_may_have_an_unsaved_transition=True)
            try:
                artifacts.npz(f"episode_{seed}_partial.npz", **{k: np.asarray(v) for k, v in columns.items()})
                if frames is not None:
                    artifacts.npz("first_episode_frames_partial.npz", frames=np.stack(frames))
                failure["partial_artifacts_saved"] = True
            except (MemoryError, OSError):
                failure["partial_artifacts_saved"] = False
        try:
            artifacts.json("failure.json", failure)
        except MemoryError:
            pass
        raise


def validate_config(specification):
    cfg = specification["resolved_config"]
    env = cfg["env_config"]
    if (specification["mode"] not in MODES or specification.get("source_revision") != ITC_PIN
            or env != dict(env_type="craftax", env_name="Craftax-Classic-Pixels-v1")
            or type(cfg["seed"]) is not int or cfg["seed"] != specification["seed"]):
        raise ValueError("checkpoint configuration differs from the corrected ITC contract")
    memory = specification["memory"]
    if not 2 <= memory["slots"] <= 256 or not 1 <= memory["live_archive_mib_per_stream"] <= 64:
        raise ValueError("saved memory bounds exceed the evaluator contract")
    return cfg


def validate_checkpoint(config, checkpoint, specification, config_bytes=None):
    """Bind canonical continuing snapshots before any full policy allocation.

    Older integration weights lack this provenance and are unsupported by the
    CLI. The general restore helper remains available for tiny API calibration.
    """
    config, checkpoint = Path(config).resolve(), Path(checkpoint).resolve()
    cycle = re.fullmatch(r"cycle_([0-9]{6})", checkpoint.parent.name)
    if (config.name != "config.json" or checkpoint.name != "policy.flax" or cycle is None
            or checkpoint.parent.parent != config.parent):
        raise ValueError("evaluation CLI requires a canonical continuing config.json and cycle_XXXXXX/policy.flax")
    content = config.read_bytes() if config_bytes is None else config_bytes
    config_hash = hashlib.sha256(content).hexdigest()
    metadata_path = checkpoint.parent / "parameters.json"
    if not metadata_path.is_file() or metadata_path.stat().st_size > 1024 ** 2:
        raise ValueError("continuing snapshot requires bounded parameters.json provenance; older gate weights are unsupported")
    metadata = json.loads(metadata_path.read_text())
    provenance, policy = metadata.get("provenance", {}), metadata.get("policy", {})
    cfg = validate_config(specification)
    expected_step = (int(cycle[1]) + 1) * cfg["batch_size"] * cfg["rollout_horizon"]
    if (provenance.get("run_config_sha256") != config_hash or provenance.get("mode") != specification["mode"]
            or provenance.get("seed") != cfg["seed"] or provenance.get("environment_steps") != expected_step):
        raise ValueError("snapshot provenance differs from its run config, mode, seed or cycle")
    size = checkpoint.stat().st_size
    if not 0 < size <= 250 * 1024 ** 2 or policy.get("bytes") != size:
        raise ValueError("snapshot policy size differs from its metadata or input cap")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    if policy.get("sha256") != digest.hexdigest():
        raise ValueError("snapshot policy SHA256 differs from parameters.json")
    return dict(sha256=digest.hexdigest(), bytes=size, provenance=provenance,
                run_config_sha256=config_hash)


def build_agent(source, specification):
    """Construct only the pinned Agent on GPU, with the exact saved AC settings."""
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("official frozen-policy construction requires exactly one approved GPU")
    cfg = validate_config(specification)
    for package in ("jax", "flax", "craftax"):
        if importlib.metadata.version(package) != specification["versions"][package]:
            raise ValueError(f"evaluation {package} version differs from the saved training config")
    local = Path(__file__).parents[2]
    for relative in ("organism/models/itc_mantle.py", "organism/models/mantle_branch.py",
                     "organism/models/mantle_reader.py", "organism/models/event_memory.py",
                     "organism/models/event_replay.py", "organism/envs/itc.py",
                     "organism/train/itc_mantle.py", "organism/eval/crafter_metrics.py",
                     "organism/eval/itc_mantle.py"):
        if hashlib.sha256((local / relative).read_bytes()).hexdigest() != specification["source_hashes"].get(relative):
            raise ValueError(f"evaluation runtime differs from saved source: {relative}")
    root = Path(source).resolve()
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != ITC_PIN:
        raise ValueError("upstream revision differs from the saved checkpoint")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "crafter_and_craftax"]).returncode:
        raise ValueError("pinned policy source has local modifications")
    project = root / "crafter_and_craftax"
    for name in ("configs", "nets", "nets.agent", "nets.rnn", "nets.actor_critic",
                 "nets.impala_cnn", "nets.nnt", "nets.patch_mlp"):
        module = sys.modules.get(name)
        paths = [] if module is None else list(getattr(module, "__path__", ()))
        origin = getattr(module, "__file__", None)
        if origin:
            paths.append(origin)
        if any(not Path(p).resolve().is_relative_to(project) for p in paths):
            raise RuntimeError("policy imports already belong to another source")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project))
    params = importlib.import_module("configs").ActorCriticParams(**cfg["ac_config"]["params"])
    backbone = importlib.import_module("nets.agent").Agent(num_actions=17, resize=False,
        ac_params=params, rngs=nnx.Rngs(cfg["seed"]))
    if specification["mode"] == "b0":
        return backbone
    from organism.models.itc_mantle import ITCMantleAgent
    return ITCMantleAgent(backbone, mode=specification["mode"], rngs=nnx.Rngs(cfg["seed"] + 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="normal")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    config_bytes = args.config.read_bytes()
    specification = json.loads(config_bytes)
    cfg = validate_config(specification)
    if args.condition == "zero_control" and specification["mode"] not in ("static", "dynamic"):
        parser.error("zero_control applies only to static and dynamic readers")
    plan = dict(purpose="frozen_checkpoint_evaluation", mode=specification["mode"], condition=args.condition,
        world_seeds=list(WORLD_SEEDS), horizon=HORIZON, first_full_frame_episode=WORLD_SEEDS[0],
        config=str(args.config.resolve()), checkpoint=str(args.checkpoint.resolve()),
        official_training_cumulative_score=False, optimizer_updates=0)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    ownership = validate_checkpoint(args.config, args.checkpoint, specification, config_bytes)
    agent = build_agent(args.source, specification)
    checkpoint = restore_parameters(agent, args.checkpoint, expected_sha256=ownership["sha256"])
    from organism.envs.itc import make_itc_env
    env = make_itc_env(cfg["env_config"]["env_name"])
    summary = evaluate(agent, env, env.default_params, args.out,
        mode=specification["mode"], condition=args.condition, policy=nnx.jit(_infer),
        capacity=specification["memory"]["slots"],
        byte_cap=specification["memory"]["live_archive_mib_per_stream"] * 1024 ** 2,
        provenance=dict(training_config=specification, training_config_sha256=ownership["run_config_sha256"],
            checkpoint=checkpoint, snapshot_provenance=ownership["provenance"],
            source_revision=ITC_PIN, training_seed=cfg["seed"]))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

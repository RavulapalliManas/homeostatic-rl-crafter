"""Tiny frozen-policy evaluation instruments; no optimizer or official Agent."""
import copy
import hashlib
import json
from types import SimpleNamespace

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx, serialization, struct

from organism.envs.itc import ITCEnv
from organism.eval.itc_mantle import (HORIZON, WORLD_SEEDS, _Artifacts, apply_condition,
    build_agent, evaluate, main, parameter_digest, restore_parameters, validate_checkpoint)
from organism.models.itc_mantle import ITC_PIN


class Tiny(nnx.Module):
    def __init__(self, seed):
        self.layers = [nnx.Linear(3, 2, rngs=nnx.Rngs(seed))]


def test_public_flax_restore_exact_integer_keys_and_reject_corruption_atomically(tmp_path):
    original, target = Tiny(0), Tiny(1)
    pure = nnx.state(original, nnx.Param).to_pure_dict()
    path = tmp_path / "policy.flax"
    path.write_bytes(serialization.to_bytes(pure))
    assert parameter_digest(original) != parameter_digest(target)
    result = restore_parameters(target, path)
    assert result["parameter_count"] == 8
    assert parameter_digest(original) == parameter_digest(target)
    for fault in ("shape", "extra", "missing", "dtype", "nan"):
        bad = copy.deepcopy(pure)
        if fault == "shape":
            bad["layers"][0]["kernel"] = np.zeros((2, 3), np.float32)
        elif fault == "extra":
            bad["extra"] = np.zeros(1, np.float32)
        elif fault == "missing":
            del bad["layers"][0]["bias"]
        elif fault == "dtype":
            bad["layers"][0]["kernel"] = np.zeros((3, 2), np.int32)
        else:
            bad["layers"][0]["kernel"] = np.full((3, 2), np.nan, np.float32)
        path.write_bytes(serialization.to_bytes(bad))
        before = parameter_digest(target)
        with pytest.raises(ValueError):
            restore_parameters(target, path)
        assert parameter_digest(target) == before
    with pytest.raises(ValueError, match="byte cap"):
        restore_parameters(target, path, max_bytes=1)


@struct.dataclass
class Native:
    timestep: object
    achievements: object


class NativeEnv:
    default_params = 100

    def __init__(self, death_at=100, truncated=False):
        self.death_at, self.truncated = death_at, truncated

    def reset(self, key, params):
        return jnp.zeros((63, 63, 3)), Native(jnp.int32(0), jnp.zeros(2, bool))

    def step(self, key, state, action, params):
        t = state.timestep + 1
        achievements = state.achievements | jnp.asarray([t >= 2, t >= 5])
        final = Native(t, achievements)
        return jnp.full((63, 63, 3), t / 255.), final, jnp.float32(.25), t >= self.death_at, {"truncated": jnp.bool_(self.truncated) & (t >= self.death_at)}


class StaleLogEnv(ITCEnv):
    def step(self, key, state, action, params):
        obs, state, reward, done, info = super().step(key, state, action, params)
        return obs, state, reward, done, dict(info, returned_episode_achievements=jnp.zeros(2, bool))


class RNN(nnx.Module):
    def initialize_carry(self, batch):
        return jnp.zeros((batch, 1))


class FakeAgent(nnx.Module):
    def __init__(self):
        self.rnn = RNN()
        self.scale = nnx.Param(jnp.float32(.01))
        self.seen = SimpleNamespace(rows=[])

    def __call__(self, obs, resets, hidden, memory=None):
        # A host-only fake policy records the exact causal inputs at each call.
        self.seen.rows.append((np.asarray(hidden).copy(), np.asarray(resets).copy(),
                               None if memory is None else np.asarray(memory["valid"]).copy()))
        signal = jnp.zeros(resets.shape) if memory is None else memory["valid"].sum(-1)
        value = signal + jnp.where(resets, 0., hidden[:, :1])
        logits = self.scale.value * value[..., None] * jnp.arange(17)
        return distrax.Categorical(logits=logits), value, hidden + 1


def run(tmp_path, name, *, death_at=100, mode="attention", condition="normal", seeds=(17,18), steps=6):
    agent = FakeAgent()
    summary = evaluate(agent, StaleLogEnv(NativeEnv(death_at)), 100, tmp_path/name,
        mode=mode, condition=condition, seeds=seeds, max_steps=steps, capacity=4, test_backend=True)
    return agent, summary


def test_admin_cap_uses_explicit_final_achievements_and_fresh_first_lives(tmp_path):
    agent, summary = run(tmp_path, "cap")
    assert summary["censored"] == 2 and summary["deaths"] == 0
    assert summary["mean_capped_life_length"] == 6
    assert summary["restricted_mean_survival_identified"]
    assert summary["horizon_success_rates_percent"] == [100.,100.]
    assert not summary["official_training_cumulative_score"]
    rows = json.loads((tmp_path/"cap/episodes.json").read_text())
    assert all(r["end_reason"] == "administrative_cap" for r in rows)
    first_calls = [x for x in agent.seen.rows if x[1].all()]
    assert len(first_calls) == 2
    assert all(np.all(h == 0) and not bank.any() for h, _, bank in first_calls)
    assert any(bank.any() for _,_,bank in agent.seen.rows if bank is not None)
    with np.load(tmp_path/"cap/episode_17.npz", allow_pickle=False) as data:
        assert data["achievements"].shape == (6,2)
        assert data["achievements"][-1].all()
        assert not data["done"].any()
        assert data["resets"].tolist() == [True,False,False,False,False,False]
        assert data["life_steps"].tolist() == list(range(6))
        assert len(data["decision_observation_hash"][0]) == 64
    assert not (tmp_path/"cap/second_episode_frames.npz").exists()
    with np.load(tmp_path/"cap/first_episode_frames.npz") as data:
        assert data["frames"].shape == (7,63,63,3)
        assert data["frames"].dtype == np.uint8
        assert data["frames"].nbytes <= (HORIZON+1)*63*63*3


def test_death_stops_before_reset_observation_and_keeps_terminal_achievement(tmp_path):
    _, summary = run(tmp_path, "death", death_at=2)
    assert summary["deaths"] == 2 and summary["censored"] == 0
    assert summary["mean_capped_life_length"] == 2
    assert summary["horizon_success_rates_percent"] == [100.,0.]
    with np.load(tmp_path/"death/episode_17.npz") as data:
        assert data["done"].tolist() == [False,True]
        assert data["terminated"].tolist() == [False,True]
        assert data["achievements"][-1].tolist() == [True,False]
    with np.load(tmp_path/"death/first_episode_frames.npz") as data:
        np.testing.assert_array_equal(data["frames"][-1], 2)


def test_native_time_limit_is_censored_even_when_done(tmp_path):
    summary = evaluate(FakeAgent(), ITCEnv(NativeEnv(2, truncated=True)), 100,
        tmp_path/"native_cap", mode="b0", seeds=(17,), max_steps=6, capacity=4, test_backend=True)
    assert summary["censored"] == 1 and summary["deaths"] == 0
    assert not summary["restricted_mean_survival_identified"]
    row = json.loads((tmp_path/"native_cap/episodes.json").read_text())[0]
    assert row["end_reason"] == "environment_time_limit"


def test_b0_empty_is_exact_negative_with_matched_world_and_action_keys(tmp_path):
    run(tmp_path, "normal", mode="b0", condition="normal")
    run(tmp_path, "empty", mode="b0", condition="empty")
    for seed in (17,18):
        with np.load(tmp_path/f"normal/episode_{seed}.npz") as a, np.load(tmp_path/f"empty/episode_{seed}.npz") as b:
            assert a.files == b.files
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])
    agent, _ = run(tmp_path, "memory_empty", condition="empty")
    assert all(not bank.any() for _,_,bank in agent.seen.rows if bank is not None)


def test_zero_control_changes_only_output_parameters_and_rejects_inapplicable_mode():
    agent = Tiny(7)
    agent.branch = nnx.Module()
    agent.branch.reader = nnx.Module()
    agent.branch.reader.control_out = nnx.Linear(3,4,rngs=nnx.Rngs(1))
    original = nnx.state(agent, nnx.Param).to_pure_dict()["layers"]
    output = agent.branch.reader.control_out
    apply_condition(agent, "dynamic", "zero_control")
    assert not np.asarray(output.kernel.value).any()
    assert not np.asarray(output.bias.value).any()
    jax.tree.map(np.testing.assert_array_equal, original, nnx.state(agent, nnx.Param).to_pure_dict()["layers"])
    for mode in ("b0", "attention"):
        with pytest.raises(ValueError, match="only"):
            apply_condition(agent, mode, "zero_control")


def test_artifact_budget_is_atomic_and_canonical_worlds_are_frozen(tmp_path):
    store = _Artifacts(tmp_path, 4)
    store.write("tiny", b"1234")
    with pytest.raises(MemoryError, match="byte cap"):
        store.write("other", b"x")
    assert not (tmp_path/"other").exists()
    assert (tmp_path/"tiny").read_bytes() == b"1234"
    with pytest.raises(ValueError, match="predeclared"):
        evaluate(FakeAgent(), ITCEnv(NativeEnv()), 100, tmp_path/"forbidden", mode="b0", seeds=(17,), max_steps=6)
    assert WORLD_SEEDS == tuple(range(10000,10100))


def test_failed_episode_keeps_collected_rows_and_declares_unobserved_tail(tmp_path):
    calls = 0
    def fail(agent, obs, reset, hidden, memory):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("planted inference failure")
        return agent(obs, reset, hidden, memory)
    out = tmp_path/"failed"
    with pytest.raises(RuntimeError, match="planted"):
        evaluate(FakeAgent(), ITCEnv(NativeEnv()), 100, out, mode="attention", seeds=(17,),
                 max_steps=6, capacity=4, policy=fail, test_backend=True)
    failure = json.loads((out/"failure.json").read_text())
    assert failure["saved_transition_rows"] == 2
    assert failure["partial_artifacts_saved"]
    assert failure["failing_collector_call_may_have_an_unsaved_transition"]
    with np.load(out/"episode_17_partial.npz") as rows:
        assert len(rows["actions"]) == 2
    assert not (out/"summary.json").exists()


def test_cli_dry_run_and_cpu_guard_do_not_construct_official_agent(tmp_path, capsys):
    spec = dict(mode="b0", seed=0, source_revision=ITC_PIN,
        memory=dict(slots=256, live_archive_mib_per_stream=64),
        resolved_config=dict(seed=0, env_config=dict(env_type="craftax", env_name="Craftax-Classic-Pixels-v1")))
    config = tmp_path/"config.json"
    config.write_text(json.dumps(spec))
    args = ["--config",str(config),"--checkpoint",str(tmp_path/"absent.flax"),"--source",str(tmp_path),"--out",str(tmp_path/"run")]
    main(args)
    assert '"optimizer_updates": 0' in capsys.readouterr().out
    assert not (tmp_path/"run").exists()
    with pytest.raises(RuntimeError, match="GPU"):
        build_agent(tmp_path,spec)


def test_snapshot_owner_rejects_wrong_arm_seed_config_cycle_and_older_gate(tmp_path):
    spec = dict(mode="static", seed=3, source_revision=ITC_PIN,
        memory=dict(slots=256, live_archive_mib_per_stream=64),
        resolved_config=dict(seed=3, batch_size=48, rollout_horizon=96,
            env_config=dict(env_type="craftax", env_name="Craftax-Classic-Pixels-v1")))
    config = tmp_path/"config.json"
    config.write_text(json.dumps(spec))
    directory = tmp_path/"cycle_000001"
    directory.mkdir()
    checkpoint = directory/"policy.flax"
    checkpoint.write_bytes(b"known checkpoint bytes; no model decoding for ownership test")
    metadata = dict(policy=dict(bytes=checkpoint.stat().st_size,
        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()),
        provenance=dict(run_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                        mode="static", seed=3, environment_steps=9216))
    path = directory/"parameters.json"
    path.write_text(json.dumps(metadata))
    assert validate_checkpoint(config, checkpoint, spec)["provenance"]["seed"] == 3
    for key, value in (("mode", "dynamic"), ("seed",4), ("environment_steps",4608), ("run_config_sha256","wrong")):
        bad = copy.deepcopy(metadata)
        bad["provenance"][key] = value
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="provenance"):
            validate_checkpoint(config, checkpoint, spec)
    path.write_text(json.dumps(metadata))
    checkpoint.write_bytes(b"x" * checkpoint.stat().st_size)
    with pytest.raises(ValueError, match="SHA256"):
        validate_checkpoint(config, checkpoint, spec)
    path.write_text(json.dumps(dict(policy=metadata["policy"])))
    with pytest.raises(ValueError, match="provenance"):
        validate_checkpoint(config, checkpoint, spec)
    with pytest.raises(ValueError, match="canonical"):
        validate_checkpoint(config, tmp_path/"old_gate_weights.flax", spec)

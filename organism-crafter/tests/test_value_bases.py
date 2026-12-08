"""Known-answer and tiny integration checks for actual value-basis comparators.

Run on authorized compute. Pure helper tests do not train. test_tiny_* performs
optimizer updates and must run only where training is authorized.
Tiny working data: capacity 8 x two histories x 1 x 1400 floats x 4 bytes,
plus width-8 networks and two Craftax evaluation states, under 8 MiB.
"""
import json
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organism.body.drive import achievement_pay
from organism.envs.organism_v5 import OrganismEnvV5, V5Config
from organism.train.value_bases import (INPUT_DIM, N_ACTIONS, N_FEATURES, METHODS, ActionValueNet,
    ValueBasesConfig, acquisition_schedule, action_values, append_history, gpi_action_values,
    main, make_acquire, make_evaluate, memory_bound_bytes, native_weights, observation_features,
    parse_preferences, transition_features, vector_bellman)


def tiny_config(method="reward_bases"):
    return ValueBasesConfig(method=method, total_steps=16, n_envs=2, hidden=8, history=1,
        replay_capacity=8, batch_size=2, learning_starts=4, target_period=2,
        eval_envs=2, eval_cap=3, max_memory_mb=16.)


def preferences():
    return dict(train=[dict(name="native", body=-1., death=-495., achievements=1.),
                       dict(name="needs", body=-2., death=-495., achievements=1.)],
                eval=[dict(name="held_out", body=-1.5, death=-495., achievements=1.)])


def test_exact_immediate_reward_with_repeat_and_death():
    counts = jnp.arange(22) % 4
    events = jnp.array([True, False] * 11)
    body = jnp.array([.0, .25, .5, .75, 1.])
    for dead in (False, True):
        info = dict(body=body, events=events, died=jnp.asarray(dead))
        features = transition_features(counts, info)
        expected = -jnp.sum((1 - body) ** 2) - 495 * dead + jnp.sum(events * achievement_pay(counts))
        np.testing.assert_allclose(features @ native_weights(), expected, atol=1e-5)
        assert features.shape == (28,)
        assert features[6] == 1. and features[8] < 1.  # first occurrence versus repeated event


def test_vector_bellman_uses_one_policy_and_pure_timeout_bootstrap():
    phi = jnp.zeros((2, 28)).at[:, 0].set(1.)
    next_bases = jnp.zeros((2, 3, 28)).at[:, 1, 0].set(4.).at[:, 2, 1].set(100.)
    target = vector_bellman(phi, jnp.array([False, True]), next_bases, jnp.array([1, 1]), .5)
    np.testing.assert_allclose(target[:, 0], [3., 1.])
    assert float(target[:, 1].max()) == 0.  # no componentwise maximization over different actions


def test_gpi_maximizes_policies_then_actions_and_single_policy_matches_bases():
    library = jnp.zeros((2, 1, 3, 28)).at[0, 0, 0, 0].set(2.).at[1, 0, 1, 0].set(3.)
    weights = jnp.zeros(28).at[0].set(1.)
    values = gpi_action_values(library, weights)
    assert int(values.argmax(-1)[0]) == 1
    np.testing.assert_array_equal(gpi_action_values(library[:1], weights), action_values(library[0], weights))
    reversed_goal = weights.at[0].set(-1.)
    assert int(action_values(library[0], reversed_goal).argmax(-1)[0]) != 0


def test_acquisition_cost_matches_total_not_per_policy():
    cfg = replace(tiny_config(), total_steps=64, learning_starts=16)
    one = acquisition_schedule(cfg, 1)
    library = acquisition_schedule(replace(cfg, method="sf_gpi"), 3)
    assert sum(x["environment_steps"] for x in library) == cfg.total_steps
    assert sum(x["optimizer_updates"] for x in library) == one[0]["optimizer_updates"]
    assert len(library) == 3


def test_preferences_and_memory_fail_before_allocation():
    train, evaluation = parse_preferences(preferences())
    assert len(train[0]["weights"]) == N_FEATURES and evaluation[0]["name"] == "held_out"
    leaked = preferences()
    leaked["eval"] = [dict(leaked["train"][0])]
    with pytest.raises(ValueError, match="held out"):
        parse_preferences(leaked)
    assert memory_bound_bytes(tiny_config(), INPUT_DIM, 2) < 16 * 1024 ** 2
    with pytest.raises(ValueError, match="multiples"):
        acquisition_schedule(replace(tiny_config(), total_steps=17), 1)


def test_common_observation_and_terminal_history():
    obs, state = OrganismEnvV5().reset(jax.random.PRNGKey(0))
    frame = observation_features(jax.tree.map(lambda x: x[None], obs), state.counts[None])
    assert frame.shape == (1, INPUT_DIM)
    history = jnp.ones((1, 2, INPUT_DIM)) * 3
    continued = append_history(history, frame)
    reset = append_history(history, frame, jnp.array([True]))
    assert np.all(np.asarray(continued[:, 0]) == 3) and np.all(np.asarray(reset[:, 0]) == 0)
    np.testing.assert_array_equal(continued[:, -1], reset[:, -1])


@pytest.mark.parametrize("method", METHODS)
def test_comparator_graph_shapes_without_execution(method):
    cfg = tiny_config(method)
    weights = native_weights()
    if method != "sf_gpi":
        weights = np.stack([weights, weights * .5])
    plan = acquisition_schedule(cfg, 1)[0]
    params, logs = jax.eval_shape(make_acquire(cfg, weights, plan, INPUT_DIM), jax.random.PRNGKey(0))
    assert logs["basis_sum"].shape == (plan["collect_iterations"], N_FEATURES)
    assert logs["updates"].shape == (plan["collect_iterations"],)
    assert all(np.prod(x.shape) > 0 for x in jax.tree.leaves(params))


@pytest.mark.parametrize("method", METHODS)
def test_tiny_actual_learning_and_frozen_evaluation(method):
    cfg = tiny_config(method)
    weights = native_weights()
    plan = acquisition_schedule(cfg, 1)[0]
    params, logs = jax.jit(make_acquire(cfg, weights, plan, INPUT_DIM))(jax.random.PRNGKey(0))
    assert int(logs["updates"][-1]) == plan["optimizer_updates"]
    assert bool(jnp.isfinite(logs["loss"]).all())
    assert float(logs["reward_reconstruction_max_abs"].max()) < 1e-4
    library = jax.tree.map(lambda x: x[None], params)
    evaluate = jax.jit(make_evaluate(cfg, weights * .5, 1, INPUT_DIM))
    result = evaluate(library, jax.random.PRNGKey(cfg.eval_seed))
    assert result["rates"].shape == (22,)
    assert bool(jnp.isfinite(result["goal_returns"]).all())


def test_cli_missing_preferences_fails_without_training(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["value_bases", "--preferences", str(tmp_path / "absent.json"),
                                     "--out", str(tmp_path / "new")])
    with pytest.raises(FileNotFoundError):
        main()
    assert not (tmp_path / "new").exists()


def test_tiny_cli_library_budget_and_saved_policy_restore(tmp_path, monkeypatch):
    goals = tmp_path / "goals.json"
    goals.write_text(json.dumps(preferences()))
    out, restored = tmp_path / "acquired", tmp_path / "restored"
    common = ["value_bases", "--preferences", str(goals), "--method", "sf_gpi",
              "--total-steps", "16", "--n-envs", "2", "--hidden", "8", "--history", "1",
              "--replay-capacity", "8", "--batch-size", "2", "--learning-starts", "4",
              "--target-period", "2", "--eval-envs", "2", "--eval-cap", "3", "--max-memory-mb", "16"]
    monkeypatch.setattr(sys, "argv", common + ["--out", str(out)])
    main()
    summary = json.loads((out / "seed_0" / "summary.json").read_text())
    assert summary["actual_environment_steps"] == 16
    assert summary["total_optimizer_updates"] == 6
    assert len(summary["policy_acquisition"]) == 2
    assert summary["evaluations"][0]["network_evaluations_per_action"] == 2
    monkeypatch.setattr(sys, "argv", common + ["--out", str(restored), "--evaluate-only", str(out)])
    main()
    second = json.loads((restored / "seed_0" / "summary.json").read_text())
    assert second["new_optimizer_updates"] == 0
    assert second["new_acquisition_environment_steps"] == 0
    assert second["evaluations"] == summary["evaluations"]
    # Both policies share the architecture; exchanging their files must still fail provenance.
    (out / "seed_0" / "policy_0.msgpack").write_bytes((out / "seed_0" / "policy_1.msgpack").read_bytes())
    monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / "tampered"), "--evaluate-only", str(out)])
    with pytest.raises(ValueError, match="hash differs"):
        main()

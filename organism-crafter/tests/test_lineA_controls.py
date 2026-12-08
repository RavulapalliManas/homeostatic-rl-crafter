"""Known-answer Line A controls. Run on cpu-angad; no JAX installation on the Mac.

Peak smoke memory: 2 environments x 2 rollout steps x about 1400 floats plus
a width-8 network, four evaluation steps, and two checkpoint parameter copies.
"""
import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organism.envs.organism_v5 import OrganismEnvV5, V5Config
from organism.train.ppo_v5 import LineAV5Config, compute_gae, entropy_controller_step, executed_schedule, make_train


def load_script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_config(**kwargs):
    return replace(LineAV5Config(total_steps=16, n_envs=2, n_steps=2, epochs=1, n_minibatches=1,
                                n_evals=2, eval_envs=2, eval_cap=4, hidden=8), **kwargs)


def test_exact_historical_schedule():
    schedule = executed_schedule(LineAV5Config())
    assert schedule["requested_updates"] == 217
    assert schedule["executed_steps"] == 995328
    assert schedule["checkpoint_steps"][0] == 124416


def test_entropy_controller_sign_bounds_and_zero_slope():
    cfg = small_config(pricing="off", entropy_control="constant", entropy_target=1.0)
    start = jnp.log(.01)
    up, *_ = entropy_controller_step(start, .5, .8, cfg)
    down, *_ = entropy_controller_step(start, 1.5, .8, cfg)
    assert float(up) > float(start) > float(down)
    need = replace(cfg, entropy_control="need", entropy_need_slope=0.0)
    np.testing.assert_array_equal(entropy_controller_step(start, .5, .8, cfg),
                                  entropy_controller_step(start, .5, .8, need))
    clipped, _, was_clipped, _ = entropy_controller_step(jnp.log(cfg.entropy_coef_max), -100., .0, cfg)
    assert bool(was_clipped) and float(clipped) <= np.log(cfg.entropy_coef_max) + 1e-6
    with pytest.raises(ValueError, match="fixed"):
        make_train(replace(cfg, pricing="on"))


def test_reward_decomposition_and_mortality_known_case():
    for floor in (False, True):
        env = OrganismEnvV5(V5Config(health_floor=floor))
        _, st = env.reset(jax.random.PRNGKey(0))
        st = st.replace(env=st.env.replace(player_health=jnp.asarray(0, dtype=jnp.asarray(st.env.player_health).dtype)))
        _, _, info = env.step(jax.random.PRNGKey(1), st, jnp.int32(0))
        np.testing.assert_allclose(info["r_loc"], info["dense_term"] + info["death_term"])
        assert bool(info["died"]) == (not floor)


def test_gae_uses_final_next_value_without_reset_leakage():
    rewards, values = jnp.array([[1.], [1000.]]), jnp.array([[2.], [3.]])
    dones, truncations = jnp.array([[True], [False]]), jnp.array([[True], [False]])
    terminal = jnp.array([[10.], [0.]])
    advantages = compute_gae(rewards, values, dones, truncations, terminal, jnp.array([100.]), .9, .8)
    np.testing.assert_allclose(advantages[0], [8.])  # 1 + .9*10 - 2; neither current=2 nor reset=100
    death = compute_gae(rewards[:1], values[:1], dones[:1], jnp.array([[False]]), terminal[:1],
                        jnp.array([100.]), .9, .8)
    np.testing.assert_allclose(death[0], [-1.])


def test_death_precedes_timeout_and_terminal_obs_is_before_reset():
    env = OrganismEnvV5(V5Config(max_timesteps=1))
    for lethal in (False, True):
        _, st = env.reset(jax.random.PRNGKey(0))
        if lethal:
            st = st.replace(env=st.env.replace(player_health=jnp.asarray(0, dtype=jnp.asarray(st.env.player_health).dtype)))
        obs, _, info = env.step(jax.random.PRNGKey(1), st, jnp.int32(0))
        assert bool(info["died"]) == lethal
        assert bool(info["timeout"]) == (not lethal)
        assert float(info["death_term"]) < 0 if lethal else float(info["death_term"]) == 0
        assert int(info["terminal_obs"]["a_prev"]) == 0
        if lethal:
            assert float(info["terminal_obs"]["body"][0]) == 0
            assert float(obs["body"][0]) > 0


def test_checkpoints_common_eval_and_diagnostics():
    cfg = small_config(eval_seed=123, save_checkpoints=True)
    train, _ = make_train(cfg)
    logs, evs, params, checkpoints = jax.jit(train)(jax.random.PRNGKey(0))
    for k in ("dense_reward", "death_reward", "return_std_loc", "adv_loc_std", "adv_ext_std"):
        assert bool(jnp.isfinite(logs[k]).all())
    last = jax.tree.map(lambda x: x[-1], checkpoints)
    for x, y in zip(jax.tree.leaves(params), jax.tree.leaves(last)):
        np.testing.assert_array_equal(x, y)
    evaluate = jax.jit(make_train(cfg, evaluation_only=True))
    key = jax.random.fold_in(jax.random.PRNGKey(cfg.eval_seed), 1)
    repeated = evaluate(params, key)
    np.testing.assert_array_equal(evs["rates"][-1], repeated["rates"])
    floor_eval = make_train(replace(cfg, eval_mortality="health_floor"), evaluation_only=True)
    assert floor_eval is not None


def test_interaction_known_answer_and_missing_curve(tmp_path):
    analyze = load_script("analyze_build_s0")
    z = np.array([0., 1., 2., 3.])
    result = analyze.interaction_contrast(z + 2, z, z + 1, z, paired=True)
    assert result["estimate"] == 1.0 and result["ci95"] == [1.0, 1.0]
    null = analyze.interaction_contrast(z + 1, z, z + 1, z, paired=True)
    assert null["p_two"] == 1.0
    evaluator = load_script("evaluate_v5_controls")
    with pytest.raises(FileNotFoundError, match="full-curve"):
        evaluator.checkpoint_sources(tmp_path, dict(config=asdict(small_config())), "curve")


def test_analysis_missing_sixth_arm_and_missing_data(tmp_path, monkeypatch):
    analyze = load_script("analyze_build_s0")
    monkeypatch.setattr(sys, "argv", ["analysis", "--results", str(tmp_path / "absent")])
    with pytest.raises(FileNotFoundError, match="No Stage 0"):
        analyze.main()
    for arm, offset in (("a1_m1", 0.), ("a2_m6", 2.), ("a4_m1_fixtau", 1.), ("a5_m6_fixtau", 2.)):
        folder = tmp_path / arm
        folder.mkdir()
        rates = np.broadcast_to((np.arange(4) + offset)[:, None, None, None], (4, 2, 1, 22))
        scores = np.expm1(np.log1p(rates).mean(-1))
        np.savez(folder / "evals.npz", rates=rates, life=np.ones((4, 2, 1)))
        summary = dict(auc_per_seed_condition=scores.mean(1).tolist(), eval_score=scores.tolist(), seed0=200, n_seeds=4,
                       step_size={k: [0.1] * 4 for k in ("approx_kl", "clipfrac", "gnorm", "ent", "tau")},
                       mean_lifespan=1., sleep_frac=.0, asleep_deaths=0, deaths=1, wall_s=0.)
        (folder / "summary.json").write_text(json.dumps(summary))
    output = tmp_path / "new_analysis.json"
    monkeypatch.setattr(sys, "argv", ["analysis", "--results", str(tmp_path), "--out", str(output)])
    analyze.main()
    result = json.loads(output.read_text())
    assert "a6_m24_fixtau" in result["missing_arms"]
    assert "interaction" in result and "P0.2" not in result
    assert result["descriptive_noncausal_ratio"]["causal_interpretation"] is False


def test_curve_manifest_code_and_seed_provenance_without_model_execution(tmp_path):
    evaluator = load_script("evaluate_v5_controls")
    cfg = small_config()
    summary = dict(config=asdict(cfg), seed0=200, n_seeds=4, code_sha="codeA")
    entries = []
    for i, steps in enumerate(executed_schedule(cfg)["checkpoint_steps"]):
        name = f"weights{i}.msgpack"
        (tmp_path / name).write_bytes(b"not loaded by manifest validation")
        entries.append(dict(index=i, executed_steps=steps, path=name))
    manifest = dict(summary, checkpoints=entries)
    path = tmp_path / "checkpoints.json"
    path.write_text(json.dumps(dict(manifest, code_sha="codeB")))
    with pytest.raises(ValueError, match="code_sha"):
        evaluator.checkpoint_sources(tmp_path, summary, "curve")
    path.write_text(json.dumps(dict(manifest, n_seeds=5)))
    with pytest.raises(ValueError, match="n_seeds"):
        evaluator.checkpoint_sources(tmp_path, summary, "curve")
    manifest.pop("code_sha")
    path.write_text(json.dumps(manifest))
    validated = evaluator.checkpoint_sources(tmp_path, summary, "curve")
    assert validated[0]["missing_provenance"] == ["manifest.code_sha"]


def test_lineA_graph_shapes_without_optimizer_execution():
    for mode in ("off", "constant", "need"):
        cfg = small_config(pricing="off", entropy_control=mode, entropy_need_slope=-0.5,
                           eval_seed=123, save_checkpoints=True)
        run, _ = make_train(cfg)
        logs, evs, params, checkpoints = jax.eval_shape(run, jax.random.PRNGKey(0))
        assert logs["entropy_coefficient"].shape == (executed_schedule(cfg)["executed_updates"],)
        assert evs["rates"].shape == (cfg.n_evals, 1, 22)
        assert all(x.shape[0] == cfg.n_evals for x in jax.tree.leaves(checkpoints))


def test_saved_initial_weights_evaluate_without_learning(tmp_path, monkeypatch):
    """End-to-end restore fixture. Parameters are random initial values, not a trained run."""
    import json
    import sys
    from flax import serialization
    from organism.train.ppo_v5 import Net, encoder_input

    cfg = small_config(pricing="off")
    env = OrganismEnvV5()
    obs, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(9), cfg.n_envs))
    net = Net(cfg.hidden)
    init = lambda key: net.init(key, jnp.zeros((cfg.n_envs, cfg.hidden)),
        (encoder_input(obs)[None], jnp.zeros((1, cfg.n_envs), bool)), obs["body"][None], method=Net.all)
    params = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(3), 2))
    run = tmp_path / "random-initialization-fixture"
    run.mkdir()
    (run / "params.msgpack").write_bytes(serialization.to_bytes(jax.device_get(params)))
    (run / "summary.json").write_text(json.dumps(dict(config=asdict(cfg), n_seeds=2, seed0=3,
        code_sha="untrained-fixture", executed_steps=0)))
    out = tmp_path / "evaluation"
    monkeypatch.setattr(sys, "argv", ["evaluate_v5_controls", "--runs", str(run), "--out", str(out),
        "--eval-seed", "19", "--temperatures", "0.407", "--mortality", "death,health_floor",
        "--eval-envs", "2", "--eval-cap", "2"])
    load_script("evaluate_v5_controls").main()
    outputs = list(out.glob("*.json"))
    assert len(outputs) == 2
    for path in outputs:
        result = json.loads(path.read_text())
        assert result["no_learning"] is True and result["scope"] == "final_checkpoint"
        assert result["source_code_sha"] == "untrained-fixture"
        assert len(result["evaluator_script_sha256"]) == 64
        assert "auc_per_seed_condition" not in result
        assert np.asarray(result["score_per_seed_checkpoint_condition"]).shape == (2, 1, 1)


def retrieval_fixture(mode="dynamic"):
    from organism.train.ppo_v5 import ScannedAttractorGRU

    cfg = small_config(retrieval_mode=mode, retrieval_slots=3, retrieval_dim=4, retrieval_steps=3)
    cell = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                              cfg.retrieval_steps, mode)
    carry = jnp.zeros((2, cfg.carry_size))
    inputs = jax.random.normal(jax.random.PRNGKey(10), (5, 2, cfg.hidden))
    resets = jnp.zeros((5, 2), bool).at[3, 0].set(True)
    params = cell.init(jax.random.PRNGKey(11), carry, (inputs, resets))
    return cfg, cell, params, carry, inputs, resets


@pytest.mark.parametrize("mode", ["fixed", "static", "dynamic", "recurrent"])
def test_retrieval_sequence_replays_stepwise_and_resets(mode):
    cfg, cell, params, carry, inputs, resets = retrieval_fixture(mode)
    final, sequence = cell.apply(params, carry, (inputs, resets))
    step_carry, step_outputs = carry, []
    for i in range(len(inputs)):
        step_carry, output = cell.apply(params, step_carry, (inputs[i:i+1], resets[i:i+1]))
        step_outputs.append(output[0])
    np.testing.assert_allclose(step_carry, final, atol=1e-6)
    np.testing.assert_allclose(jnp.stack(step_outputs), sequence, atol=1e-6)
    # A dirty previous life has no effect once the reset observation is processed.
    fresh, fresh_y = cell.apply(params, carry, (inputs[3:4], jnp.ones((1, 2), bool)))
    dirty, dirty_y = cell.apply(params, jnp.ones_like(carry), (inputs[3:4], jnp.ones((1, 2), bool)))
    np.testing.assert_array_equal(fresh, dirty)
    np.testing.assert_array_equal(fresh_y, dirty_y)
    assert bool(jnp.isfinite(final).all())
    end = cfg.hidden + cfg.retrieval_slots * cfg.retrieval_dim
    assert int(final[0, end:].sum()) == 2  # two observations since reset, not five


def test_retrieval_static_dynamic_initial_equivalence_and_controller_gradient():
    from organism.train.ppo_v5 import ScannedAttractorGRU

    cfg, dynamic, params, carry, inputs, resets = retrieval_fixture()
    static = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                                cfg.retrieval_steps, "static")
    static_params = static.init(jax.random.PRNGKey(11), carry, (inputs, resets))
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(static_params)):
        np.testing.assert_array_equal(a, b)
    a = dynamic.apply(params, carry, (inputs, resets))
    b = static.apply(params, carry, (inputs, resets))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)
    # Supply distinct stored vectors to test controller-to-bank-read credit.
    bank = jnp.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [-1., 0., 0., 0.]])
    end = cfg.hidden + cfg.retrieval_slots * cfg.retrieval_dim
    filled = carry.at[:, cfg.hidden:end].set(bank.reshape(-1)).at[:, end:].set(1.)
    def objective(p):
        _, output = dynamic.apply(p, filled, (inputs[:1], resets[:1]))
        return (output * jnp.arange(cfg.hidden)).sum()
    gradients = jax.grad(objective)(params)["params"]["control_out"]
    magnitude = sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(gradients))
    assert magnitude > 1e-7
    # The write is detached: current bank contents cannot train a future write key.
    def bank_objective(p):
        packed, _ = dynamic.apply(p, carry, (inputs[:1], resets[:1]))
        return packed[:, cfg.hidden:end].sum()
    query_gradient = jax.grad(bank_objective)(params)["params"]["query"]
    assert all(bool((x == 0).all()) for x in jax.tree.leaves(query_gradient))


def test_retrieval_off_preserves_legacy_parameter_tree():
    from organism.train.ppo_v5 import Net

    h, inp, body = jnp.zeros((2, 8)), jnp.zeros((1, 2, 13)), jnp.zeros((1, 2, 5))
    resets = jnp.zeros((1, 2), bool)
    legacy, explicit = Net(8), Net(8, retrieval_mode="off")
    params = legacy.init(jax.random.PRNGKey(12), h, (inp, resets), body, method=Net.all)
    assert set(params["params"]["enc"]) == {"Dense_0", "Dense_1", "ScannedGRU_0"}
    a = legacy.apply(params, h, (inp, resets), body, method=Net.all)
    b = explicit.apply(params, h, (inp, resets), body, method=Net.all)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)


def test_retrieval_train_graphs_without_optimizer_execution():
    for mode in ("off", "fixed", "static", "dynamic", "recurrent"):
        cfg = small_config(retrieval_mode=mode, retrieval_slots=3, retrieval_dim=4, retrieval_steps=2,
                           body_in_encoder=True, pricing="off", eval_seed=123)
        train, _ = make_train(cfg)
        logs, evs, params = jax.eval_shape(train, jax.random.PRNGKey(0))
        assert evs["rates"].shape == (cfg.n_evals, 1, 22)
        assert logs["gnorm"].shape == (executed_schedule(cfg)["executed_updates"],)
    with pytest.raises(ValueError, match="retrieval_mode"):
        make_train(small_config(retrieval_mode="unknown"))
    with pytest.raises(ValueError, match="slots"):
        make_train(small_config(retrieval_slots=65))


def test_retrieval_clamps_restore_common_parameters_and_empty_read():
    from organism.train.ppo_v5 import ScannedAttractorGRU

    cfg, dynamic, params, carry, inputs, resets = retrieval_fixture()
    end = cfg.hidden + cfg.retrieval_slots * cfg.retrieval_dim
    bank = jnp.tile(jnp.array([1., 0., 0., 0.]), cfg.retrieval_slots)
    filled = carry.at[:, cfg.hidden:end].set(bank).at[:, end:].set(1.)
    for mode in ("fixed", "static"):
        clamped = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                                     cfg.retrieval_steps, mode)
        packed, y = clamped.apply(params, filled, (inputs[:1], resets[:1]))
        assert packed.shape == carry.shape and bool(jnp.isfinite(y).all())
    empty = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                               cfg.retrieval_steps, "dynamic", empty_bank=True)
    packed_filled, output_filled = empty.apply(params, filled, (inputs[:1], resets[:1]))
    packed_zero, output_zero = empty.apply(params, carry, (inputs[:1], resets[:1]))
    np.testing.assert_array_equal(output_filled, output_zero)
    assert bool((packed_filled[:, end:] == 1).all())  # intervention preserves stored validity
    assert int(packed_zero[0, end:].sum()) == 1       # current observation still writes
    for mode in ("fixed", "static", "empty"):
        evaluator = make_train(small_config(retrieval_mode="dynamic", retrieval_slots=3,
            retrieval_dim=4, retrieval_steps=2, retrieval_eval_mode=mode), evaluation_only=True)
        assert evaluator is not None
    with pytest.raises(ValueError, match="dynamic checkpoint"):
        make_train(small_config(retrieval_eval_mode="empty"))


def test_body_context_input_is_shared_and_opt_in():
    from organism.train.ppo_v5 import encoder_input, model_input

    env = OrganismEnvV5()
    obs, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(17), 2))
    extra = jnp.ones((2, 3))
    base = model_input(obs, extra)
    contextual = model_input(obs, extra, True)
    np.testing.assert_array_equal(base, jnp.concatenate([encoder_input(obs), extra], -1))
    np.testing.assert_array_equal(contextual[:, :-5], base)
    np.testing.assert_array_equal(contextual[:, -5:], obs["body"])


@pytest.mark.parametrize("mode", ["fixed", "static", "dynamic", "recurrent"])
def test_retrieval_zero_query_backward_is_finite(mode):
    from organism.train.ppo_v5 import ScannedAttractorGRU

    cfg = small_config(retrieval_mode=mode, retrieval_slots=3, retrieval_dim=4, retrieval_steps=3)
    cell = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                              cfg.retrieval_steps, mode)
    carry = jnp.zeros((2, cfg.carry_size))
    inputs, resets = jnp.zeros((2, 2, cfg.hidden)), jnp.zeros((2, 2), bool)
    params = cell.init(jax.random.PRNGKey(31), carry, (inputs, resets))
    gradients = jax.grad(lambda p: cell.apply(p, carry, (inputs, resets))[1].sum())(params)
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(gradients))


@pytest.mark.parametrize("mode", ["off", "fixed", "static", "dynamic", "recurrent", "dynamic_codebook"])
def test_retrieval_gpu_optimizer_smoke(mode):
    """Run only on an approved GPU lease; CPU hosts must never perform this update."""
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("optimizer smoke requires an approved Vast GPU")
    bank = "codebook" if mode == "dynamic_codebook" else "episodic"
    actual_mode = "dynamic" if mode == "dynamic_codebook" else mode
    cfg = small_config(retrieval_mode=actual_mode, retrieval_bank=bank,
                       retrieval_slots=3, retrieval_dim=4, retrieval_steps=2,
                       body_in_encoder=True, use_dmg=False, use_dc=False, use_inventory=True,
                       pricing="off", eval_seed=123)
    train, _ = make_train(cfg)
    logs, evaluations, params = jax.block_until_ready(jax.jit(train)(jax.random.PRNGKey(31)))
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves((logs, evaluations, params)))
    assert bool((logs["gnorm"] > 0).all())
    if actual_mode in ("static", "dynamic"):
        controller = params["params"]["enc"]["ScannedAttractorGRU_0"]["control_out"]
        assert sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(controller)) > 0


def test_retrieval_codebook_replaces_content_and_preserves_writes():
    from organism.train.ppo_v5 import ScannedAttractorGRU

    cfg, episodic, params, carry, inputs, resets = retrieval_fixture()
    codebook = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                                  cfg.retrieval_steps, "dynamic", retrieval_bank="codebook")
    codebook_params = codebook.init(jax.random.PRNGKey(11), carry, (inputs, resets))
    assert jax.tree.structure(params) == jax.tree.structure(codebook_params)
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(codebook_params)):
        np.testing.assert_array_equal(a, b)
    end = cfg.hidden + cfg.retrieval_slots * cfg.retrieval_dim
    first = carry.at[:, cfg.hidden:end].set(1.).at[:, end:].set(1.)
    second = carry.at[:, cfg.hidden:end].set(-1.).at[:, end:].set(1.)
    a, ya = codebook.apply(params, first, (inputs[:1], resets[:1]))
    b, yb = codebook.apply(params, second, (inputs[:1], resets[:1]))
    np.testing.assert_array_equal(ya, yb)  # old episode content cannot influence the read
    np.testing.assert_array_equal(a[:, :cfg.hidden], b[:, :cfg.hidden])
    np.testing.assert_array_equal(a[:, end:], b[:, end:])
    np.testing.assert_array_equal(a[:, cfg.hidden:cfg.hidden + cfg.retrieval_dim],
                                  b[:, cfg.hidden:cfg.hidden + cfg.retrieval_dim])
    np.testing.assert_array_equal(a[:, cfg.hidden + cfg.retrieval_dim:end],
                                  first[:, cfg.hidden:end - cfg.retrieval_dim])
    np.testing.assert_array_equal(b[:, cfg.hidden + cfg.retrieval_dim:end],
                                  second[:, cfg.hidden:end - cfg.retrieval_dim])
    empty = ScannedAttractorGRU(cfg.hidden, cfg.retrieval_slots, cfg.retrieval_dim,
                               cfg.retrieval_steps, "dynamic", empty_bank=True)
    _, codebook_initial = codebook.apply(params, carry, (inputs[:1], resets[:1]))
    _, empty_initial = empty.apply(params, carry, (inputs[:1], resets[:1]))
    np.testing.assert_array_equal(codebook_initial, empty_initial)  # no valid slot at birth
    gradients = jax.grad(lambda p: codebook.apply(p, first, (inputs[:2], resets[:2]))[1].sum())(params)
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(gradients))
    assert a.shape == carry.shape and bool(jnp.isfinite(ya).all())


def test_retrieval_codebook_training_and_eval_graphs_without_optimizer_execution():
    for bank, intervention in (("codebook", "train"), ("episodic", "codebook")):
        cfg = small_config(retrieval_mode="dynamic", retrieval_bank=bank, retrieval_eval_mode=intervention,
                           retrieval_slots=3, retrieval_dim=4, retrieval_steps=2,
                           body_in_encoder=True, pricing="off", eval_seed=123)
        train, _ = make_train(cfg)
        logs, evs, params = jax.eval_shape(train, jax.random.PRNGKey(0))
        assert evs["rates"].shape == (cfg.n_evals, 1, 22)
        assert logs["gnorm"].shape == (executed_schedule(cfg)["executed_updates"],)
    with pytest.raises(ValueError, match="retrieval_bank"):
        make_train(small_config(retrieval_mode="dynamic", retrieval_bank="invalid"))
    with pytest.raises(ValueError, match="requires retrieval"):
        make_train(small_config(retrieval_bank="codebook"))

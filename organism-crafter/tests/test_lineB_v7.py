"""Line B v7 fixes (15 Oct systems review): planted-data tests for each fix, the module registry, and the presets.

Each fix test checks the old behaviour where the review measured a fault, then the fixed behaviour. Run on the box:
python -m pytest tests/test_lineB_v7.py (CPU is enough; the two training smoke tests take about a minute each).
"""
import pathlib
import re
from dataclasses import fields, replace

import jax
import jax.numpy as jnp
import numpy as np

from organism.train.organism_agent import (GENERAL, MODULES, PRESETS, AgentConfig, clip_tree, distill_loss, halt_probs,
                                           generalized_advantage, input_price, joint_depth_logp, make_train, mixture_logp, normalized_latent_error,
                                           expected_decision_metrics, planning_config_identity, sample_model_transition,
                                           simulator_chain, simulator_rank_chains, write_candidates, world_key_id)
from organism.train.ppo_v5 import prior_price

GRASS, WATER, COW = 2, 3, 2


# --- price: "actual" froze the price at birth; "blend" follows the body ---

def test_input_price_follows_the_body():
    b_birth = jnp.full((1, 5), 1.0)
    b_now = jnp.array([[1.0, 0.3, 0.6, 1.0, 1.0]])                    # hungry and thirsty later in life
    prior_birth, prior_now = prior_price(b_birth, 0.99), prior_price(b_now, 0.99)
    assert float(jnp.abs(prior_now - prior_birth).max()) > 1.0          # planted: the two bodies have different prices
    valid, lrn = jnp.array([True]), jnp.full((1, 5), 7.0)
    frozen = prior_birth
    for _ in range(5):                                                  # zeta 0: "actual" keeps returning its own last value
        frozen = input_price(prior_now, frozen, lrn, 0.0, valid, "actual")
    assert np.allclose(frozen, prior_birth)                             # the W-arm fault, reproduced
    assert np.allclose(input_price(prior_now, frozen, lrn, 0.0, valid, "blend"), prior_now)
    assert np.allclose(input_price(prior_now, frozen, lrn, 0.5, valid, "blend"), 0.5 * prior_now + 0.5 * lrn)
    assert np.allclose(input_price(prior_now, frozen, lrn, 0.5, jnp.array([False]), "blend"), prior_now)   # first step of a life
    assert np.allclose(input_price(prior_now, frozen, lrn, 0.5, valid, "prior"), prior_now)


# --- halting: a mixture over depths ---

def test_halting_mixture_is_a_distribution_with_the_right_limits():
    k = jax.random.PRNGKey(0)
    logits = 3.0 * jax.random.normal(k, (2, 4, 17))
    tau = jnp.full(4, 0.407)
    lp1, lp2 = (jax.nn.log_softmax(logits[i] / tau[:, None], -1) for i in (0, 1))
    stop_at_1 = jnp.stack([jnp.full(4, 30.0), jnp.zeros(4)])           # sigmoid(30) = 1: always stop after loop 1
    go_to_2 = jnp.stack([jnp.full(4, -30.0), jnp.zeros(4)])
    # compare probabilities: the 1e-12 floor on q shifts log-probabilities of actions the kept loop rules out
    assert np.allclose(jnp.exp(mixture_logp(logits, stop_at_1, tau)), jnp.exp(lp1), atol=1e-6)
    assert np.allclose(jnp.exp(mixture_logp(logits, go_to_2, tau)), jnp.exp(lp2), atol=1e-6)
    half = jnp.zeros((2, 4))                                            # sigmoid(0) = 0.5 at loop 1
    assert np.allclose(jnp.exp(mixture_logp(logits, half, tau)), 0.5 * jnp.exp(lp1) + 0.5 * jnp.exp(lp2), atol=1e-6)
    assert np.allclose(jnp.exp(mixture_logp(logits, half, tau)).sum(-1), 1.0, atol=1e-5)
    q = halt_probs(jax.random.normal(k, (3, 4)))                        # K = 3: the depth probabilities sum to 1
    assert np.allclose(q.sum(0), 1.0, atol=1e-6) and bool((q >= 0).all())
    assert np.allclose(halt_probs(jnp.zeros((1, 4))), 1.0)              # K = 1: one depth


def test_halting_gradient_needs_loops_that_disagree():
    """Action-marginal gradients miss equal-logit depths; joint delayed credit is tested separately."""
    tau, a = jnp.full(4, 0.407), jnp.arange(4)
    base = jax.random.normal(jax.random.PRNGKey(1), (4, 17))

    def g_eta(logits):
        f = lambda eta: mixture_logp(logits, eta, tau)[jnp.arange(4), a].sum()
        return jax.grad(f)(jnp.zeros((2, 4)))

    same = jnp.stack([base, base])                                      # both loops give the same policy
    assert float(jnp.abs(g_eta(same)).max()) < 1e-6
    differ = jnp.stack([base, base + 2.0 * jax.nn.one_hot(a, 17)])     # loop 2 prefers the taken action
    g = g_eta(differ)
    assert bool((g[0] < 0).all())                                       # stopping at loop 1 lowers log pi(a): halt less
    # the ponder cost, sum_k q_k * k, falls as the loop-1 halting logit rises: it pushes toward stopping early
    ponder = lambda eta: (halt_probs(eta) * jnp.arange(2)[:, None]).sum()
    assert bool((jax.grad(ponder)(jnp.zeros((2, 4)))[0] < 0).all())


# --- the world-model token: LayerNorm makes the re-entry independent of the token's scale ---

def _net_kw(n=2, d_h=16):
    from organism.models.organism_net import place_code
    k = jax.random.PRNGKey(0)
    return dict(cells=jax.random.uniform(k, (n, 7, 9, 21)), h=jnp.zeros((n, d_h)), body=jnp.ones((n, 5)), price0=jnp.zeros((n, 5)),
                theta=jnp.zeros((n, 63)), d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(jnp.zeros((n, 2), jnp.int32)),
                body_in=jnp.zeros((n, 39)), threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, 17), mf=jnp.zeros((n, 5, 5)),
                a=jnp.zeros(n, jnp.int32))


def test_wm_token_layernorm_removes_scale():
    from organism.models.organism_net import OrgNet
    kw = _net_kw()
    tok = jax.random.normal(jax.random.PRNGKey(3), (2, 16))

    def logits(ln, scale):
        net = OrgNet(d=16, heads=2, K=2, d_h=16, wm_sep=True, wm_to_policy=True, wm_tok_ln=ln)
        params = net.init(jax.random.PRNGKey(0), **kw)
        E = net.apply(params, kw["cells"], method=OrgNet.perceive)
        xs = net.apply(params, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"],
                       method=OrgNet.encode, wm_tok=scale * tok)
        return net.apply(params, xs, kw["body"], method=OrgNet.loop_heads)[0]

    assert float(jnp.abs(logits(False, 1e4) - logits(False, 1.0)).max()) > 1e-3     # old path: the scale reaches the policy
    assert float(jnp.abs(logits(True, 1e4) - logits(True, 1.0)).max()) < 1e-4       # fixed: it does not


def test_clip_tree_bounds_the_norm():
    import optax
    big = {"a": jnp.full((3,), 1e15), "b": jnp.full((2, 2), -1e15)}
    assert abs(float(optax.global_norm(clip_tree(big, 1.0))) - 1.0) < 1e-3
    small = {"a": jnp.full((3,), 0.1)}
    assert np.allclose(clip_tree(small, 1.0)["a"], 0.1)
    huge = {"a": jnp.full((3,), 1e20)}                                  # its square overflows float32: the norm is inf
    assert bool(jnp.isfinite(clip_tree(huge, 1.0)["a"]).all())          # the step is zeroed, not turned into NaN


# --- memory: write salient cells, not near-arbitrary ones ---

def test_salient_selection_skips_empty_cells():
    att = jnp.full((1, 63), 1 / 63).at[0, :4].add(0.01)                # near uniform, as in Stage 2; four grass cells slightly ahead
    blk = jnp.full((1, 63), GRASS).at[0, 40].set(WATER)
    cr = jnp.zeros((1, 63), jnp.int32).at[0, 10].set(COW)
    top, ok = write_candidates(att, blk, cr, 4, "att")
    assert bool(ok.all()) and set(np.asarray(top[0]).tolist()) == {0, 1, 2, 3}       # old: four grass cells
    top, ok = write_candidates(att, blk, cr, 4, "salient")
    assert set(np.asarray(top[0][ok[0]]).tolist()) == {10, 40}                        # fixed: the water cell and the cow


def test_v7_memory_requires_path_integration():
    import pytest
    with pytest.raises(AssertionError):
        make_train(AgentConfig(use_memory=True, use_pi=False, write_select="salient"))
    make_train(AgentConfig(use_memory=True, use_pi=False, write_select="att"))      # the old add-one arm still builds
    make_train(AgentConfig(use_memory=True, use_pi=True, write_select="salient"))


# --- planner distillation: same weight per sample as the PPO term ---

def test_distillation_weight_matches_ppo_per_sample():
    logp, planned = jnp.full(10, -1.0), jnp.zeros(10).at[:2].set(1.0)
    assert np.isclose(float(distill_loss(logp, planned, False)), 1.0)   # v5: 2 planned samples carry the weight of 10
    assert np.isclose(float(distill_loss(logp, planned, True)), 0.2)    # v7: each planned sample weighs 1/10


# --- arousal: loss weights off ---

def _act_once(**kw):
    from organism.models.organism_net import NO_ACTION, place_code
    n = 4
    _, _, fns = make_train(AgentConfig(n_envs=n, **kw))
    env, net = fns["env"], fns["net"]
    obs, st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    ag = fns["init_agent"](obs)
    dummy = dict(cells=ag["prev_map"], h=ag["h"], body=obs["body"], price0=jnp.zeros((n, 5)), theta=obs["theta"],
                 d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(obs["p"]), body_in=jnp.zeros((n, 39)),
                 threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, NO_ACTION), mf=jnp.zeros((n, 5, 5)), a=jnp.zeros(n, jnp.int32))
    params = net.init(jax.random.PRNGKey(1), **dummy)
    return fns["act"](params, ag, obs, st, jax.random.PRNGKey(2), 0.0, 1.0, False, 1.0)


def test_arousal_weights_off_gives_unit_weights():
    _, rec_on, _, _, diag = _act_once(use_emotion=True, arousal_weights=True)
    assert bool((diag["u"] > 0).all()) and bool((rec_on["mu"] > 1.0).all())          # v5: arousal reweights every sample
    _, rec_off, _, _, _ = _act_once(use_emotion=True, arousal_weights=False)
    assert np.allclose(rec_off["mu"], 1.0)


# --- registry, defaults, presets ---

def test_every_flag_is_registered_and_every_test_exists():
    names = [f.name for f in fields(AgentConfig)]
    registered = [x for m in MODULES.values() for x in m["flags"]] + list(GENERAL)
    assert sorted(registered) == sorted(names), (set(names) ^ set(registered))       # each field in exactly one place
    here = pathlib.Path(__file__).parent
    defined = {t for f in here.glob("test_*.py") for t in re.findall(r"^def (test_\w+)", f.read_text(), re.M)}
    for name, m in MODULES.items():
        assert m["tests"] and set(m["tests"]) <= defined, (name, set(m["tests"]) - defined)
        assert m["spec"] and m["status"] and m["log"], name
    for preset in PRESETS.values():
        assert set(preset) <= set(names), set(preset) - set(names)


def test_defaults_keep_build_v6_behaviour():
    c = AgentConfig()
    assert (c.halt_mode, c.price_in, c.write_select, c.plan_units) == ("eta", "prior", "att", "raw")
    assert not (c.wm_tok_ln or c.clip_wm_pass or c.distill_mean) and c.arousal_weights


def _tiny(**kw):
    cfg = AgentConfig(total_steps=8 * 16 * 2, n_envs=8, n_steps=16, n_minibatches=2, epochs=1, n_evals=2, eval_envs=4,
                      eval_cap=8, **kw)
    train, n_updates, _ = make_train(cfg)
    logs, evs, params = jax.jit(train)(jax.random.PRNGKey(0))
    return {k: np.asarray(v) for k, v in logs.items()}, n_updates


def test_v7_presets_train_and_log():
    for name in ("v7_base", "v7_full"):
        logs, n_updates = _tiny(**PRESETS[name])
        for k in ("approx_kl", "g_total", "L", "writes", "I", "nce"):
            assert logs[k].shape == (n_updates,) and np.isfinite(logs[k]).all(), (name, k)
    logs, _ = _tiny(**PRESETS["v7_full"])
    assert ((logs["L"] >= 0) & (logs["L"] <= 1)).all()                 # size S has K = 2: mean sampled depth in [0, 1]
    assert (logs["planned"] == 0).all()                                 # planning stays off


def test_joint_depth_likelihood_retains_delayed_credit():
    """Equal immediate actions can still lead to different recurrent memories and delayed rewards."""
    logits = jnp.zeros((2, 1, 17))
    tau, action, depth = jnp.ones(1), jnp.zeros(1, jnp.int32), jnp.ones(1, jnp.int32)
    eta = jnp.zeros((2, 1))
    old = jax.grad(lambda e: mixture_logp(logits, e, tau)[0, 0])(eta)
    fixed = jax.grad(lambda e: joint_depth_logp(logits, e, tau, depth, action).sum())(eta)
    assert np.allclose(old, 0.0)
    assert float(fixed[0, 0]) < 0.0                         # reward for depth 2 must discourage stopping at depth 1
    assert np.isclose(float(jnp.exp(joint_depth_logp(logits, eta, tau, depth, action)[0])), 0.5 / 17)
    depth_returns = jnp.array([[0.0], [1.0]])
    baseline = (halt_probs(eta) * depth_returns).sum(0)
    advantage = jax.lax.stop_gradient(depth_returns[1] - baseline)
    gate_credit = jax.grad(lambda e: (joint_depth_logp(logits, e, tau, depth, action) * advantage).sum())(eta)
    assert float(gate_credit[0, 0]) < 0.0                # pre-depth baseline retains the delayed reward advantage


def test_repaired_mode_blocks_uncertified_planning_and_oracle_queries():
    import pytest
    with pytest.raises(ValueError, match="uncertified"):
        make_train(AgentConfig(use_planning=True))
    _, _, fns = make_train(AgentConfig(**PRESETS["repaired_wm"]))
    assert not fns["oracle_active"]
    with pytest.raises(ValueError, match="legacy_mode"):
        fns["alternatives"](None, None)


def test_logged_world_model_trains_without_counterfactual_queries():
    logs, _ = _tiny(**PRESETS["repaired_wm"])
    assert (logs["simulator_queries"] == 0).all()
    assert (logs["nce"] == 0).all() and (logs["wm_latent"] > 0).all()
    assert (logs["death_head_available"] == 1).all()
    for name in ("changed_code_acc", "body_mse", "death_false_negative_n", "I_var"):
        assert np.isfinite(logs[name]).all(), name
    logs, _ = _tiny(legacy_mode=True)
    assert (logs["simulator_queries"] == 17 * 8 * 16).all()


def test_logged_latent_target_distinguishes_known_matches():
    target = jnp.eye(3)
    assert np.allclose(normalized_latent_error(target, target), 0.0)
    assert np.allclose(normalized_latent_error(-target, target), 4.0)


def test_timeout_gae_uses_terminal_value_without_reset_leakage():
    reward, value = jnp.array([[1.0], [2.0]]), jnp.array([[3.0], [999.0]])
    done = jnp.array([[True], [True]])
    timeout = jnp.array([[True], [False]])
    terminal = jnp.array([[10.0], [9999.0]])
    result = generalized_advantage(reward, value, jnp.array([555.0]), done, timeout, terminal, 0.9, 0.8)
    assert np.allclose(result[:, 0], [7.0, -997.0])       # first row uses terminal 10, never reset 999 or current 3


def test_repaired_world_model_initializes_and_predicts_death():
    from organism.models.organism_net import OrgNet
    net = OrgNet(d=16, heads=2, K=2, d_h=16, wm_sep=True, code_head=True, transition_heads=True)
    kw = _net_kw()
    params = net.init(jax.random.PRNGKey(0), **kw)
    E = net.apply(params, kw["cells"], method=OrgNet.perceive)
    xs = net.apply(params, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode)
    prediction = net.apply(params, xs[-1], kw["a"], ret_x=True, method=OrgNet.predict)
    death = net.apply(params, prediction[-1], method=OrgNet.death_logits)
    assert death.shape == (2,) and np.isfinite(death).all()
    for bias, expected in ((10.0, True), (-10.0, False)):
        planted = jax.tree.map(lambda x: x, params)
        planted["params"]["W_death"]["kernel"] = jnp.zeros_like(planted["params"]["W_death"]["kernel"])
        planted["params"]["W_death"]["bias"] = jnp.full_like(planted["params"]["W_death"]["bias"], bias)
        assert bool((net.apply(planted, prediction[-1], method=OrgNet.death_logits) > 0).all()) == expected


def test_repaired_trainers_trace_without_parameter_updates():
    for preset in ("repaired_base", "repaired_wm"):
        cfg = AgentConfig(total_steps=256, n_envs=8, n_steps=16, n_minibatches=2, epochs=1, n_evals=2,
                          eval_envs=2, eval_cap=2, **PRESETS[preset])
        train, updates, _ = make_train(cfg)
        logs, evaluations, _ = jax.eval_shape(train, jax.random.PRNGKey(0))
        assert logs["simulator_queries"].shape == (updates,)
        assert evaluations["simulator_queries"].shape == (cfg.n_evals, 1)


def test_simulator_chain_matches_step_and_masks_after_termination():
    from dataclasses import replace
    from organism.envs.organism_v5 import OrganismEnvV5, V5Config
    env = OrganismEnvV5(V5Config())
    key = jax.random.PRNGKey(7)
    _, state = env.reset(key)
    actions = jnp.zeros(2, jnp.int32)
    trace = simulator_chain(env, state, actions, key, gamma_ext=0.9)
    _, next_state, first = env.step(jax.random.split(key, 2)[0], state, actions[0])
    _, _, second = env.step(jax.random.split(key, 2)[1], next_state, actions[1])
    expected = first["r_loc"] + env.cfg.gamma_loc * second["r_loc"] * ~first["done"]
    assert np.isclose(trace["local_return"], expected)
    assert bool(trace["privileged_diagnostic"]) and int(trace["simulator_queries"]) == 2
    short = OrganismEnvV5(replace(env.cfg, max_timesteps=1))
    _, state = short.reset(key)
    ended = simulator_chain(short, state, actions, key)
    assert bool(ended["rows"]["done"][0]) and not bool(ended["rows"]["alive"][1])
    assert float(ended["rows"]["r_loc"][1]) == 0.0
    ranked = simulator_rank_chains(short, state, jnp.stack([actions, actions]), key)
    assert np.allclose(ranked["scores"][0], ranked["scores"][1])
    assert int(ranked["simulator_queries"]) == 4


def _planted_transition_state():
    return dict(codes=jnp.zeros((1, 63), jnp.int16), body=jnp.ones((1, 5)), p=jnp.zeros((1, 2), jnp.int32),
                tail=jnp.zeros((1, 6)), theta=jnp.zeros((1, 63)), dmg=jnp.zeros((1, 11)), inv=jnp.zeros((1, 12)),
                counts=jnp.zeros((1, 22), jnp.int32), r_prev=jnp.zeros((1, 1)), dc=jnp.zeros((1, 11)),
                alive=jnp.ones(1, bool), dead=jnp.zeros(1, bool), t=jnp.zeros(1, jnp.int32))


def test_stochastic_transition_updates_pay_motion_context_and_survival():
    state = _planted_transition_state()
    code = jnp.full((1, 63, 85), -100.0).at[..., 10].set(100.0)
    event = jnp.full((1, 22), -100.0).at[..., 0].set(100.0)
    context = dict(move_logits=jnp.array([[100., -100., -100., -100., -100.]]),
                   direction_logits=jnp.array([[-100., -100., 100., -100.]]), light_logit=jnp.array([100.]),
                   sleep_logit=jnp.array([-100.]), theta=jnp.ones((1, 63)),
                   damage_raw=jnp.full((1, 11), -100.).at[..., 2].set(100.).at[..., 6].set(100.),
                   inventory_delta=jnp.ones((1, 12)))
    def step(s, death=-100.):
        return sample_model_transition(code, jnp.zeros((1, 5)), event, jnp.array([death]), context, s, jax.random.PRNGKey(0), .9)
    one, row1 = step(state)
    two, row2 = step(one)
    assert np.isclose(row1["r_ach"][0], 1.0) and np.isclose(row2["r_ach"][0], .06)
    assert np.array_equal(two["p"], state["p"])           # sampled no-move class permits blocked actions
    assert float(one["tail"][0, 2]) == 1 and float(one["theta"][0, 0]) == 1
    dead, death_row = step(state, 100.)
    assert np.isclose(death_row["r_loc"][0], -45.) and not bool(dead["alive"][0])
    _, after = step(dead)
    assert float(after["r_loc"][0]) == 0 and float(after["r_ach"][0]) == 0
    depleted, _ = sample_model_transition(code, jnp.array([[-1., 0., 0., 0., 0.]]), event, jnp.array([-100.]),
                                          context, state, jax.random.PRNGKey(0), .9)
    assert bool(depleted["dead"][0]) and not bool(depleted["alive"][0])  # head cannot override zero-health physics


def _tiny_planner_config(monkeypatch, **overrides):
    from organism.train.organism_agent import SIZES
    monkeypatch.setitem(SIZES, "T", dict(d=16, heads=2, K=1, d_h=16, M=8, k_w=1, N_c=2, L_max=2))
    options = dict(PRESETS["repaired_wm"], size="T", total_steps=4, n_envs=2, n_steps=2, n_minibatches=1,
                   epochs=1, n_evals=1, eval_envs=2, eval_cap=2, c_think=0.0)
    options.update(overrides)
    return AgentConfig(**options)


def test_repaired_model_rollout_zeroes_dead_bootstrap(monkeypatch):
    cfg = _tiny_planner_config(monkeypatch)
    _, _, fns = make_train(cfg)
    net = fns["net"]
    params = net.init(jax.random.PRNGKey(0), **_net_kw())
    for name, bias in (("W_death", 100.), ("W_ach", -100.), ("W_db", 0.), ("vl2", 1000.), ("vg2", 1000.)):
        params["params"][name]["kernel"] = jnp.zeros_like(params["params"][name]["kernel"])
        params["params"][name]["bias"] = jnp.full_like(params["params"][name]["bias"], bias)
    obs, state = fns["env"].reset(jax.random.PRNGKey(1))
    x, logits, h = fns["encode_reset"](params, obs)
    rows = fns["model_rollout"](params, x, logits, h, obs, state.counts, state.env.timestep, cfg.tau_fixed,
                                jax.random.PRNGKey(2), jnp.ones(2), jnp.zeros((2, 2), jnp.int32), bootstrap=True)
    assert bool(rows["dead"].all())
    assert np.allclose(rows["Q"][0], rows["Q"][1]) and bool((rows["Q"][0] < -490).all())


def test_planted_repaired_planner_training_smoke(monkeypatch):
    """Paid-compute test only: a forced planner on untrained weights is not a validated model or learning result."""
    cfg = _tiny_planner_config(monkeypatch, use_planning=True, planning_test_fixture=True, force_plan_depth=1)
    train, _, _ = make_train(cfg)
    logs, _, _ = jax.jit(train)(jax.random.PRNGKey(0))
    assert bool((logs["planned"] > 0).all()) and bool((logs["simulator_queries"] == 0).all())
    assert np.isfinite(logs["g_total"]).all()


def test_decision_regret_uses_candidate_expectations_before_ranking():
    predicted = np.array([[0., 0.]])
    draws = np.array([[[1., -1.], [-1., 1.]]])
    metrics = expected_decision_metrics(predicted, draws, np.array([[.5, .5]]), np.array([[[1, 0], [0, 1]]]))
    assert metrics["mean_candidate_regret"] == 0.0
    assert metrics["ordered_pairs"] == 0 and metrics["death_cases"] == 2


def test_planning_identity_includes_evaluation_and_input_controls():
    cfg = AgentConfig(**PRESETS["repaired_wm"])
    for change in (dict(eval_conds="24,24"), dict(use_dmg=False), dict(use_dc=False), dict(lam_ref=99.)):
        assert planning_config_identity(cfg) != planning_config_identity(replace(cfg, **change))
    assert world_key_id(7) == world_key_id([0, 7]) == "0:7"


def test_unknown_training_exposure_keeps_validation_diagnostic_only(monkeypatch):
    cfg = _tiny_planner_config(monkeypatch)
    _, _, fns = make_train(cfg)
    params = fns["net"].init(jax.random.PRNGKey(0), **_net_kw())
    report = fns["validate_model_planning"](params, development_world_keys=[101], confirmation_world_keys=[102],
                candidate_actions=[[0, 0], [1, 1]], decisions_frozen_before_confirmation=True, model_samples=1,
                simulator_samples=2, prefix_actions=[0], thresholds=dict(max_regret=1e6, min_pairwise_accuracy=0.,
                    max_death_false_negative_rate=1., max_death_false_positive_rate=1.))
    assert report["diagnostic_only"] and not report["gate"]["passes"]
    assert report["training_exposure"] is None and report["computational_energy_charge"] == 0.

"""Line B unit tests: slot memory (SPEC_v5 8.3-8.7) and per-cell negative masking (9.7) on planted data."""
import jax
import jax.numpy as jnp
import numpy as np

from organism.models import slot_memory as sm
from organism.models.organism_net import codes_from_map, map_from_codes

WATER, GRASS, STONE = 3, 2, 4


def w(mem, cells, blks, crs, gains, t=0, pw=0.0, ps=0.0):
    return sm.write(mem, jnp.array(cells), jnp.array(blks), jnp.array(crs), jnp.array(gains, jnp.float32), t, pw, ps)


def test_write_read_and_price_gate():
    mem = sm.init(8)
    mem, n_ow, n_al = w(mem, [[10, 10], [11, 10]], [WATER, GRASS], [0, 0], [1.0, 1.0])
    assert int(n_al) == 2 and int(mem["u"].sum()) == 2
    f = sm.features(mem, jnp.array([0, 0]), 5)
    assert f[0, 0] == 1.0 and np.allclose(np.asarray(f[0, 1:3]) * 64, [10, 10])     # nearest water
    assert f[1, 0] == 0.0                                                           # no food seen
    mem2, n_ow, n_al = w(mem, [[20, 20]], [WATER], [0], [0.1], ps=0.5)             # gain below slot price
    assert int(n_al) == 0 and int(mem2["u"].sum()) == 2
    mem3, n_ow, _ = w(mem, [[10, 10]], [GRASS], [0], [1.0], pw=0.5)                # overwrite above write price
    assert int(n_ow) == 1 and int(sm.features(mem3, jnp.array([0, 0]), 5)[0, 0]) == 0   # water forgotten


def test_nearest_not_average_and_creatures():
    mem = sm.init(32)
    lake1 = [[10 + i % 4, 10 + i // 4] for i in range(8)]
    lake2 = [[50 + i % 4, 30 + i // 4] for i in range(8)]
    mem, _, _ = w(mem, lake1 + lake2, [WATER] * 16, [0] * 16, [1.0] * 16)
    for here, lake in (([12, 12], lake1), ([49, 29], lake2)):
        f = sm.features(mem, jnp.array(here), 0)
        tgt = (np.array(here) + np.round(np.asarray(f[0, 1:3]) * 64)).astype(int).tolist()
        assert tgt in lake
    mem, _, _ = w(mem, [[5, 5], [7, 7]], [GRASS, GRASS], [sm.COW, sm.ZOMBIE], [1.0, 1.0])
    f = sm.features(mem, jnp.array([0, 0]), 0)
    assert f[1, 0] == 1.0 and np.allclose(np.asarray(f[1, 1:3]) * 64, [5, 5])      # food = cow
    assert f[4, 0] == 1.0 and np.allclose(np.asarray(f[4, 1:3]) * 64, [7, 7])      # threat = zombie


def test_eviction_lowest_priority():
    mem = sm.init(2)
    mem, _, _ = w(mem, [[0, 0], [1, 0]], [WATER, STONE], [0, 0], [5.0, 0.1])
    mem, _, n_al = w(mem, [[2, 0]], [GRASS], [0], [1.0])
    assert int(n_al) == 1
    keys = {tuple(k) for k in np.asarray(mem["key"]).tolist()}
    assert (0, 0) in keys and (2, 0) in keys and (1, 0) not in keys


def test_codes_roundtrip():
    rng = np.random.default_rng(0)
    blk = rng.integers(0, 17, (4, 63)); mob = rng.integers(0, 5, (4, 63))
    mp = np.concatenate([np.eye(17)[blk], np.eye(5)[mob][..., 1:]], -1).reshape(4, 7, 9, 21)
    back = np.asarray(map_from_codes(codes_from_map(jnp.asarray(mp))))
    assert np.array_equal(back, mp)


def _wm_grad_norms(wm_sep):
    from organism.models.organism_net import OrgNet, place_code
    net = OrgNet(d=16, heads=2, K=2, d_h=16, wm_sep=wm_sep)
    n, k = 2, jax.random.PRNGKey(0)
    kw = dict(cells=jax.random.uniform(k, (n, 7, 9, 21)), h=jnp.zeros((n, 16)), body=jnp.ones((n, 5)), price0=jnp.zeros((n, 5)),
              theta=jnp.zeros((n, 63)), d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(jnp.zeros((n, 2), jnp.int32)),
              body_in=jnp.zeros((n, 39)), threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, 17), mf=jnp.zeros((n, 5, 5)),
              a=jnp.zeros(n, jnp.int32))
    params = net.init(k, **kw)

    def wm_loss(p):
        E = net.apply(p, kw["cells"], method=OrgNet.perceive)
        xs = net.apply(p, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode)
        E_hat, db, ach = net.apply(p, xs[-1], kw["a"], method=OrgNet.predict)
        return (E_hat ** 2).sum() + (db ** 2).sum() + (ach ** 2).sum()

    g = jax.grad(wm_loss)(params)["params"]
    return {k_: sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(v)) for k_, v in g.items()}


def test_wm_sep_blocks_world_model_gradient_to_trunk():
    shared = _wm_grad_norms(False)
    assert shared["block"] > 0 and shared["c1"] > 0                  # control: the shared block does get it
    sep = _wm_grad_norms(True)
    assert sep["block"] == 0 and sep["c1"] == 0 and sep["emb_a"] == 0 and sep["W_q"] == 0
    assert sep["block_wm"] > 0 and sep["W_E"] > 0


# --- BUILD_v6 Stage 1: backbone options, world-model skip, per-group gradient logging ---

def _net_kw(n=2):
    from organism.models.organism_net import place_code
    k = jax.random.PRNGKey(0)
    return dict(cells=jax.random.uniform(k, (n, 7, 9, 21)), h=jnp.zeros((n, 16)), body=jnp.ones((n, 5)), price0=jnp.zeros((n, 5)),
                theta=jnp.zeros((n, 63)), d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(jnp.zeros((n, 2), jnp.int32)),
                body_in=jnp.zeros((n, 39)), threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, 17), mf=jnp.zeros((n, 5, 5)),
                a=jnp.zeros(n, jnp.int32))


def test_backbone_options_shapes_and_gradient_paths():
    from organism.models.organism_net import OrgNet, flat_input
    kw = _net_kw()
    p0 = OrgNet(d=16, heads=2, K=2, d_h=16).init(jax.random.PRNGKey(0), **kw)["params"]
    assert not ({"ln_out", "flat1", "flat2"} & set(p0))              # defaults: the SPEC_v5 network, no new parameters
    assert p0["pi"]["kernel"].shape == (16, 17)
    net = OrgNet(d=16, heads=2, K=2, d_h=16, final_ln=True, pool=True, flat_skip=True)
    params = net.init(jax.random.PRNGKey(0), **kw)
    assert {"ln_out", "flat1", "flat2"} <= set(params["params"])
    assert params["params"]["pi"]["kernel"].shape == (32, 17)         # pooled readout: prefrontal token + mean cell token

    def out_sum(p, flat):
        E = net.apply(p, kw["cells"], method=OrgNet.perceive)
        xs = net.apply(p, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode, flat=flat)
        logits, vl, vg, eta, s = net.apply(p, xs, kw["body"], method=OrgNet.loop_heads)
        assert logits.shape == (2, 2, 17) and s.shape == (2, 2, 32)
        return (logits ** 2).sum() + vl.sum()

    tot = lambda v: sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(v))
    g = jax.grad(out_sum)(params, flat_input(kw["cells"], kw["body_in"]))["params"]
    assert tot(g["flat1"]) > 0 and tot(g["ln_out"]) > 0 and tot(g["c1"]) > 0
    g0 = jax.grad(out_sum)(params, None)["params"]                    # imagined steps pass no raw view: the path is skipped
    assert tot(g0["flat1"]) == 0 and tot(g0["c1"]) > 0


def _tiny_agent(**kw):
    from organism.train.organism_agent import AgentConfig, make_train
    cfg = AgentConfig(total_steps=8 * 16 * 2, n_envs=8, n_steps=16, n_minibatches=2, epochs=1, n_evals=2, eval_envs=4,
                      eval_cap=8, **kw)
    train, n_updates, _ = make_train(cfg)
    logs, evs, params = jax.jit(train)(jax.random.PRNGKey(0))
    return {k: np.asarray(v) for k, v in logs.items()}, n_updates


BARE = dict(use_memory=False, use_pi=False, use_priority=False, use_emotion=False, use_halting=False, use_curiosity=False,
            c_WM=0.0, c_a=0.0, c_lc=0.0, c_eta=0.0, t_freeze=10 ** 9)


def test_bare_skips_world_model_and_trains():
    logs, n_updates = _tiny_agent(**BARE, final_ln=True, pool=True, flat_skip=True)
    assert logs["approx_kl"].shape == (n_updates,) and np.isfinite(logs["g_total"]).all()
    assert (logs["nce"] == 0).all() and (logs["acc1"] == 0).all()     # world model inactive: no passes, no loss
    assert (logs["g_wm"] == 0).all() and (logs["g_priority"] == 0).all()
    assert (logs["g_heads"] > 0).all() and (logs["g_trunk"] > 0).all() and (logs["g_perception"] > 0).all()


def test_full_agent_trains_and_logs_groups():
    logs, n_updates = _tiny_agent(legacy_mode=True)
    assert np.isfinite(logs["nce"]).all() and (logs["nce"] > 0).all()
    assert (logs["g_wm"] > 0).all() and (logs["g_priority"] > 0).all() and np.isfinite(logs["g_total"]).all()
    assert (logs["sleep"] >= 0).all() and (logs["tau"] > 0).all()


# --- BUILD_v6 fixes (4 Oct): curiosity, value-relevant attention, planning, learned price, temperature ---

def test_disagreement_is_zero_for_identical_heads():
    from organism.models.organism_net import OrgNet
    kw = _net_kw()
    net = OrgNet(d=16, heads=2, K=2, d_h=16, n_wm_heads=3)
    params = net.init(jax.random.PRNGKey(0), **kw)
    E = net.apply(params, kw["cells"], method=OrgNet.perceive)
    xs = net.apply(params, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode)

    def dis(p):
        E_ens = net.apply(p, xs[-1], kw["a"], method=OrgNet.predict, ens=True)[3]
        z = E_ens / (jnp.linalg.norm(E_ens, axis=-1, keepdims=True) + 1e-8)
        return float(((z - z.mean(0)) ** 2).sum(-1).mean())

    assert dis(params) > 0                                              # different initial heads disagree
    same = jax.tree.map(lambda x: x, params)
    same["params"]["W_Ex0"] = same["params"]["W_E"]
    same["params"]["W_Ex1"] = same["params"]["W_E"]
    assert dis(same) < 1e-10                                            # identical heads: no curiosity


ALL_FIXES = dict(legacy_mode=True, final_ln=True, pool=True, flat_skip=True, wm_sep=True, grad_split=True, t_freeze=10 ** 9,
                 curiosity="disagree", n_wm_heads=3, cur_share=0.3, pri_value=1.0, code_head=True, plan_decode=True,
                 use_planning=True, plan_gate="adv", a_floor=0.0, T_pl=0, wm_epochs=1, n_vheads=3, price_gate="snr",
                 price_bound=True, temp_mode="fixed")


def test_all_fixes_train_and_log():
    logs, n_updates = _tiny_agent(**ALL_FIXES)
    for k in ("kappa", "cur_frac", "code_acc", "snr", "snr_ema", "planned", "I", "approx_kl", "g_total"):
        assert logs[k].shape == (n_updates,) and np.isfinite(logs[k]).all(), k
    assert (logs["planned"] > 0).any()                                  # planning switched on (gate floor 0, bandit decides)
    assert (logs["I"] > 0).all()                                        # disagreement curiosity is active
    assert np.allclose(logs["tau"], 0.407, atol=1e-6)                   # fixed temperature
    assert ((logs["code_acc"] >= 0) & (logs["code_acc"] <= 1)).all() and (logs["snr"] > 0).all()   # 2 updates: decoder still untrained
    assert logs["kappa"][-1] != 0.1                                     # the curiosity controller moved kappa


def test_value_relevance_reaches_the_priority_target():
    kw = dict(use_memory=False, use_planning=False, c_WM=0.0, use_curiosity=False, use_emotion=False)
    with_rho, _ = _tiny_agent(pri_value=1.0, **kw)
    without, _ = _tiny_agent(pri_value=0.0, **kw)
    assert (with_rho["g_priority"] > 0).all()
    # same seed and data: the priority gradient changes only if value relevance enters the target
    assert not np.allclose(with_rho["g_priority"], without["g_priority"])


def test_lr_schedule_counts_world_model_passes():
    """Stage 2 F1 bug: wm_epochs added optimizer steps the schedule did not count, so the rate went negative at 80%."""
    from organism.train.organism_agent import AgentConfig, make_train
    for wm_epochs in (0, 1, 2):
        cfg = AgentConfig(total_steps=1_000_000, wm_epochs=wm_epochs, wm_sep=True, n_wm_heads=3, curiosity="disagree")
        _, n_updates, fns = make_train(cfg)
        steps = cfg.n_minibatches * (cfg.epochs + wm_epochs)
        lr = lambda u: float(fns["lr_schedule"](u * steps))
        assert abs(lr(n_updates // 2) / cfg.lr - (1 - (n_updates // 2) / n_updates)) < 1e-6
        assert lr(n_updates - 1) > 0
        assert all(lr(u) >= 0 for u in range(n_updates, n_updates + 50))


# --- wiring fixes (4 Oct audit, checks/wiring_audit_2026-10-04.md) ---

def test_attention_gain_removed_by_layernorm_but_bias_is_not():
    from organism.models.organism_net import OrgNet
    kw = _net_kw()
    net = OrgNet(d=16, heads=2, K=1, d_h=16)
    params = net.init(jax.random.PRNGKey(0), **kw)
    E = net.apply(params, kw["cells"], method=OrgNet.perceive)
    att = jax.nn.softmax(3.0 * jax.random.normal(jax.random.PRNGKey(1), (2, 63)), -1)
    uni = jnp.full((2, 63), 1 / 63)

    def logits(E_in, bias=None):
        xs = net.apply(params, E_in, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"],
                       method=OrgNet.encode, att_bias=bias)
        return net.apply(params, xs, kw["body"], method=OrgNet.loop_heads)[0]

    gain = lambda a: E * (0.5 + 31.5 * a[..., None])
    # old path: a gain on the cell tokens does not reach the prefrontal readout after one pre-LayerNorm block
    assert float(jnp.abs(logits(gain(att)) - logits(gain(uni))).max()) < 1e-4
    # new path: the same attention as a logit bias changes the readout
    assert float(jnp.abs(logits(E, jnp.log(63 * att)) - logits(E, jnp.log(63 * uni))).max()) > 1e-4


def test_world_model_pass_moves_only_world_model():
    import optax
    from flax.training.train_state import TrainState
    from organism.train.organism_agent import AgentConfig, make_train
    _, _, fns = make_train(AgentConfig(wm_sep=True, n_wm_heads=3, curiosity="ens", code_head=True))
    net, kw = fns["net"], _net_kw()
    kw["h"] = jnp.zeros((2, 64))
    params = net.init(jax.random.PRNGKey(0), **kw)
    ts = TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(1e-3))
    ts = ts.apply_gradients(grads=jax.tree.map(jnp.ones_like, params))            # non-zero momentum everywhere
    new = fns["only_wm_moves"](ts.apply_gradients(grads=jax.tree.map(jnp.zeros_like, params)), ts)
    wm = lambda k: k in ("W_E", "W_db", "W_ach", "W_death", "W_context", "W_inventory", "block_wm") or k.startswith(("W_Ex", "W_code"))
    for k in params["params"]:
        same = all(bool((a == b).all()) for a, b in zip(jax.tree.leaves(new.params["params"][k]), jax.tree.leaves(ts.params["params"][k])))
        assert same != wm(k), k                                                 # momentum moved only the world model


WIRING = dict(ALL_FIXES, curiosity="ens", att_mode="bias", flat_gain=True, price_in="actual", wm_to_policy=True)


def test_wiring_fixes_train_and_log():
    logs, n_updates = _tiny_agent(**WIRING)
    for k in ("I", "approx_kl", "g_total", "g_priority", "snr", "nce"):
        assert logs[k].shape == (n_updates,) and np.isfinite(logs[k]).all(), k
    assert (logs["I"] >= 0).all() and (logs["g_priority"] > 0).all()


def test_world_model_token_reaches_policy_without_gradient_back():
    from organism.models.organism_net import OrgNet
    kw = _net_kw()
    net = OrgNet(d=16, heads=2, K=2, d_h=16, wm_sep=True, wm_to_policy=True)
    params = net.init(jax.random.PRNGKey(0), **kw)
    E = net.apply(params, kw["cells"], method=OrgNet.perceive)

    def pol(p):
        xs0 = net.apply(p, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode)
        tok = net.apply(p, xs0[-1], kw["a"], method=OrgNet.predict, ret_x=True)[-1]       # last step's world-model summary
        xs = net.apply(p, E, kw["place"], kw["body_in"], kw["threat3"], kw["a_prev"], kw["h"], kw["mf"], method=OrgNet.encode,
                       wm_tok=tok)
        return (net.apply(p, xs, kw["body"], method=OrgNet.loop_heads)[0] ** 2).sum()

    g = jax.grad(pol)(params)["params"]
    tot = lambda v: sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(v))
    assert tot(g["W_wm"]) > 0                       # the policy reads the token
    assert tot(g["block_wm"]) == 0                  # and sends no gradient into the world model

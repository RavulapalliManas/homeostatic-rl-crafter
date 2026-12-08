"""SPEC_v5 wrapper tests (Stage 0 v5). Run on the box: pytest -q tests/test_v5.py
Peak memory: 128 environments x 400 steps of per-step info (tens of MB)."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from organism.envs.organism_v5 import (DC_DIM, DMG_DIM, VIEW_DIM, X0, OrganismEnvV5, V5Config, enclosure,
                                       safety_step, threat_field)

NOOP = 0


def rollout(env, n, T, policy="random", seed=0, t_glob=0):
    def one(key):
        k0, k1 = jax.random.split(key)
        obs, st = env.reset(k0)

        def body(st, k):
            ka, ks = jax.random.split(k)
            a = jax.random.randint(ka, (), 0, 17) if policy == "random" else jnp.int32(NOOP)
            obs, st2, info = env.step(ks, st, a, t_glob)
            info = dict(info, dc=obs["dc"], h_before=st.env.player_health, a=a, moved_=info["moved"])
            return st2, info

        return jax.lax.scan(body, st, jax.random.split(k1, T))[1]

    out = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(seed), n))
    return jax.tree.map(lambda x: np.asarray(jnp.swapaxes(x, 0, 1)), out)


def test_shapes():
    env = OrganismEnvV5()
    obs, st = env.reset(jax.random.PRNGKey(0))
    assert obs["view"].shape == (VIEW_DIM,) and obs["body"].shape == (5,) and obs["dmg"].shape == (DMG_DIM,)
    assert obs["dc"].shape == (DC_DIM,) and obs["theta"].shape == (63,) and float(obs["body"][4]) == 1.0


def test_threat_enclosure_and_safety_planted():
    cfg = V5Config()
    mp = jnp.zeros((7, 9, 21)).at[..., 2].set(1.0)                          # all grass
    assert int(enclosure(mp)) == 0
    enclosed = mp
    for r, c in [(2, 4), (4, 4), (3, 3), (3, 5)]:
        enclosed = enclosed.at[r, c].set(jax.nn.one_hot(4, 21))              # stone
    assert int(enclosure(enclosed)) == 4
    z = mp.at[3, 4, 17].set(1.0)                                            # zombie on the organism's cell
    assert abs(float(threat_field(z, 0.0, 1.0, cfg)[X0]) - 1.0) < 1e-6
    assert abs(float(threat_field(mp, 1.0, 1.0, cfg)[X0]) - 0.3) < 1e-6       # darkness in the open
    assert float(threat_field(mp, 1.0, 0.0, cfg)[X0]) == 0.0                 # darkness in a full enclosure
    bs_open, bs_enc = 1.0, 1.0
    for _ in range(200):
        bs_open = safety_step(bs_open, 0.3, False, cfg)
        bs_enc = safety_step(bs_enc, 0.0, False, cfg)
    assert float(bs_open) == 0.0 and float(bs_enc) == 1.0


def test_damage_attribution():
    info = rollout(OrganismEnvV5(), 128, 400, seed=1)
    alive = np.cumprod(~info["done"], 0).astype(bool) | info["done"]
    drop = (info["h_before"] - info["body"][..., 0] * 9).round().astype(int)
    cr, nd, src = info["cr_dmg"], info["needs_dmg"], info["src"]
    m = alive & ~info["done"]
    assert np.all(drop[m] <= cr[m] + nd[m])                       # every lost unit is attributed (regen can offset)
    zombie = m & (src == 1)
    assert zombie.sum() > 50
    assert set(np.unique(cr[zombie])) <= {1, 2, 3, 4, 5, 6, 7}    # zombie hits cost 2, or 7 asleep (clipped at 0)
    assert (m & (cr > 0) & (src == 0)).sum() == 0


def test_predation_pressure_zero_removes_creature_damage():
    a = rollout(OrganismEnvV5(replace(V5Config(), m_pred=1.0)), 64, 300, seed=2)
    b = rollout(OrganismEnvV5(replace(V5Config(), m_pred=0.0)), 64, 300, seed=2)
    alive = np.cumprod(~a["done"] & ~b["done"], 0).astype(bool)
    h1, h0 = a["body"][..., 0] * 9, b["body"][..., 0] * 9
    assert np.all(h0[alive] >= h1[alive] - 1e-6)
    first_hit = alive & (a["cr_dmg"] > 0) & (np.cumsum(a["cr_dmg"] > 0, 0) == 1) & (a["h_before"] == 9)
    assert first_hit.sum() > 5
    assert np.allclose((h0 - h1)[first_hit], np.minimum(a["cr_dmg"][first_hit], 9 - h1[first_hit]), atol=1e-5)


def test_path_integration_error_rate():
    info = rollout(OrganismEnvV5(), 64, 300, seed=3)
    alive = np.cumprod(~info["done"], 0).astype(bool)
    err_steps = (np.diff(np.concatenate([np.zeros((1, 64)), info["pi_err"]], 0), axis=0) != 0) & alive
    assert info["pi_err"][alive].max() <= 2 and err_steps.sum() / alive.sum() < 0.005


def test_death_context_and_causes():
    env = OrganismEnvV5(replace(V5Config(), max_timesteps=120))
    info = rollout(env, 64, 600, seed=4)
    done, cause, dc = info["done"], info["cause"], info["dc"]
    assert np.all(cause[info["died"]] > 0) and np.all(cause[info["timeout"]] == 8)
    t, e = np.nonzero(done[:-1])
    assert len(t) > 50
    nxt = dc[t, e]                                               # obs after the done step = first obs of the next life
    assert np.all(nxt[:, :10].argmax(-1) == cause[t, e])
    assert np.allclose(nxt[:, 10], np.minimum(info["ep_length"][t, e] / 1000.0, 3.0))
    assert np.all(dc[0, :, 0] == 1.0)                            # first life


def test_sparse_and_health_floor():
    env = OrganismEnvV5(replace(V5Config(), dense=False, health_floor=True, max_timesteps=300))
    info = rollout(env, 64, 700, seed=5)
    assert info["died"].sum() == 0 and info["timeout"].sum() > 0
    assert np.all(info["r_loc"] == 0.0)
    env = OrganismEnvV5(replace(V5Config(), dense=False))
    info = rollout(env, 64, 700, seed=5)
    assert info["died"].sum() > 0 and np.all(info["r_loc"][~info["died"]] == 0.0)
    assert np.allclose(info["r_loc"][info["died"]], 0.99 * -500.0)


def test_action_costs():
    """Eight move actions from a full body with c_move = 1 energy unit: energy falls by exactly 8
    (native energy drain needs 31 awake steps per unit, so none occurs in 8 steps)."""
    env = OrganismEnvV5(replace(V5Config(), c_move=1.0))

    def one(key):
        k0, k1 = jax.random.split(key)
        _, st = env.reset(k0)
        def body(st, k):
            ka, ks = jax.random.split(k)
            _, st, info = env.step(ks, st, jax.random.randint(ka, (), 1, 5))
            return st, (info["body"][3], info["moved"], info["done"])
        return jax.lax.scan(body, st, jax.random.split(k1, 8))[1]

    e, moved, done = map(np.asarray, jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(6), 64)))
    ok = ~done.any(1)
    assert ok.sum() > 50 and moved[ok].all()
    np.testing.assert_allclose(9 - e[ok, -1] * 9, 8.0, atol=1e-5)


def test_development_subsidy_slows_drain():
    base = rollout(OrganismEnvV5(), 32, 150, policy="noop", seed=7)
    dev = rollout(OrganismEnvV5(replace(V5Config(), development=True)), 32, 150, policy="noop", seed=7)
    alive = np.cumprod(~base["done"] & ~dev["done"], 0).astype(bool)
    last = alive.sum(0) - 1
    f_base = base["body"][last, np.arange(32), 1]
    f_dev = dev["body"][last, np.arange(32), 1]
    assert np.mean(f_dev) > np.mean(f_base)


# --- BUILD_v6 Stage 0: step-size logging, saved parameters, inventory input (Line A) ---

def test_lineA_logs_step_size_and_takes_inventory():
    import jax
    import jax.numpy as jnp
    from organism.envs.organism_v5 import OrganismEnvV5
    from organism.train.ppo_v5 import LineAV5Config, make_train
    obs, _ = OrganismEnvV5().reset(jax.random.PRNGKey(0))
    assert obs["inv"].shape == (12,) and obs["view"].shape == (1329,)          # inventory is a separate key, not in the view
    sizes = {}
    for inv in (False, True):
        cfg = LineAV5Config(total_steps=8 * 16 * 2, n_envs=8, n_steps=16, n_minibatches=2, epochs=1, n_evals=2, eval_envs=4,
                            eval_cap=8, use_inventory=inv)
        train, n_updates = make_train(cfg)
        logs, evs, params = jax.jit(train)(jax.random.PRNGKey(0))
        assert logs["approx_kl"].shape == (n_updates,) and bool(jnp.isfinite(logs["gnorm"]).all())
        assert bool(((logs["clipfrac"] >= 0) & (logs["clipfrac"] <= 1)).all()) and bool((logs["approx_kl"] >= 0).all())
        sizes[inv] = max(x.shape[0] for x in jax.tree.leaves(params) if x.ndim == 2)   # widest input layer
    assert sizes[True] == sizes[False] + 12

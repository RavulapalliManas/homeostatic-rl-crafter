"""Stage 0 acceptance tests (SPEC_v3.md section 10). Run on the box: pytest -q tests/test_stage0.py

Peak memory: the largest batch is 256 environments x 300 steps of per-step info (a few MB) plus the
Craftax states (256 x ~40 KB). Well under 2 GB of GPU memory.
"""
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organism.body.drive import UNIT, achievement_pay, drive, price, zeta_update
from organism.envs.craftax_wrappers import (
    BODY, MAP_END, ORGANISM_OBS_DIM, TAIL, OrganismConfig, OrganismEnv, subsidy_amount)
from organism.envs.failure import failure_step
from organism.eval.crafter_metrics import crafter_score, success_rates
from organism.models import map_memory as mm

REF = os.path.expanduser("~/organism/ref")
RESULTS = os.path.expanduser("~/organism/results/stage0")
os.makedirs(RESULTS, exist_ok=True)
NOOP = 0


def rollout(env, n_envs, T, policy, seed=0, extra_cost=0.0):
    """policy: 'noop' or 'random'. Returns stacked per-step info (T, n_envs, ...)."""
    def one(key):
        k0, k1 = jax.random.split(key)
        _, st = env.reset(k0)

        def body(st, k):
            ka, ks = jax.random.split(k)
            a = jnp.int32(NOOP) if policy == "noop" else jax.random.randint(ka, (), 0, 17)
            _, st, info = env.step(ks, st, a, extra_cost)
            return st, info

        _, infos = jax.lax.scan(body, st, jax.random.split(k1, T))
        return infos

    infos = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    return jax.tree.map(lambda x: np.asarray(jnp.swapaxes(x, 0, 1)), infos)


# ---------------------------------------------------------------- metrics
def test_metrics_match_reference():
    sys.path.insert(0, REF)
    import common as ref
    out = {}
    for name in ["crafter_reward-ppo.json", "crafter_reward-human.json"]:
        runs = ref.load_runs([f"{REF}/{name}"], 1e6)
        percents, methods, seeds, tasks = ref.compute_success_rates(runs, 1e6)
        ref_scores = ref.compute_scores(percents)[0]
        ours = np.full((len(seeds), len(tasks)), np.nan)
        for run in runs:
            n = (np.array(run["xs"]) <= 1e6).sum()
            A = np.stack([np.array(run[t][:n]) for t in tasks], 1)
            ours[seeds.index(run["seed"])] = success_rates(A)
        our_scores = crafter_score(ours)
        np.testing.assert_allclose(our_scores, ref_scores, rtol=1e-12)
        out[name] = dict(n_seeds=len(seeds), score_mean=float(np.nanmean(our_scores)), score_std=float(np.nanstd(our_scores)))
    json.dump(out, open(f"{RESULTS}/metrics_reference.json", "w"), indent=1)
    assert abs(out["crafter_reward-ppo.json"]["score_mean"] - 4.6) < 0.05
    assert abs(out["crafter_reward-human.json"]["score_mean"] - 50.5) < 0.05


# ---------------------------------------------------------------- observation
def test_observation_slicing():
    eo, es = OrganismEnv(OrganismConfig()), OrganismEnv(OrganismConfig(track="standard"))
    key = jax.random.PRNGKey(3)
    (obs_o, b), _ = eo.reset(key)
    (obs_s, _), _ = es.reset(key)
    assert obs_o.shape == (ORGANISM_OBS_DIM,) == (1329,) and obs_s.shape == (1345,)
    np.testing.assert_array_equal(np.asarray(obs_o), np.concatenate([obs_s[:MAP_END], obs_s[TAIL]]))
    np.testing.assert_allclose(np.asarray(obs_s[BODY]) * 10 / 9, np.asarray(b), atol=1e-3)


# ---------------------------------------------------------------- exact events
def test_events_match_game_and_detect_repeats():
    env = OrganismEnv(OrganismConfig(track="standard"))
    base, params = env.base, env.params
    T, N = 300, 256

    def one(key):
        k0, k1 = jax.random.split(key)
        _, st = env.reset(k0)

        def body(c, k):
            st, sb, alive = c
            ka, ks = jax.random.split(k)
            a = jax.random.randint(ka, (), 0, 17)
            k_step, _ = jax.random.split(ks)
            _, sb2, r_b, d_b, _ = base.step_env(k_step, sb, a, params)
            wood0, drink0 = st.env.inventory.wood, st.env.player_drink
            _, st2, info = env.step(ks, st, a)
            same = (jnp.all(sb2.player_position == info["position"]) & (r_b == info["r_std"])
                    & jnp.all(sb2.achievements == info["ep_achievements"]) & (sb2.player_health == st2.env.player_health)
                    | info["done"])
            rec = dict(alive=alive, same=same, repeat=jnp.sum(info["events"] & ~info["first"]),
                       wood_ev=info["events"][0] & (wood0 < 9) & ~info["done"], wood_inc=(st2.env.inventory.wood > wood0) & ~info["done"],
                       drink_ev=info["events"][4] & (drink0 < 9))
            return (st2, sb2, alive & ~d_b), rec

        _, recs = jax.lax.scan(body, (st, st.env, jnp.bool_(True)), jax.random.split(k1, T))
        return recs

    r = jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(1), N)))
    alive = r["alive"]
    mismatches = int((~r["same"] & alive).sum())
    n_cmp = int(alive.sum())
    wood_ev, wood_inc = int((r["wood_ev"] & alive).sum()), int((r["wood_inc"] & alive).sum())
    out = dict(steps_compared=n_cmp, mismatches=mismatches, repeat_events=int((r["repeat"] * alive).sum()),
               collect_wood_events=wood_ev, wood_increments=wood_inc)
    json.dump(out, open(f"{RESULTS}/events_exact.json", "w"), indent=1)
    assert mismatches == 0 and n_cmp > 10000
    assert wood_ev == wood_inc and wood_ev > 0
    assert out["repeat_events"] > 0


# ---------------------------------------------------------------- drain and pressure
def _slopes(units, alive):
    """Least-squares slope of a staircase per env, over the segment before it hits 0 or the env dies."""
    out = []
    for e in range(units.shape[1]):
        u = units[:, e]
        stop = np.argmax((u <= 0) | ~alive[:, e]) if ((u <= 0) | ~alive[:, e]).any() else len(u)
        if stop >= 60:
            t = np.arange(stop)
            out.append(np.polyfit(t, u[:stop], 1)[0])
    return np.array(out)


def test_native_drain_and_pressure():
    T, N = 300, 64
    res = {}
    for m in (0.5, 1.0, 2.0):
        info = rollout(OrganismEnv(OrganismConfig(pressure=m)), N, T, "noop", seed=2)
        alive = np.cumprod(~info["done"], 0).astype(bool)
        body = info["body"] * 9
        res[m] = {}
        for k, name, native in ((1, "food", 1 / 26), (2, "drink", 1 / 21), (3, "energy", 1 / 31)):
            s = _slopes(body[:, :, k], alive)
            res[m][name] = dict(rate=float(-s.mean()), expected=m * native, ratio=float(-s.mean() / (m * native)), n_envs=len(s))
    json.dump({str(k): v for k, v in res.items()}, open(f"{RESULTS}/native_drain.json", "w"), indent=1)
    for m, d in res.items():
        for name, v in d.items():
            assert v["n_envs"] >= 20, (m, name, v)
            assert abs(v["ratio"] - 1) < 0.12, (m, name, v)


def test_accumulators_bounded_under_scripted_policies():
    for policy in ("noop", "random"):
        info = rollout(OrganismEnv(OrganismConfig(pressure=2.0, c_learn=0.02)), 32, 1000, policy, seed=4, extra_cost=0.05)
        assert np.all(np.abs(info["acc"]) < 1.0 + 1e-6)
        assert np.all((info["body"] >= 0) & (info["body"] <= 1))


# ---------------------------------------------------------------- death value
def test_death_value_once_per_life_and_never_on_timeout():
    env = OrganismEnv(OrganismConfig(max_timesteps=150))
    info = rollout(env, 128, 1500, "random", seed=5)
    died, timeout, dt = info["died"], info["timeout"], info["death_term"]
    assert died.sum() > 0 and timeout.sum() > 0
    assert np.all((dt != 0) == died)
    assert np.all(dt[timeout] == 0)
    np.testing.assert_allclose(dt[died], 0.99 * -400.0, rtol=1e-6)


# ---------------------------------------------------------------- habituation
def test_habituation_bound():
    n = jnp.arange(0, 2000)
    pay = np.asarray(achievement_pay(n, 1.0, 0.2, 0.7))
    assert pay[0] == 1.0
    assert pay.sum() <= 1.2 + 1e-6
    assert np.all(np.diff(pay[1:]) <= 0)


# ---------------------------------------------------------------- subsidy
def test_subsidy_schedule_and_action_independence():
    cfg = OrganismConfig(subsidy=True, t_wean=300.0, n_sub=50)
    t = jnp.arange(0, 1000)
    amt = np.asarray(jax.vmap(lambda x: subsidy_amount(x, cfg))(t))
    on = np.any(amt > 0, 1)
    assert np.all(on == ((np.arange(1000) % 50 == 0) & (np.arange(1000) > 0)))
    tops = amt[on][:, 0]
    assert np.all(np.diff(tops) < 0)
    env = OrganismEnv(cfg)
    a = rollout(env, 16, 600, "noop", seed=6)
    b = rollout(env, 16, 600, "random", seed=6)
    alive = np.cumprod(~a["done"], 0).astype(bool)[..., None] & np.cumprod(~b["done"], 0).astype(bool)[..., None]
    np.testing.assert_array_equal(a["sub_added"] * alive, b["sub_added"] * alive)
    assert np.all(a["body"] <= 1.0)


# ---------------------------------------------------------------- failure integrator
def test_failure_integrator():
    def run(events):
        u, r, spikes = 0.0, 0, []
        for f in events:
            u, s, r = failure_step(u, float(f), r, 200.0, 3.0, 100)
            spikes.append(bool(s))
        return np.array(spikes)

    iso = np.zeros(3000); iso[::300] = 1
    assert not run(iso).any()
    # u_thresh 3 with tau 200: three events in a row reach 2.985, the fourth crosses 3.
    clus = np.zeros(50); clus[10:14] = 1
    s = run(clus)
    assert s.sum() == 1 and s[13]
    cont = np.ones(250)
    s = run(cont)
    idx = np.flatnonzero(s)
    assert len(idx) >= 2 and np.all(np.diff(idx) >= 100)


# ---------------------------------------------------------------- price
def test_price_planted_value_function():
    w = jnp.ones(4)
    V = lambda b: -10.0 * jnp.sum((1 - b) ** 2)
    b = jnp.array([1.0, 5 / 9, 0.0, 2 / 9])
    pi = np.asarray(price(V, b, w, 2.0, 0.99, 1.0))
    e = np.eye(4) * UNIT
    want = [V(b) - V(b - e[0]), V(b) - V(b - e[1]), V(b + e[2]) - V(b), V(b) - V(b - e[3])]
    np.testing.assert_allclose(pi, np.maximum(np.array(want), 0), rtol=1e-5)
    pi0 = np.asarray(price(V, b, w, 2.0, 0.99, 0.0))
    D = lambda x: float(drive(x, w, 2.0))
    np.testing.assert_allclose(pi0[1], (D(b - e[1]) - D(b)) / 0.01, rtol=1e-4)
    z = 0.0
    for snr in [0.5, 2.0, 1.5, 3.5, 0.0]:
        z2 = float(zeta_update(z, snr))
        assert z2 >= z
        z = z2
    assert z == 1.0


# ---------------------------------------------------------------- map memory
WATER, GRASS, COW = 3, 1, 1


def _write(mem, cell, block, mob=mm.UNKNOWN, t=0):
    return mm.map_write(mem, jnp.array([cell]), jnp.array([block]), jnp.array([mob]), t, jnp.array([True]))


def test_map_memory_planted():
    mem = _write(_write(mm.map_init(), (10, 10), WATER), (11, 10), GRASS)
    assert int(mm.read_by_place(mem, jnp.array([10, 10]))[0]) == WATER
    assert int(mm.read_by_place(mem, jnp.array([11, 10]))[0]) == GRASS
    assert int(mm.read_by_place(mem, jnp.array([30, 30]))[0]) == mm.UNKNOWN
    lake1 = [(10 + i % 4, 10 + i // 4) for i in range(10)]
    lake2 = [(50 + i % 4, 30 + i // 4) for i in range(10)]
    mem = mm.map_init()
    for c in lake1 + lake2:
        mem = _write(mem, c, WATER)
    for here, lake in (((12, 12), lake1), ((49, 29), lake2)):
        off, dist = mm.read_nearest(mem["block"], jnp.array(here), WATER, 1)
        assert tuple(int(v) for v in np.array(here) + np.asarray(off[0])) in lake
    mem = _write(mm.map_init(), (40, 0), WATER)
    off, _ = mm.read_nearest(mem["block"], jnp.array([0, 0]), WATER, 1)
    assert tuple(int(v) for v in off[0]) == (40, 0)
    mem = _write(mm.map_init(), (3, 4), GRASS, COW, t=5)
    blk, mob, ts = mm.read_by_place(mem, jnp.array([3, 4]))
    assert int(mob) == COW and int(ts) == 5
    off, dist = mm.read_nearest(mem["block"], jnp.array([0, 0]), 99, 1)
    assert int(dist[0]) == np.iinfo(np.int32).max
    bad = 0
    for x0 in range(64):
        rel = np.arange(64) - x0
        un = np.asarray(mm.unwrap(mm.table_index(jnp.array(rel))))
        bad += int((un != rel).sum())
    assert bad == 0


def test_path_integration_with_blocked_moves():
    env = OrganismEnv(OrganismConfig(track="standard"))
    info = rollout(env, 32, 400, "random", seed=7)
    pos = info["position"]
    alive = np.cumprod(~info["done"], 0).astype(bool)
    blocked = moved = 0
    for e in range(pos.shape[1]):
        n = int(alive[:, e].sum())
        cell = np.zeros(2, int)
        start = np.array([32, 32])
        prev = start
        for t in range(n):
            delta = pos[t, e] - prev
            assert np.abs(delta).sum() <= 1
            cell = np.asarray(mm.integrate(jnp.array(cell), jnp.array(delta)))
            assert np.array_equal(cell, pos[t, e] - start)
            moved += int(np.abs(delta).sum() == 1)
            prev = pos[t, e]
    assert moved > 100


def test_write_mask_falls_with_price():
    m = jnp.linspace(0.0, 1.0, 1000)
    c = jnp.array([0.0, 0.3, 0.3, 0.4])
    counts = [int(mm.write_mask(m, 0.5, jnp.full(4, p), c, 1.0).sum()) for p in (0.1, 0.5, 1.0, 2.0)]
    assert counts == sorted(counts, reverse=True) and counts[0] > counts[-1]

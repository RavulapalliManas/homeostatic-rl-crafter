"""Tests for the life log of drive_reward.py. Expected values come from the game rules, not from drive_reward.py.

Game rules (craftax 1.4.5, craftax_classic/game_logic.py): a zombie at distance 1 with cooldown 0 takes 2 health, or
7 from a sleeping player; the needs rule takes 1 health when the recover counter falls below -15; the recovery gives
1 health when the counter rises above 25; a life ends on lava, at health 0 or below, and at the step limit.

Test 1  known answers on hand-built game states, 9 cases.
Test 2  the replay of drive_reward.replay_to_mobs, continued to the end of the step with the functions of the game,
        equals the state of the game on every step of random play. A wrong key path or a wrong stage order moves a
        mob to another cell and fails this test. The test needs hits and life ends to have power, and asserts them.
Test 3  life_stats on hand-built arrays.
Test 4  through the ITC wrappers: an environment with the life log gives the same observations, rewards and life
        ends as one with no life log, and rollout_stats counts one cause for each life end.
Test 5  the flag --life_log=True, read by the parser of train.py. Needs the ITC folder with both patches.

  python test_life_log.py --itc /path/to/Identifiable-Token-Correspondence/crafter_and_craftax

Memory: at most 16 environments; under 4 GB of host RAM with the JAX CPU backend.
"""
import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

import drive_reward as dr

NAME = "Craftax-Classic-Pixels-v1"


def raw_env(life_log):
    from craftax import craftax_env
    env = craftax_env.make_craftax_env_from_name(NAME, auto_reset=True)
    if life_log:
        dr.install_life_log(env)
    return env, env.default_params


def no_mobs(st):
    off = lambda m: m.replace(mask=jnp.zeros_like(m.mask))
    return st.replace(zombies=off(st.zombies), skeletons=off(st.skeletons), arrows=off(st.arrows))


def with_zombie(st):
    z = st.zombies
    return st.replace(zombies=z.replace(
        position=z.position.at[0].set(st.player_position + jnp.array([1, 0])), mask=z.mask.at[0].set(True),
        attack_cooldown=z.attack_cooldown.at[0].set(0), health=z.health.at[0].set(5)))


def test_1_known_answers():
    from craftax.craftax_classic.constants import DIRECTIONS, Action, BlockType
    env, params = raw_env(True)
    _, st = env.reset(jax.random.PRNGKey(1), params)
    st = no_mobs(st)
    step = jax.jit(lambda s, a: env.step_env(jax.random.PRNGKey(7), s, a, params))
    noop = Action.NOOP.value
    target = st.player_position + DIRECTIONS[Action.RIGHT.value]
    cases = {
        # name: (state, action, done, cause, creature loss, needs loss, recover gain, health after)
        "no damage": (st, noop, False, "none", 0, 0, 0, 9),
        "zombie hit, awake, health 9": (with_zombie(st), noop, False, "none", 2, 0, 0, 7),
        "zombie hit, awake, health 2": (with_zombie(st.replace(player_health=2)), noop, True, "creature", 2, 0, 0, 0),
        "zombie hit, asleep, health 7": (with_zombie(st.replace(player_health=7, is_sleeping=True, player_energy=5)),
                                         noop, True, "creature", 7, 0, 0, 0),
        "lava": (st.replace(map=st.map.at[target[0], target[1]].set(BlockType.LAVA.value)), Action.RIGHT.value,
                 True, "lava", 0, 0, 0, 9),
        "needs rule, health 1": (st.replace(player_food=0, player_recover=-15.0, player_health=1), noop,
                                 True, "needs", 0, 1, 0, 0),
        "zombie hit and needs rule, health 2": (
            with_zombie(st.replace(player_food=0, player_recover=-15.0, player_health=2)), noop,
            True, "creature", 2, 1, 0, -1),
        "recovery": (st.replace(player_recover=25.0, player_health=5), noop, False, "none", 0, 0, 1, 6),
        "step limit": (st.replace(timestep=params.max_timesteps - 1), noop, True, "time", 0, 0, 0, 9),
    }
    for name, (s, a, done, cause, creature, needs, gain, health) in cases.items():
        _, new, _, d, info = step(s, jnp.int32(a))
        got = (bool(d), dr.CAUSES[int(info["Life/cause"])], float(info["Life/creature_loss"]),
               float(info["Life/needs_loss"]), float(info["Life/recover_gain"]), int(new.player_health))
        assert got == (done, cause, float(creature), float(needs), float(gain), health), (name, got)
        assert float(info["Life/early_loss"]) == 0.0, name
        assert abs(float(info["Life/light"]) - float(s.light_level)) < 1e-6, name
    return len(cases)


def test_2_replay_equals_game():
    from craftax.craftax_classic import game_logic as gl
    n, steps = 16, 500
    env, params = raw_env(True)
    static = env.static_env_params
    n_actions = env.action_space(params).n
    fields = ("map", "player_position", "player_direction", "player_health", "player_food", "player_drink",
              "player_energy", "is_sleeping", "player_recover", "player_hunger", "player_thirst", "player_fatigue",
              "inventory", "zombies", "cows", "skeletons", "arrows", "arrow_directions", "growing_plants_positions",
              "growing_plants_age", "growing_plants_mask", "achievements")

    def one(key, st):
        ka, ks, kr = jax.random.split(key, 3)
        action = jax.random.randint(ka, (), 0, n_actions)
        _, new, _, done, info = env.step_env(ks, st, action, params)
        act, _, mobs, k2 = dr.replay_to_mobs(ks, st, action, params, static)
        k2, k = jax.random.split(k2)
        s = gl.spawn_mobs(mobs, k, params, static)
        s = gl.update_plants(s, static)
        s = gl.update_player_intrinsics(s, act)
        s = gl.cap_inventory(s)
        pairs = zip(jax.tree_util.tree_leaves([getattr(s, f) for f in fields]),
                    jax.tree_util.tree_leaves([getattr(new, f) for f in fields]))
        same = jnp.all(jnp.array([jnp.all(a == b) for a, b in pairs]))
        late = new.player_health - mobs.player_health
        _, fresh = env.reset_env(kr, params)
        nxt = jax.tree_util.tree_map(lambda x, y: jax.lax.select(done, x, y), fresh, new)
        return nxt, (same, done, info["Life/cause"], info["Life/creature_loss"], info["Life/early_loss"], late)

    fn = jax.jit(jax.vmap(one))
    key = jax.random.PRNGKey(3)
    key, k = jax.random.split(key)
    _, st = jax.vmap(lambda q: env.reset_env(q, params))(jax.random.split(k, n))
    rows = []
    for _ in range(steps):
        key, k = jax.random.split(key)
        st, out = fn(jax.random.split(k, n), st)
        rows.append([np.asarray(x) for x in out])
    same, done, cause, creature, early, late = (np.stack([r[i] for r in rows]) for i in range(6))
    assert same.all(), f"{int((~same).sum())} of {same.size} steps differ from the game"
    assert (early == 0).all()
    assert set(np.unique(late)) <= {-1, 0, 1}, np.unique(late)
    assert set(np.unique(creature)) <= {0.0, 2.0, 4.0, 6.0, 7.0, 9.0, 11.0}, np.unique(creature)
    assert ((cause > 0) == done).all()
    hits, ends = int((creature > 0).sum()), int(done.sum())
    assert hits >= 20 and ends >= 10, (hits, ends)
    by_cause = {c: int(((cause == i) & done).sum()) for i, c in enumerate(dr.CAUSES) if i > 0}
    assert by_cause["other"] == 0, by_cause
    return same.size, hits, ends, by_cause


def test_3_life_stats():
    # 2 environments x 3 steps. Life ends: environment 0 at step 3 (creature, asleep, dark, age 160, hit of 7);
    # environment 1 at step 2 (needs, awake, light, age 40, with an empty bar).
    info = {
        "returned_episode": [[0, 0], [0, 1], [1, 0]],
        "Life/cause": [[0, 0], [0, 2], [1, 0]],
        "Life/creature_loss": [[2, 0], [0, 0], [7, 0]],
        "Life/needs_loss": [[0, 1], [0, 1], [0, 0]],
        "Life/recover_gain": [[0, 0], [1, 0], [0, 0]],
        "Life/early_loss": [[0, 0], [0, 0], [0, 0]],
        "Life/light": [[0.9, 0.9], [0.4, 0.9], [0.3, 0.9]],
        "Body/sleeping": [[0, 0], [1, 0], [1, 0]],
        "Body/empty_bar": [[0, 1], [0, 1], [0, 0]],
        "Body/age": [[158, 38], [159, 39], [160, 0]],
    }
    arr = {k: np.asarray(v, np.float32) for k, v in info.items()}
    g = lambda k: np.asarray(arr[k], np.float64)
    which = np.digitize(g("Body/age"), dr.AGE_EDGES) - 1
    out = dr.life_stats(g, g("returned_episode") > 0, which, len(dr.AGE_EDGES))
    assert out["life_creature_loss_sum"] == 9.0 and out["life_needs_loss_sum"] == 2.0
    assert out["life_recover_gain_sum"] == 1.0 and out["life_early_loss_sum"] == 0.0
    assert out["age_creature_loss_sum"] == [0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0]
    assert out["age_needs_loss_sum"] == [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert out["dark_steps"] == 2 and out["dark_asleep_steps"] == 2
    assert out["end_cause"] == [0, 1, 1, 0, 0, 0]
    assert out["end_cause_asleep"] == [0, 1, 0, 0, 0, 0]
    assert out["end_cause_dark"] == [0, 1, 0, 0, 0, 0]
    assert out["end_cause_empty_bar"] == [0, 0, 1, 0, 0, 0]
    assert out["end_age_cause"][3] == [0, 1, 0, 0, 0, 0] and out["end_age_cause"][0] == [0, 0, 1, 0, 0, 0]
    assert sum(sum(r) for r in out["end_age_cause"]) == 2
    assert out["end_hit_7_or_more"] == 1 and out["end_needs_loss"] == 1


def test_4_wrappers(itc):
    sys.path.insert(0, itc)
    from env.wrapper import AutoResetEnvWrapper, BatchEnvWrapper, LogWrapper
    n, steps = 8, 300
    envs = {}
    for flag in (False, True):
        env, params = raw_env(flag)
        n_actions = env.action_space(params).n
        envs[flag] = BatchEnvWrapper(AutoResetEnvWrapper(LogWrapper(env)), n)
    key = jax.random.PRNGKey(5)
    key, k = jax.random.split(key)
    obs, state = {}, {}
    for flag in envs:
        obs[flag], state[flag] = envs[flag].reset(k, params)
    assert bool(jnp.all(obs[False] == obs[True]))
    infos = []
    for _ in range(steps):
        key, ka, ks = jax.random.split(key, 3)
        action = jax.random.randint(ka, (n,), 0, n_actions)
        out = {}
        for flag in envs:
            before = dr.body_of(state[flag])
            o, state[flag], r, d, info = envs[flag].step(ks, state[flag], action, params)
            _, info = dr.apply(r, d, info, before, dr.body_of(state[flag]), "plain", 0.0)
            out[flag] = (o, r, d, info)
        for i in range(3):
            assert bool(jnp.all(out[False][i] == out[True][i])), "the life log changed the environment"
        assert not any(k.startswith("Life/") for k in out[False][3])
        assert out[True][3]["Life/cause"].shape == (n,)
        infos.append(out)
    stack = lambda flag: {k: np.stack([np.asarray(o[flag][3][k]) for o in infos]) for k in infos[0][flag][3]}
    off, on = dr.rollout_stats(stack(False)), dr.rollout_stats(stack(True))
    assert all(on[k] == v for k, v in off.items()), "the life log changed an earlier body value"
    assert "end_cause" not in off
    assert on["episode_ends"] >= 5, on["episode_ends"]
    assert sum(on["end_cause"]) == on["episode_ends"] and on["end_cause"][0] == 0, on["end_cause"]
    assert sum(on["end_cause_empty_bar"]) == int(off["end_empty_bar_sum"])
    assert on["life_early_loss_sum"] == 0.0
    return on["episode_ends"], dict(zip(dr.CAUSES, on["end_cause"]))


def test_5_flag(itc):
    import pyrallis
    if itc not in sys.path:
        sys.path.insert(0, itc)
    from configs import TrainConfig
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline_repro", "mfrl_dedieu.yaml")
    parse = lambda *a: pyrallis.parse(config_class=TrainConfig, config_path=base, args=["--seed=20", *a])
    assert parse().life_log is False
    assert parse("--life_log=True").life_log is True
    assert parse("--life_log=True", "--drive_mode=own", "--drive_weight=1.0").drive_mode == "own"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--itc", required=True, help="folder crafter_and_craftax of the ITC repository, with both patches")
    itc = os.path.abspath(ap.parse_args().itc)
    print(f"test 1: {test_1_known_answers()} known answers")
    size, hits, ends, by_cause = test_2_replay_equals_game()
    print(f"test 2: {size} steps equal the game; {hits} steps with a creature hit; {ends} life ends {by_cause}")
    test_3_life_stats()
    ends, causes = test_4_wrappers(itc)
    print(f"test 4: {ends} life ends through the wrappers {causes}")
    test_5_flag(itc)
    print("5 of 5 life-log tests passed")

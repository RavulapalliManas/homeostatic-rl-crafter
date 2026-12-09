"""Known-answer tests for drive_reward.py. Every expected value was computed by hand, not by drive_reward.py.

Tests 1 to 5 use hand-built arrays. Tests 6 and 7 run the real Craftax-Classic environment through the ITC wrappers
on the CPU. Test 8 reads the flags of each arm with the parser of train.py. Tests 6 to 8 need the path of the ITC
folder, and test 8 needs that folder with both patches:

  python test_drive_reward.py --itc /path/to/Identifiable-Token-Correspondence/crafter_and_craftax

Without --itc the script fails: a run without the environment tests is not a full test run.
Memory: 8 environments, 100 steps; under 2 GB of host RAM with the JAX CPU backend. Time: about 3 minutes of compile.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

import drive_reward as dr


def body(food, drink, energy, health=None, sleeping=None, age=None):
    n = len(food)
    return {"food": jnp.asarray(food, jnp.int32), "drink": jnp.asarray(drink, jnp.int32),
            "energy": jnp.asarray(energy, jnp.int32),
            "health": jnp.asarray(health if health is not None else [9] * n, jnp.int32),
            "sleeping": jnp.asarray(sleeping if sleeping is not None else [False] * n),
            "age": jnp.asarray(age if age is not None else [0] * n, jnp.int32)}


def close(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=0, atol=tol)


def test_1_drive():
    # Full bars: every term is (1 - 9/9)^2 = 0.                                  D = 0
    # Empty bars: every term is (1 - 0/9)^2 = 1.                                 D = 3
    # Bars 6, 5, 6: (3/9)^2 + (4/9)^2 + (3/9)^2 = (9 + 16 + 9) / 81.             D = 34/81
    # Health is not in the drive: health 1 with full bars still gives 0.
    b = body([9, 0, 6, 9], [9, 0, 5, 9], [9, 0, 6, 9], health=[9, 9, 9, 1])
    assert close(dr.drive(b), [0.0, 3.0, 34.0 / 81.0, 0.0]), dr.drive(b)


def test_2_own_term():
    # One point of food lost from full: D goes from 0 to (1/9)^2.                term = -1/81
    # A cow at food 3 fills the bar: D goes from (6/9)^2 to 0.                   term = +36/81
    # One drink at drink 0: D goes from 1 to (8/9)^2 = 64/81.                    term = +17/81
    # The same change as the cow on the last step of a life pays nothing.        term = 0
    before = body([9, 3, 9, 3], [9, 9, 0, 9], [9, 9, 9, 9])
    after = body([8, 9, 9, 9], [9, 9, 1, 9], [9, 9, 9, 9])
    done = jnp.asarray([False, False, False, True])
    assert close(dr.own_term(before, after, done), [-1.0 / 81, 36.0 / 81, 17.0 / 81, 0.0])


def test_3_modes():
    own = jnp.asarray([0.25, -0.5, 1.0, 0.0], jnp.float32)
    # plain: nothing. own: weight * own. yoked: environment i receives the term of environment i - 1, and
    # environment 0 receives the term of the last environment.
    assert close(dr.added_term(own, "plain", 0.0), [0, 0, 0, 0])
    assert close(dr.added_term(own, "own", 2.0), [0.5, -1.0, 2.0, 0.0])
    assert close(dr.added_term(own, "yoked", 2.0), [0.0, 0.5, -1.0, 2.0])
    # The yoked sum over the environments equals the own sum: a shift moves the values and keeps their total.
    assert close(dr.added_term(own, "yoked", 2.0).sum(), dr.added_term(own, "own", 2.0).sum())
    for mode, weight in (("plain", 1.0), ("own", 0.0), ("yoked", 0.0), ("other", 1.0), ("off", 0.0), (False, 0.0)):
        try:
            dr.check_arm(mode, weight)
        except ValueError:
            continue
        raise AssertionError(f"check_arm accepted {mode!r} with weight {weight}")
    for mode, weight in (("plain", 0.0), ("own", 1.0), ("yoked", 1.0)):
        dr.check_arm(mode, weight)


def test_4_apply():
    before = body([9, 3, 0], [9, 9, 4], [9, 9, 9], health=[9, 5, 2], sleeping=[False, True, False], age=[0, 120, 499])
    after = body([8, 9, 0], [9, 9, 5], [9, 9, 9])
    done = jnp.asarray([False, False, False])
    game = jnp.asarray([1.0, -0.1, 0.0], jnp.float32)
    info = {"returned_episode_returns": jnp.asarray([7.0, 8.0, 9.0], jnp.float32)}
    # Own terms: -1/81; +36/81; drink 4 to 5: (5/9)^2 - (4/9)^2 = 9/81.
    own = [-1.0 / 81, 36.0 / 81, 9.0 / 81]
    r_off, i_off = dr.apply(game, done, info, before, after, "plain", 0.0)
    r_own, i_own = dr.apply(game, done, info, before, after, "own", 1.0)
    r_yok, i_yok = dr.apply(game, done, info, before, after, "yoked", 1.0)
    assert r_off is game                                          # the reward object itself: nothing was added
    assert close(r_own, [1.0 - 1.0 / 81, -0.1 + 36.0 / 81, 9.0 / 81])
    assert close(r_yok, [1.0 + 9.0 / 81, -0.1 - 1.0 / 81, 36.0 / 81])
    for i in (i_off, i_own, i_yok):
        assert close(i["returned_episode_returns"], [7.0, 8.0, 9.0])   # the logged return holds the game reward only
        assert close(i["Body/own_term"], own)
        # The log describes the state before the step. Drive before: 0; (6/9)^2; 1 + (5/9)^2 = 106/81.
        assert close(i["Body/drive"], [0.0, 36.0 / 81, 106.0 / 81])
        assert close(i["Body/food"], [9, 3, 0]) and close(i["Body/health"], [9, 5, 2])
        assert close(i["Body/empty_bar"], [0, 0, 1]) and close(i["Body/sleeping"], [0, 1, 0])
        assert close(i["Body/age"], [0, 120, 499])
    assert close(i_off["Body/added"], [0, 0, 0]) and close(i_own["Body/added"], own)
    assert "Body/drive" not in info                                # the input dictionary is not changed


def test_5_rollout_stats():
    # 2 environments x 3 steps. Environment 0 ends a life of length 151 on step 2. Environment 1 ends no life.
    # Life ages before the steps: environment 0: 149, 150, then 0 in the new life. Environment 1: 48, 49, 50.
    # Age bins [0,50) [50,100) [100,150) [150,200) [200,300) [300,500) [500,inf):
    #   steps      3 (ages 0, 48, 49), 1 (age 50), 1 (age 149), 1 (age 150), 0, 0, 0
    #   drive      0.0 + 0.5 + 0.5 = 1.0;  0.5;  1.0;  1.5;  0;  0;  0
    #   empty bar  0;  0;  0;  1 (the step at age 150);  0;  0;  0
    z = lambda rows: np.asarray(rows, np.float32)
    info = {
        "returned_episode": np.asarray([[False, True, False], [False, False, False]]),
        "returned_episode_lengths": z([[0, 151, 151], [17, 17, 17]]),
        "Body/age": z([[149, 150, 0], [48, 49, 50]]),
        "Body/food": z([[5, 4, 9], [9, 9, 8]]), "Body/drink": z([[1, 0, 9], [7, 7, 7]]),
        "Body/energy": z([[6, 6, 9], [2, 2, 2]]), "Body/health": z([[3, 1, 9], [9, 9, 9]]),
        "Body/drive": z([[1.0, 1.5, 0.0], [0.5, 0.5, 0.5]]), "Body/empty_bar": z([[0, 1, 0], [0, 0, 0]]),
        "Body/sleeping": z([[0, 0, 0], [1, 1, 0]]),
        "Body/own_term": z([[-0.5, 0.0, 0.0], [0.0, 0.0, 0.25]]), "Body/added": z([[0.0, 0.0, 0.25], [-0.5, 0.0, 0.0]]),
    }
    s = dr.rollout_stats(info)
    expected = {
        "body_steps": 6, "episode_ends": 1, "body_food_sum": 44.0, "body_drink_sum": 31.0, "body_energy_sum": 27.0,
        "body_health_sum": 40.0, "body_drive_sum": 4.0, "body_empty_bar_sum": 1.0, "body_sleeping_sum": 2.0,
        "body_own_term_sum": -0.25, "body_added_sum": -0.25,
        "body_own_term_sq_sum": 0.3125, "body_added_sq_sum": 0.3125,     # 0.25 + 0.0625
        "life_length_sum": 151.0,
        "end_food_sum": 4.0, "end_drink_sum": 0.0, "end_energy_sum": 6.0, "end_health_sum": 1.0,
        "end_empty_bar_sum": 1.0,
        "age_steps": [3, 1, 1, 1, 0, 0, 0], "age_drive_sum": [1.0, 0.5, 1.0, 1.5, 0.0, 0.0, 0.0],
        "age_empty_bar_sum": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    }
    assert set(s) == set(expected), sorted(set(s) ^ set(expected))
    for k, v in expected.items():
        assert close(s[k], v), (k, s[k], v)
    assert sum(s["age_steps"]) == s["body_steps"]                 # every step is in exactly one age bin
    json.dumps(s)                                                 # the JSONL line needs Python numbers and lists
    assert all(type(v) in (int, float, list) for v in s.values())


def make_env(itc, n_envs):
    sys.path.insert(0, itc)
    from craftax import craftax_env
    from craftax.craftax_classic.constants import Action
    from env.wrapper import AutoResetEnvWrapper, BatchEnvWrapper, LogWrapper
    env = craftax_env.make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=True)
    params = env.default_params
    return BatchEnvWrapper(AutoResetEnvWrapper(LogWrapper(env)), n_envs), params, Action


def test_6_idle_steps(itc):
    # The environment of train.py, 8 copies, 100 steps of the action NOOP from a reset.
    # craftax 1.4.5 game_logic.py: food falls when hunger > 25, so on steps 26, 52 and 78: 3 points, 9 -> 6.
    #                              drink falls when thirst > 20, so on steps 21, 42, 63 and 84: 4 points, 9 -> 5.
    #                              energy falls when fatigue > 30, so on steps 31, 62 and 93: 3 points, 9 -> 6.
    # A life with no end in the 100 steps: the own terms sum to D(start) - D(end) = 0 - 34/81 (the sum telescopes).
    # A zombie can end the life of an idle agent. On 9 Dec 2026 that occurred in 3 of 8 environments with this key
    # (results/checks/homeostatic_design_inputs_2026-12-09/idle_diag.py on Contabo). For such a life the own terms
    # sum to -D(state before the last step), because the last step pays 0. The test computes that D from the bars
    # with integer arithmetic, not with drive_reward.drive.
    n = 8
    env, params, Action = make_env(itc, n)
    key = jax.random.PRNGKey(0)
    key, k = jax.random.split(key)
    _, state = env.reset(k, params)
    start = dr.body_of(state)
    assert close(start["food"], [9] * n) and close(start["drink"], [9] * n) and close(start["energy"], [9] * n)
    action = jnp.full((n,), Action.NOOP.value, jnp.int32)
    total = np.zeros(n)              # own terms of the first life of each environment
    ended = np.zeros(n, bool)
    bars_before_end = {}
    worst = 0.0
    for _ in range(100):
        key, k = jax.random.split(key)
        before = dr.body_of(state)
        _, state, game, done, info = env.step(k, state, action, params)
        train, info2 = dr.apply(game, done, info, before, dr.body_of(state), "own", 1.0)
        total += np.where(ended, 0.0, np.asarray(info2["Body/own_term"], np.float64))
        worst = max(worst, float(jnp.abs(train - game - info2["Body/own_term"]).max()))
        for i in np.nonzero(np.asarray(done) & ~ended)[0]:
            bars_before_end[int(i)] = tuple(int(np.asarray(before[b])[i]) for b in dr.BARS)
            assert float(info2["Body/own_term"][i]) == 0.0
        ended |= np.asarray(done)
    assert worst < 1e-6, worst                                     # training reward = game reward + own term
    end = dr.body_of(state)
    no_end = [i for i in range(n) if not ended[i]]
    assert len(no_end) >= 1, "every idle life ended inside 100 steps: the test has no life for its known answer"
    for i in no_end:
        assert (int(end["food"][i]), int(end["drink"][i]), int(end["energy"][i])) == (6, 5, 6), i
        assert close(total[i], -34.0 / 81, 1e-5), (i, total[i])
    for i, (f, d, e) in bars_before_end.items():
        assert close(total[i], -((9 - f) ** 2 + (9 - d) ** 2 + (9 - e) ** 2) / 81.0, 1e-5), (i, total[i], f, d, e)
    return len(no_end), len(bars_before_end)


def test_7_life_end(itc):
    # The last step of a life pays nothing. The bars are set to 3, 2, 1 and the clock to the last step.
    # Without the rule the term would be D(3, 2, 1) - D(9, 9, 9) = (36 + 49 + 64) / 81 = 149/81 = 1.84,
    # a pay for the refill that the reset gives.
    env, params, Action = make_env(itc, 2)
    _, state = env.reset(jax.random.PRNGKey(1), params)
    inner = state.env_state
    full = lambda v, like: jnp.full(like.shape, v, like.dtype)
    inner = inner.replace(timestep=full(params.max_timesteps - 1, inner.timestep),
                          player_food=full(3, inner.player_food), player_drink=full(2, inner.player_drink),
                          player_energy=full(1, inner.player_energy))
    state = state.replace(env_state=inner)
    before = dr.body_of(state)
    action = jnp.full((2,), Action.NOOP.value, jnp.int32)
    _, state, game, done, info = env.step(jax.random.PRNGKey(2), state, action, params)
    after = dr.body_of(state)
    assert bool(done.all()), done
    assert close(after["food"], [9, 9]) and close(after["drink"], [9, 9]) and close(after["energy"], [9, 9])
    assert close(dr.drive(before) - dr.drive(after), [149.0 / 81, 149.0 / 81], 1e-5)
    train, info2 = dr.apply(game, done, info, before, after, "own", 1.0)
    assert close(info2["Body/own_term"], [0.0, 0.0])
    assert close(train, game)
    assert close(info2["Body/food"], [3, 3]) and close(info2["Body/drink"], [2, 2])   # the log keeps the end state


def test_8_command_line(itc):
    # train.py reads its flags with pyrallis, and pyrallis reads each flag value as YAML. YAML 1.1 reads the word off
    # as the boolean False. The first name of the plain mode was "off", and that name stopped the plain run of the
    # CPU check of 9 Dec 2026 at its start. Known answers: each arm of protocol.json comes back with its mode string
    # and its weight, and check_arm accepts the pair. Negative control: the flag value off does not come back as "off".
    import pyrallis
    if itc not in sys.path:
        sys.path.insert(0, itc)
    from configs import TrainConfig
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "protocol.json")) as f:
        arms = json.load(f)["arms"]
    base = os.path.join(here, "..", "baseline_repro", "mfrl_dedieu.yaml")

    def parse(mode, weight):
        return pyrallis.parse(config_class=TrainConfig, config_path=base, args=[
            "--seed=10", "--metrics_jsonl=m.jsonl", "--body_jsonl=b.jsonl",
            f"--drive_mode={mode}", f"--drive_weight={weight}"])

    assert sorted(arms) == ["drive", "plain", "yoked"], sorted(arms)
    for arm, want in arms.items():
        cfg = parse(want["drive_mode"], want["drive_weight"])
        assert cfg.drive_mode == want["drive_mode"], (arm, cfg.drive_mode)
        assert cfg.drive_weight == want["drive_weight"], (arm, cfg.drive_weight)
        assert cfg.seed == 10 and cfg.metrics_jsonl == "m.jsonl" and cfg.body_jsonl == "b.jsonl"
        dr.check_arm(cfg.drive_mode, cfg.drive_weight)
    assert parse("off", 0.0).drive_mode != "off"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--itc", required=True, help="folder crafter_and_craftax of the ITC repository")
    args = ap.parse_args()
    test_1_drive(); test_2_own_term(); test_3_modes(); test_4_apply(); test_5_rollout_stats()
    no_end, with_end = test_6_idle_steps(os.path.abspath(args.itc))
    test_7_life_end(os.path.abspath(args.itc))
    test_8_command_line(os.path.abspath(args.itc))
    print(f"test 6: {no_end} idle lives with no end, {with_end} idle lives with an end, of 8")
    print("8 of 8 drive_reward tests passed")

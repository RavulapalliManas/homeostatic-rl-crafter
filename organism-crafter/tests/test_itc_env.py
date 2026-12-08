"""Corrected scorer known-answer checks; CPU only, no optimizer updates."""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from organism.envs.itc import ITCEnv, _classic_truncated, make_itc_env


@struct.dataclass
class Params:
    limit: int = 2


@struct.dataclass
class NativeState:
    timestep: object
    achievements: object


class FakeEnv:
    default_params = Params()

    def __init__(self):
        self.reset_calls = 0

    def reset(self, key, params):
        self.reset_calls += 1
        return jnp.array([-9., -9.]), NativeState(jnp.int32(0), jnp.zeros(2, bool))

    def step(self, key, state, action, params):
        t = state.timestep + 1
        achievements = state.achievements | (jnp.arange(2) == action - 1)
        done = (t >= params.limit) | (action == 9)
        native = NativeState(t, achievements)
        return jnp.array([t, t + 10.], jnp.float32), native, jnp.float32(action), done, {
            "truncated": (t >= params.limit) & (action != 9), "native_flag": jnp.int32(42)}


def test_terminal_only_achievement_and_true_final_observation():
    env = ITCEnv(FakeEnv())
    _, state = env.reset(jax.random.PRNGKey(0), Params(1))
    obs, state, reward, done, info = env.step(jax.random.PRNGKey(1), state, 2, Params(1))
    assert bool(done) and float(reward) == 2
    np.testing.assert_array_equal(info["final_achievements"], [False, True])
    np.testing.assert_array_equal(info["returned_episode_achievements"], [False, True])
    np.testing.assert_array_equal(info["terminal_obs"], [1, 11])
    np.testing.assert_array_equal(obs, [-9, -9])
    assert not bool(state.env_state.achievements.any())
    assert int(info["returned_episode_lengths"]) == 1
    assert float(info["returned_episode_returns"]) == 2


def test_nonterminal_then_terminal_preserves_prior_achievement_and_totals():
    env = ITCEnv(FakeEnv())
    _, state = env.reset(jax.random.PRNGKey(0))
    obs, state, _, done, info = env.step(jax.random.PRNGKey(1), state, 1)
    assert not bool(done) and int(info["native_flag"]) == 42
    np.testing.assert_array_equal(obs, info["terminal_obs"])
    np.testing.assert_array_equal(info["returned_episode_achievements"], [True, False])
    assert float(state.episode_returns) == 1 and int(state.episode_lengths) == 1
    _, state, _, done, info = env.step(jax.random.PRNGKey(2), state, 2)
    assert bool(done) and int(info["returned_episode_lengths"]) == 2
    assert float(info["returned_episode_returns"]) == 3
    np.testing.assert_array_equal(info["final_achievements"], [True, True])
    assert int(state.episode_lengths) == 0 and float(state.episode_returns) == 0


def test_multiple_lives_reset_exactly_once_without_leaking_achievements():
    native = FakeEnv()
    env = ITCEnv(native)
    with jax.disable_jit():
        _, state = env.reset(jax.random.PRNGKey(0))
        for t, action in enumerate([1, 2, 0, 0]):
            _, state, _, done, info = env.step(jax.random.PRNGKey(t + 1), state, action)
            assert native.reset_calls == 1 + (t + 1) // 2
            assert int(info["episode_id"]) == t // 2
        assert int(state.timestep) == 4 and int(state.episode_id) == 2
        assert float(info["returned_episode_returns"]) == 0
        assert not bool(info["final_achievements"].any())


def test_jit_vmap_keeps_true_terminal_data_for_each_worker():
    env = ITCEnv(FakeEnv())
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    _, states = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, Params(1))
    obs, states, _, done, info = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))(
        keys, states, jnp.array([1, 2, 0]), Params(1))
    np.testing.assert_array_equal(done, [True, True, True])
    np.testing.assert_array_equal(info["final_achievements"], [[True, False], [False, True], [False, False]])
    assert obs.shape == info["terminal_obs"].shape == (3, 2)
    assert np.all(np.asarray(states.episode_lengths) == 0)


def test_unknown_boundary_cause_is_not_invented():
    class Unknown(FakeEnv):
        def step(self, *args):
            obs, state, reward, done, _ = super().step(*args)
            return obs, state, reward, done, {}

    env = ITCEnv(Unknown())
    _, state = env.reset(jax.random.PRNGKey(0), Params(1))
    _, _, _, _, info = env.step(jax.random.PRNGKey(1), state, 0, Params(1))
    assert "truncated" not in info and "terminated" not in info


def test_classic_cap_excludes_simultaneous_death_or_lava():
    from types import SimpleNamespace
    from craftax.craftax_classic.constants import BlockType

    state = SimpleNamespace(timestep=1, player_health=9, map=jnp.zeros((1, 1), int),
                            player_position=jnp.array([0, 0]))
    params = SimpleNamespace(max_timesteps=1)
    assert bool(_classic_truncated(state, params, {}))
    state.player_health = 0
    assert not bool(_classic_truncated(state, params, {}))
    state.player_health = 9
    state.map = state.map.at[0, 0].set(BlockType.LAVA.value)
    assert not bool(_classic_truncated(state, params, {}))


def test_modern_classic_native_one_step_cap_and_reset():
    env = make_itc_env()
    assert "NoAutoReset" in env._env.name
    params = env.default_params.replace(max_timesteps=1)
    obs, state = env.reset(jax.random.PRNGKey(101), params)
    obs, state, _, done, info = env.step(jax.random.PRNGKey(102), state, 0, params)
    assert obs.shape == info["terminal_obs"].shape == (63, 63, 3)
    assert bool(done) and bool(info["truncated"]) and not bool(info["terminated"])
    assert int(info["returned_episode_lengths"]) == 1
    assert int(state.env_state.timestep) == 0
    np.testing.assert_array_equal(info["returned_episode_achievements"], info["final_achievements"])

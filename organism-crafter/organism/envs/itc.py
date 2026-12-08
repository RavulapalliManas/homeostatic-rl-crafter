"""One reset layer for the corrected ITC scoring contract.

The supplied native environment must not reset itself. Diagnostics preserve
the completed transition; the returned observation starts the next life when
done is true. Hidden state and achievement diagnostics are never observations.
Additional memory is one terminal observation plus achievement/counter arrays
per environment, about 48 KB for Classic float32 pixels, excluding native state.

Native semantics: Craftax v1.7.0 environment_bases.EnvironmentNoAutoReset and
craftax_classic.game_logic.is_game_over. Unknown boundary causes stay unlabelled.
"""
import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ITCEnvState:
    env_state: object
    episode_returns: object
    episode_lengths: object
    returned_episode_returns: object
    returned_episode_lengths: object
    returned_episode_achievements: object
    timestep: object
    episode_id: object


class ITCEnv:
    """Log final native outcomes, then reset once at an episode boundary.

    An optional truncation_fn(final_state, params, native_info) classifies pure
    time limits. Otherwise native truncated/terminated flags are preserved.
    No cause is inferred when neither source supplies that information.
    """

    def __init__(self, native_env, truncation_fn=None):
        self._env = native_env
        self._truncation_fn = truncation_fn

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, key, params=None):
        params = self.default_params if params is None else params
        obs, native = self._env.reset(key, params)
        zero = jnp.int32(0)
        state = ITCEnvState(native, jnp.float32(0), zero, jnp.float32(0), zero,
                            jnp.zeros_like(native.achievements), zero, zero)
        return obs, state

    def step(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        step_key, reset_key = jax.random.split(key)
        final_obs, final_native, reward, done, native_info = self._env.step(
            step_key, state.env_state, action, params)
        done = jnp.asarray(done, bool)
        achievements = final_native.achievements
        episode_return = state.episode_returns + reward
        episode_length = state.episode_lengths + 1
        returned_return = jnp.where(done, episode_return, state.returned_episode_returns)
        returned_length = jnp.where(done, episode_length, state.returned_episode_lengths)

        def reset(_):
            return self._env.reset(reset_key, params)

        obs, native = jax.lax.cond(done, reset, lambda _: (final_obs, final_native), None)
        next_state = ITCEnvState(
            env_state=native,
            episode_returns=jnp.where(done, 0.0, episode_return),
            episode_lengths=jnp.where(done, 0, episode_length),
            returned_episode_returns=returned_return,
            returned_episode_lengths=returned_length,
            returned_episode_achievements=achievements,
            timestep=state.timestep + 1,
            episode_id=state.episode_id + done.astype(jnp.int32),
        )
        info = dict(native_info)
        info.update(terminal_obs=final_obs, final_achievements=achievements,
                    returned_episode_returns=returned_return,
                    returned_episode_lengths=returned_length,
                    returned_episode_achievements=achievements,
                    returned_episode=done, timestep=next_state.timestep,
                    episode_id=state.episode_id)
        if self._truncation_fn is not None:
            truncated = done & self._truncation_fn(final_native, params, native_info)
            info.update(truncated=truncated, terminated=done & ~truncated)
        return obs, next_state, reward, done, info


def _classic_truncated(state, params, info):
    """The native cap truncates only when death or lava does not also end play."""
    from craftax.craftax_classic.constants import BlockType

    in_lava = state.map[state.player_position[0], state.player_position[1]] == BlockType.LAVA.value
    return (state.timestep >= params.max_timesteps) & (state.player_health > 0) & ~in_lava


def make_itc_env(name="Craftax-Classic-Pixels-v1"):
    """Construct the inspected Classic environment without native autoreset."""
    from craftax.craftax_env import make_craftax_env_from_name

    if not name.startswith("Craftax-Classic-"):
        raise ValueError("the corrected ITC contract currently supports Craftax-Classic only")
    native = make_craftax_env_from_name(name, auto_reset=False)
    return ITCEnv(native, truncation_fn=_classic_truncated)

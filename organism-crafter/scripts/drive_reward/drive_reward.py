"""Drive-reduction reward on the food, drink and energy bars of Craftax-Classic, and the body log of a rollout.

The patched train.py imports this module (apply_drive_patch.py copies it beside train.py).
test_drive_reward.py tests it against hand-computed values.

Definitions
  bars       food, drink and energy: integers from 0 to 9 in the Craftax state
             (player_food, player_drink, player_energy).
  drive      D(b) = sum_k (1 - b_k / 9)^2 over the three bars. D = 0 with all bars full, D = 3 with all bars empty.
             This is the drive of organism/body/drive.py with p = 2, w = 1 and b* = 1, on three variables.
  own term   D(b_t) - D(b_{t+1}) for a step inside a life (the drive reduction of Keramati and Gutkin 2014).
             The own term is 0 on the last step of a life. The state after that step is the first state of the next
             life, so the difference would pay the agent for the refill that a reset gives.
  modes      plain  the training reward is the game reward. Nothing is added.
                    The name is not "off": train.py reads each flag value as YAML, and YAML reads off as False.
             own    the training reward is the game reward + weight * own term.
             yoked  the training reward is the game reward + weight * own term of the neighbor environment.
                    Environment i receives the term of environment i - 1, and environment 0 receives the last one.
                    The neighbor runs the same policy. Its body does not depend on the actions in environment i.

Health is not in the drive. The game reward already pays 0.1 for each health point (craftax 1.4.5,
craftax_classic/game_logic.py, "health_reward").

Metrics. apply() changes the training reward only. The episode return that the run logs comes from
info["returned_episode_returns"], which the LogWrapper computes from the game reward inside the environment.

Life age. The bars are full at the start of every life, so the mean drive over all steps rises with the length of a
life, with no change in how the agent eats or drinks. The log therefore also sums the drive by life age: the number
of steps since the start of the life (LogEnvState.episode_lengths before the step). A comparison of two arms at the
same life age does not have that artifact.

Body file. The patched train.py writes rollout_stats() as one JSON line for each rollout to the file of --body_jsonl.
The upstream logger, and so the metrics file of the baseline run, has a line only for a rollout in which a life ends.
A body log in that file would drop the rollouts with no life end, which are the rollouts with the longest lives.

Memory: 10 arrays of n_envs float32 for each step. With 48 environments x 96 steps: 10 x 4,608 x 4 B = 184 kB.
"""
import jax
import jax.numpy as jnp
import numpy as np

BAR_MAX = 9.0
BARS = ("food", "drink", "energy")
MODES = ("plain", "own", "yoked")
AGE_EDGES = (0, 50, 100, 150, 200, 300, 500)     # bin j holds ages AGE_EDGES[j] <= age < AGE_EDGES[j + 1]; the last bin is open
CAUSES = ("none", "creature", "needs", "lava", "time", "other")     # the index is the code of Life/cause


def check_arm(mode, weight):
    """A run is 'plain' with weight 0, or 'own' or 'yoked' with a weight that is not 0. Other pairs are an error."""
    if mode not in MODES:
        raise ValueError(f"drive_mode must be one of {MODES}, got {mode!r}")
    if (mode == "plain") != (float(weight) == 0.0):
        raise ValueError(f"drive_mode {mode!r} does not fit drive_weight {weight!r}")


def body_of(env_state):
    """Body of the batched LogEnvState of the ITC wrappers. Each value has the shape (n_envs,)."""
    s = env_state.env_state
    return {"food": s.player_food, "drink": s.player_drink, "energy": s.player_energy,
            "health": s.player_health, "sleeping": s.is_sleeping, "age": env_state.episode_lengths}


def drive(body):
    return sum((1.0 - body[k].astype(jnp.float32) / BAR_MAX) ** 2 for k in BARS)


def own_term(before, after, done):
    return (drive(before) - drive(after)) * (1.0 - done.astype(jnp.float32))


def added_term(own, mode, weight):
    if mode == "plain":
        return jnp.zeros_like(own)
    if mode == "own":
        return weight * own
    if mode == "yoked":
        return weight * jnp.roll(own, 1, axis=0)
    raise ValueError(f"drive_mode must be one of {MODES}, got {mode!r}")


def apply(reward, done, info, before, after, mode, weight):
    """One environment step. `before` and `after` are body_of() of the state before and after the step.

    Returns (training reward, info with the body log of this step). The body log describes the state before the
    step, which is always a state inside a life. On the last step of a life it is the last state before the end.
    """
    own = own_term(before, after, done)
    added = added_term(own, mode, weight)
    info = dict(info)
    info["Body/drive"] = drive(before)
    for k in BARS + ("health",):
        info[f"Body/{k}"] = before[k].astype(jnp.float32)
    info["Body/empty_bar"] = (
        (before["food"] <= 0) | (before["drink"] <= 0) | (before["energy"] <= 0)).astype(jnp.float32)
    info["Body/sleeping"] = before["sleeping"].astype(jnp.float32)
    info["Body/age"] = before["age"].astype(jnp.float32)
    info["Body/own_term"] = own
    info["Body/added"] = added
    if mode != "plain":
        reward = reward + added.astype(reward.dtype)
    return reward, info


def rollout_stats(info):
    """Sums over one rollout for the JSONL line, as Python numbers. Sums add exactly across rollouts.

    body_*      sums over all steps of the rollout, of the state before each step. body_steps: the number of steps.
    episode_ends      number of lives that ended in the rollout.
    end_*       sums over the last steps of the lives that ended in the rollout (the state before the last step).
    life_length_sum   total length of the lives that ended in the rollout.
    age_*       lists with one value for each life-age bin of AGE_EDGES: the number of steps, the sum of the drive,
                and the number of steps with an empty bar.
    """
    g = lambda k: np.asarray(info[k], dtype=np.float64)
    end = g("returned_episode")
    out = {"body_steps": int(end.size), "episode_ends": int(end.sum())}
    for k in BARS + ("health", "drive", "empty_bar", "sleeping", "own_term", "added"):
        out[f"body_{k}_sum"] = float(g(f"Body/{k}").sum())
    out["body_own_term_sq_sum"] = float((g("Body/own_term") ** 2).sum())
    out["body_added_sq_sum"] = float((g("Body/added") ** 2).sum())
    out["life_length_sum"] = float((g("returned_episode_lengths") * end).sum())
    for k in BARS + ("health", "empty_bar"):
        out[f"end_{k}_sum"] = float((g(f"Body/{k}") * end).sum())
    which = np.digitize(g("Body/age"), AGE_EDGES) - 1          # age 0 to 49 -> 0, ..., age 500 and more -> 6
    n_bins = len(AGE_EDGES)
    out["age_steps"] = [int((which == j).sum()) for j in range(n_bins)]
    out["age_drive_sum"] = [float(g("Body/drive")[which == j].sum()) for j in range(n_bins)]
    out["age_empty_bar_sum"] = [float(g("Body/empty_bar")[which == j].sum()) for j in range(n_bins)]
    if "Life/cause" in info:
        out.update(life_stats(g, end > 0, which, n_bins))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Life log (BUILD_v6.md section 13.9). It records what takes health on each step and what ends each life.
# It reads the game state and adds keys to info. It does not change a state, a reward, a key or an observation.
# Memory: 6 more arrays of n_envs float32 for each step. With 48 environments x 96 steps: 6 x 4,608 x 4 B = 111 kB.

def replay_to_mobs(key, state, action, params, static_params):
    """The stages of craftax_step (craftax 1.4.5, craftax_classic/game_logic.py) up to the mob update, with the key
    path of craftax_step. Returns (the action that the game uses, the state after the move of the player, the state
    after the mob update, the key for the next stage).

    In that file the health of the player changes in two places only. update_mobs: a zombie hit takes 2, or 7 from
    a sleeping player, and an arrow hit takes 2. update_player_intrinsics: the needs rule takes 1, or the recovery
    gives 1. test_life_log.py continues this replay to the end of the step and compares it with the game state.
    """
    from craftax.craftax_classic import game_logic as gl
    from craftax.craftax_classic.constants import Action
    action = jax.lax.select(state.is_sleeping, Action.NOOP.value, action)
    s = gl.do_crafting(state, action)
    key, k = jax.random.split(key)
    s = gl.do_action(k, s, action, static_params)
    s = gl.place_block(s, action, static_params)
    moved = gl.move_player(s, action)
    key, k = jax.random.split(key)
    return action, moved, gl.update_mobs(k, moved, params, static_params), key


def life_info(key, state, action, new_state, done, params, static_params):
    """Life log of one step of one environment. `state` is the state before the step. `new_state` is the state that
    step_env returns: the state after the step, before a reset. `key` is the key that step_env received.

    Life/creature_loss  health that zombies and arrows took on this step.
    Life/needs_loss     1 when the needs rule took 1 health on this step.
    Life/recover_gain   1 when the recovery gave 1 health on this step.
    Life/early_loss     health change before the mob update. The game has no such change: the value must be 0.
    Life/light          light level of the state before the step.
    Life/cause          0 on a step that does not end a life. On the last step of a life, the index in CAUSES:
                        lava (3) if the player stands on lava; else, with health at 0 or below: creature (1) if
                        zombies or arrows took health on this step, else needs (2) if the needs rule did, else
                        other (5); else time (4) at the step limit; else other (5).
                        This is the rule of SPEC_v5.md section 16.3. A creature hit has priority over the needs
                        rule on the same step; rollout_stats counts those steps in end_needs_loss.
    """
    from craftax.craftax_classic.constants import BlockType
    _, moved, mobs, _ = replay_to_mobs(key, state, action, params, static_params)
    f = lambda x: jnp.asarray(x, jnp.float32)
    creature = f(moved.player_health) - f(mobs.player_health)
    late = f(new_state.player_health) - f(mobs.player_health)
    in_lava = new_state.map[new_state.player_position[0], new_state.player_position[1]] == BlockType.LAVA.value
    dead = new_state.player_health <= 0
    timed = new_state.timestep >= params.max_timesteps
    cause = jnp.where(in_lava, 3, jnp.where(dead, jnp.where(creature > 0, 1, jnp.where(late < 0, 2, 5)),
                                            jnp.where(timed, 4, 5)))
    return {"Life/creature_loss": creature, "Life/needs_loss": f(late < 0), "Life/recover_gain": f(late > 0),
            "Life/early_loss": f(state.player_health) - f(moved.player_health),
            "Life/light": f(state.light_level), "Life/cause": f(jnp.where(done, cause, 0))}


def install_life_log(env):
    """Adds life_info to the info of step_env of one Craftax-Classic environment object, before any wrapper.
    The step of the game runs unchanged, with the same key. The replay runs beside it."""
    inner = env.step_env

    def step_env(key, state, action, params):
        obs, new_state, reward, done, info = inner(key, state, action, params)
        info = dict(info)
        info.update(life_info(key, state, action, new_state, done, params, env.static_env_params))
        return obs, new_state, reward, done, info

    env.step_env = step_env
    return env


def life_stats(g, ended, which, n_bins):
    """Life-log sums of one rollout. g(k) is the array of info[k]; ended marks the last step of a life; which is
    the life-age bin of each step. Lists over causes have one value for each entry of CAUSES.

    life_*_sum          sums over all steps: creature_loss, needs_loss, recover_gain, early_loss.
    age_*_loss_sum      health that creatures and the needs rule took, for each life-age bin.
    dark_steps          steps with a light level below 0.5 before the step; dark_asleep_steps: those with a
                        sleeping player.
    end_cause           number of life ends for each cause. end_cause_asleep, end_cause_dark, end_cause_empty_bar:
                        those with a sleeping player, a light level below 0.5, an empty bar, before the last step.
    end_age_cause       number of life ends for each life-age bin (rows) and cause (columns).
    end_hit_7_or_more   life ends with a creature loss of 7 or more on the last step (a hit on a sleeping player).
    end_needs_loss      life ends on a step on which the needs rule took health, for any cause.
    """
    cause = g("Life/cause").astype(np.int64)
    creature, needs = g("Life/creature_loss"), g("Life/needs_loss")
    asleep, dark, empty = g("Body/sleeping") > 0, g("Life/light") < 0.5, g("Body/empty_bar") > 0
    causes = range(len(CAUSES))
    count = lambda m: int(m.sum())
    out = {f"life_{k}_sum": float(g(f"Life/{k}").sum())
           for k in ("creature_loss", "needs_loss", "recover_gain", "early_loss")}
    out["age_creature_loss_sum"] = [float(creature[which == j].sum()) for j in range(n_bins)]
    out["age_needs_loss_sum"] = [float(needs[which == j].sum()) for j in range(n_bins)]
    out["dark_steps"], out["dark_asleep_steps"] = count(dark), count(dark & asleep)
    out["end_cause"] = [count(ended & (cause == c)) for c in causes]
    out["end_cause_asleep"] = [count(ended & asleep & (cause == c)) for c in causes]
    out["end_cause_dark"] = [count(ended & dark & (cause == c)) for c in causes]
    out["end_cause_empty_bar"] = [count(ended & empty & (cause == c)) for c in causes]
    out["end_age_cause"] = [[count(ended & (which == j) & (cause == c)) for c in causes] for j in range(n_bins)]
    out["end_hit_7_or_more"] = count(ended & (creature >= 7))
    out["end_needs_loss"] = count(ended & (needs > 0))
    return out

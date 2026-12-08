"""Organism wrapper for Craftax-Classic symbolic (SPEC_v3.md sections 3.4, 4).

One wrapper serves both tracks:
  track="standard": unmodified game, raw 1,345-float observation, standard reward in info["r_std"].
  track="organism": inventory and body stats removed from the view (1,329 floats); body vector separate;
                    pressure on food, drink and energy; costs on the native drain vector; subsidy; bounded
                    habituation; failure integrator; death value.

Achievement events are exact: Craftax only ever ORs into state.achievements and never reads it for dynamics
(checked in craftax 1.6.1 game_logic.py), so stepping a copy of the state with achievements zeroed returns
this step's events. This replaces the heuristic repeat-detection table of SPEC_v3.md section 4.4.

Memory: the state is a few KB per environment beyond the Craftax EnvState (64 x 64 map and mob arrays).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct

from craftax.craftax_classic.constants import Achievement, BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

from organism.body.drive import achievement_pay, drive
from organism.envs.failure import failure_step

N_ACH = len(Achievement)          # 22
MAP_END = 7 * 9 * (17 + 4)        # 1323: 7 x 9 cells x (17 block types + 4 mob channels)
INV = slice(MAP_END, MAP_END + 12)             # 1323:1335 inventory
BODY = slice(MAP_END + 12, MAP_END + 16)       # 1335:1339 health, food, drink, energy (/10)
TAIL = slice(MAP_END + 16, MAP_END + 22)       # 1339:1345 direction (4), light, sleeping
ORGANISM_OBS_DIM = MAP_END + 6                 # 1329
MAX_UNITS = 9

# Cause of death codes (info["cause"], meaningful only where info["died"]):
# 1 lava; 2 creature attack (zombie -2, or -7 asleep; arrow -2); 3 food at zero; 4 drink at zero;
# 5 energy at zero; 6 more than one need at zero; 7 unexplained (none of the above). Needs cost at most 1 health per step (recover < -15),
# so a final drop that is not explained by the needs mechanism is an attack.
CAUSES = ["none", "lava", "attack", "food", "drink", "energy", "needs_multiple", "unexplained"]

# Native per-step drain in body units (craftax_classic game_logic.update_player_intrinsics):
# hunger +1 awake / +0.5 asleep, food -1 when hunger > 25 -> 1/26 awake, 1/51 asleep
# thirst likewise with > 20 -> 1/21 awake, 1/41 asleep
# fatigue +1 awake, energy -1 when fatigue > 30 -> 1/31 awake; asleep energy is restored (not scaled)
NATIVE_AWAKE = jnp.array([1 / 26, 1 / 21, 1 / 31])
NATIVE_ASLEEP = jnp.array([1 / 51, 1 / 41, 0.0])
DRAIN_VEC = NATIVE_AWAKE / NATIVE_AWAKE.sum()  # d-hat over (food, drink, energy)


@dataclass(frozen=True)
class OrganismConfig:
    track: str = "organism"       # "organism" or "standard"
    pressure: float = 1.0         # multiple of native drain of food, drink and energy
    c_learn: float = 0.0          # constant per-step cost, in drain units, spread over DRAIN_VEC
    omega0: float = 1.0
    F0: float = 1.0
    eps: float = 0.2
    rho: float = 0.7
    p: float = 2.0
    w: tuple = (1.0, 1.0, 1.0, 1.0)
    gamma_loc: float = 0.99
    subsidy: bool = False
    s0_scale: float = 1.0         # 1.0: a top-up at t = 0 offsets the native awake drain over n_sub steps
    n_sub: int = 50
    t_wean: float = 2000.0
    tau_fail: float = 200.0
    u_thresh: float = 3.0
    refractory: int = 100
    valence_thr: float = -0.1     # a failure event when the drive rises by more than 0.1 in one step
    clamp_health: bool = False    # H3 no-death control: health >= 1, lives end only at the time limit
    max_timesteps: int = 10000


@struct.dataclass
class OrganismState:
    env: object
    acc: jnp.ndarray          # (3,) pressure and cost accumulators: food, drink, energy
    sub_acc: jnp.ndarray      # (2,) subsidy accumulators: food, drink
    counts: jnp.ndarray       # (22,) achievement events this life
    fail_u: jnp.ndarray
    fail_refr: jnp.ndarray
    D_prev: jnp.ndarray
    ep_return_std: jnp.ndarray
    ep_return_org: jnp.ndarray


def body_vector(s):
    return jnp.array([s.player_health, s.player_food, s.player_drink, s.player_energy], jnp.float32) / MAX_UNITS


def subsidy_amount(t, cfg):
    """Units of (food, drink) delivered at life step t, before rounding. Depends on t only, never on behavior."""
    top = cfg.subsidy & (t % cfg.n_sub == 0) & (t > 0)
    s_t = cfg.s0_scale * cfg.n_sub * NATIVE_AWAKE[:2] * jnp.exp(-t / cfg.t_wean)
    return jnp.where(top, s_t, 0.0)


class OrganismEnv:
    def __init__(self, cfg: OrganismConfig = OrganismConfig()):
        self.cfg = cfg
        self.base = CraftaxClassicSymbolicEnvNoAutoReset()
        self.params = self.base.default_params.replace(max_timesteps=cfg.max_timesteps)
        self.w = jnp.array(cfg.w, jnp.float32)
        self.d_max = float(sum(cfg.w))                       # setpoint 1 for every variable
        self.v_dead = -self.d_max / (1.0 - cfg.gamma_loc)    # SPEC_v3 section 4.3: -400 at gamma 0.99

    @property
    def obs_dim(self):
        return ORGANISM_OBS_DIM if self.cfg.track == "organism" else MAP_END + 22

    def _obs(self, raw):
        if self.cfg.track == "standard":
            return raw
        return jnp.concatenate([raw[:MAP_END], raw[TAIL]])

    def reset(self, key):
        raw, s = self.base.reset_env(key, self.params)
        b = body_vector(s)
        st = OrganismState(
            env=s, acc=jnp.zeros(3), sub_acc=jnp.zeros(2), counts=jnp.zeros(N_ACH, jnp.int32),
            fail_u=jnp.float32(0.0), fail_refr=jnp.int32(0), D_prev=drive(b, self.w, self.cfg.p),
            ep_return_std=jnp.float32(0.0), ep_return_org=jnp.float32(0.0))
        return (self._obs(raw), b), st

    def step(self, key, st, action, extra_cost=0.0, force_done=False):
        """extra_cost: cognition cost this step (thinking, writes), in drain units, spread over DRAIN_VEC.
        force_done: end the episode now as a truncation (no death value); used by the yoked-lifespan control."""
        cfg = self.cfg
        k_step, k_reset = jax.random.split(key)
        s0 = st.env

        # Game step with achievements zeroed: s1.achievements is exactly this step's events.
        s_in = s0.replace(achievements=jnp.zeros_like(s0.achievements))
        _, s1, _, done_game, _ = self.base.step_env(k_step, s_in, action, self.params)
        events = s1.achievements
        s1 = s1.replace(achievements=jnp.logical_or(s0.achievements, events))
        first = jnp.logical_and(events, jnp.logical_not(s0.achievements))
        r_std = first.sum().astype(jnp.float32) + 0.1 * (s1.player_health - s0.player_health)

        # Cause-of-death inputs, from the game step before the wrapper edits the body.
        in_lava = s1.map[s1.player_position[0], s1.player_position[1]] == BlockType.LAVA.value
        needs_hit = jnp.logical_and(s0.player_recover < -13.9, s1.player_recover == 0.0)   # needs cost 1 health
        drop = s0.player_health - s1.player_health
        attack_hit = drop > needs_hit.astype(drop.dtype)
        zero = jnp.array([s1.player_food == 0, s1.player_drink == 0,
                          jnp.logical_and(s1.player_energy == 0, jnp.logical_not(s1.is_sleeping))])
        need_cause = jnp.where(zero.sum() > 1, 6, 3 + jnp.argmax(zero))
        cause = jnp.where(in_lava, 1, jnp.where(attack_hit, 2, jnp.where(zero.any(), need_cause, 7)))

        # Pressure and costs on food, drink, energy (whole units move when an accumulator crosses 1).
        units = jnp.array([s1.player_food, s1.player_drink, s1.player_energy], jnp.float32)
        rate = jnp.where(s1.is_sleeping, NATIVE_ASLEEP, NATIVE_AWAKE)
        acc = st.acc + (cfg.pressure - 1.0) * rate + (extra_cost + cfg.c_learn) * DRAIN_VEC
        drain = jnp.floor(jnp.maximum(acc, 0.0))
        gain = jnp.floor(jnp.maximum(-acc, 0.0))
        acc = acc - drain + gain
        units = jnp.clip(units - drain + gain, 0, MAX_UNITS)

        # Childhood subsidy: unconditional, depends on the life step only.
        sub_acc = st.sub_acc + subsidy_amount(s1.timestep, cfg)
        add = jnp.floor(sub_acc)
        sub_acc = sub_acc - add
        units = units.at[:2].set(jnp.clip(units[:2] + add, 0, MAX_UNITS))

        health = s1.player_health
        if cfg.clamp_health:
            health = jnp.maximum(health, 1)
        dt = s1.player_food.dtype
        s1 = s1.replace(player_food=units[0].astype(dt), player_drink=units[1].astype(dt),
                        player_energy=units[2].astype(dt), player_health=health.astype(dt))

        timeout = s1.timestep >= self.params.max_timesteps
        done = timeout if cfg.clamp_health else done_game
        died = jnp.logical_and(done, jnp.logical_not(timeout))
        cut = jnp.logical_and(force_done, jnp.logical_not(done))
        timeout = jnp.logical_or(timeout, cut)
        done = jnp.logical_or(done, cut)

        # Body, drive, rewards.
        b1 = body_vector(s1)
        D1 = drive(b1, self.w, cfg.p)
        r_glob = jnp.sum(events * achievement_pay(st.counts, cfg.F0, cfg.eps, cfg.rho))
        counts = st.counts + events.astype(jnp.int32)
        valence = st.D_prev - D1
        f = (s1.player_health < s0.player_health).astype(jnp.float32) + (valence < cfg.valence_thr).astype(jnp.float32)
        u, spike, refr = failure_step(st.fail_u, f, st.fail_refr, cfg.tau_fail, cfg.u_thresh, cfg.refractory)
        death_term = jnp.where(died, cfg.gamma_loc * self.v_dead, 0.0)   # r_T + gamma * V(dead)
        r_loc = -D1 + death_term
        r_org = r_loc + cfg.omega0 * r_glob

        ep_std = st.ep_return_std + r_std
        ep_org = st.ep_return_org + r_org
        info = dict(
            r_std=r_std, r_loc=r_loc, r_glob=r_glob, r_org=r_org, events=events, first=first,
            died=died, timeout=jnp.logical_and(done, timeout), done=done, death_term=death_term,
            spike=spike, fail_u=u, valence=valence, D=D1, body=b1, sub_added=add, acc=acc,
            cause=jnp.where(died, cause, 0), asleep_at_death=jnp.logical_and(died, s0.is_sleeping),
            dark_at_death=jnp.logical_and(died, s1.light_level < 0.5),
            ep_achievements=s1.achievements, ep_length=s1.timestep, ep_return_std=ep_std, ep_return_org=ep_org,
            position=s1.player_position)

        new_st = OrganismState(env=s1, acc=acc, sub_acc=sub_acc, counts=counts, fail_u=u, fail_refr=refr,
                               D_prev=D1, ep_return_std=ep_std, ep_return_org=ep_org)
        obs_step = (self._obs(self.base.get_obs(s1)), b1)
        obs_reset, st_reset = self.reset(k_reset)
        pick = lambda x, y: jnp.where(done, x, y)
        return jax.tree.map(pick, obs_reset, obs_step), jax.tree.map(pick, st_reset, new_st), info

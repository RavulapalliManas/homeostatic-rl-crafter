"""Organism wrapper v5 (SPEC_v5.md sections 1.3, 2, 3, 5.1-5.4, 8.1, 16.3).

Per step it returns the organism's inputs (view without inventory or body readouts; 5-component body incl. safety;
damage context; death context; previous reward and action; threat field and enclosure from the view; path-
integrated position) and the diagnostics (exact cause of death, true position, event flags).

Achievement events are exact (step with achievements zeroed; Stage 0: 0 mismatches over 37,077 steps).
Damage attribution is exact: the needs mechanism costs one health when the game's recovery counter crosses its
lower threshold; any further health lost (outside lava) is creature damage, from a zombie if one could attack
(Manhattan distance 1, cooldown 0) at t-1, else from an arrow.

Memory per environment: the Craftax state plus about 1,400 floats (previous view for path integration).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from craftax.craftax_classic.constants import DIRECTIONS, SOLID_BLOCKS, Achievement, BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

from organism.body.drive import achievement_pay
from organism.envs.failure import failure_step

N_ACH = len(Achievement)                  # 22
MAP_END = 7 * 9 * 21                      # 1323
TAIL = slice(MAP_END + 16, MAP_END + 22)  # direction (4), light, sleeping
VIEW_DIM = MAP_END + 6                    # 1329
MAX_U = 9
X0 = 3 * 9 + 4                            # flat index of the organism's own cell (row 3, column 4)

NATIVE_AWAKE = jnp.array([1 / 26, 1 / 21, 1 / 31])   # food, drink, energy units per step (Stage 0 measured)
NATIVE_ASLEEP = jnp.array([1 / 51, 1 / 41, 0.0])
NU_BAR = NATIVE_AWAKE / NATIVE_AWAKE.sum()

CAUSES = ["first_life", "zombie", "arrow", "food", "drink", "energy", "needs_several", "lava", "truncation", "unexplained"]
N_CAUSE = len(CAUSES)
DMG_DIM = 1 + 1 + 4 + 5                   # creature damage/9, needs damage, source (none, zombie, arrow, needs), direction (none, up, down, left, right)
DC_DIM = N_CAUSE + 1                      # previous life's cause (one-hot) + lifespan/1000 (capped at 3)
PLACE_EVENTS = jnp.array([Achievement.PLACE_TABLE.value, Achievement.PLACE_PLANT.value,
                          Achievement.PLACE_STONE.value, Achievement.PLACE_FURNACE.value])

_rc = np.array([[i, j] for i in range(7) for j in range(9)], float)
DIST63 = jnp.asarray(np.linalg.norm(_rc[:, None] - _rc[None], axis=-1))          # (63, 63)
NONWALK = jnp.concatenate([SOLID_BLOCKS, jnp.array([BlockType.OUT_OF_BOUNDS.value])])
CAND = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])                       # (dx, dy) = (column, row)
ACTION_TO_CAND = jnp.array([0, 1, 2, 3, 4] + [0] * 12)                             # LEFT -> (-1,0), RIGHT, UP, DOWN


@dataclass(frozen=True)
class V5Config:
    track: str = "organism"
    m_need: float = 1.0
    m_pred: float = 1.0           # scales creature damage only (spawn rates native)
    dense: bool = True            # r_loc = -D (dense) or 0 (sparse)
    health_floor: bool = False    # death impossible: health never falls below 1; lives end only at truncation
    gamma_loc: float = 0.99
    F0: float = 1.0
    eps: float = 0.2
    rho: float = 0.7
    k_rec: float = 0.05
    k_thr: float = 0.2
    k_hit: float = 0.3
    kappa_theta: float = 1.0
    r_theta: float = 2.0
    kappa_dark: float = 0.3
    c_move: float = 0.25 / 31     # energy units per move (a quarter of one awake step of native energy drain)
    c_att: float = 0.5 / 31
    c_place: float = 0.5 / 31
    c_learn: float = 0.0
    development: bool = False
    t_wean: float = 2e5
    t_inf: float = 150.0
    eps_p: float = 0.1
    tau_fail: float = 200.0
    u_thresh: float = 3.0
    refractory: int = 100
    v_thr: float = 0.1
    use_dmg: bool = True
    use_dc: bool = True
    max_timesteps: int = 10000


@struct.dataclass
class V5State:
    env: object
    world_key: jnp.ndarray    # reset root key of the currently visited world; audit only, never a policy input
    acc: jnp.ndarray          # (4,) accumulators: health (predation), food, drink, energy
    counts: jnp.ndarray       # (22,) events this life
    fail_u: jnp.ndarray
    fail_refr: jnp.ndarray
    D_prev: jnp.ndarray
    safety: jnp.ndarray
    prev_map: jnp.ndarray     # (7, 9, 21) previous view, for path integration
    p: jnp.ndarray            # (2,) path-integrated position (dx, dy) since birth
    r_prev: jnp.ndarray
    a_prev: jnp.ndarray
    dmg: jnp.ndarray          # (11,) damage context of the last step
    dc: jnp.ndarray           # (11,) death context of this life
    ep_return_std: jnp.ndarray


def drive5(b):
    return jnp.sum((1.0 - b) ** 2)


def threat_field(mp, dark, xp, cfg):
    """Theta over the 63 view cells from visible zombies and skeletons, plus darkness scaled by exposure."""
    hostile = (mp[..., 17] + mp[..., 19]).reshape(63) > 0
    return cfg.kappa_theta * (jnp.exp(-DIST63 / cfg.r_theta) * hostile[None, :]).sum(1) + cfg.kappa_dark * dark * xp


def safety_step(bs, theta0, hit, cfg):
    """SPEC_v5 3.3."""
    return jnp.clip(bs + cfg.k_rec * (1.0 - bs) - cfg.k_thr * theta0 - cfg.k_hit * hit, 0.0, 1.0)


def enclosure(mp):
    """Number of the organism's four orthogonal neighbors holding a non-walkable block."""
    blk = jnp.argmax(mp[..., :17], -1)
    nb = jnp.array([blk[2, 4], blk[4, 4], blk[3, 3], blk[3, 5]])
    return jnp.isin(nb, NONWALK).sum()


def path_delta(prev, cur, action, asleep):
    """SPEC_v5 8.1: displacement from the view shift, preferring the intended move, then no move."""
    mis = []
    for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
        i0, i1 = max(0, -dy), min(7, 7 - dy)
        j0, j1 = max(0, -dx), min(9, 9 - dx)
        mis.append(jnp.abs(cur[i0:i1, j0:j1] - prev[i0 + dy:i1 + dy, j0 + dx:j1 + dx]).sum(-1).mean())
    mis = jnp.stack(mis)
    best = mis <= mis.min() + 1e-6
    intended = jnp.where(asleep, 0, ACTION_TO_CAND[action])
    est = jnp.where(best[intended], intended, jnp.where(best[0], 0, jnp.argmax(best)))
    return CAND[est]


def direction_onehot(rel):
    """rel = (row, col) of the attacker relative to the organism -> one-hot (none, up, down, left, right)."""
    idx = jnp.where(rel[0] < 0, 1, jnp.where(rel[0] > 0, 2, jnp.where(rel[1] < 0, 3, jnp.where(rel[1] > 0, 4, 0))))
    return jax.nn.one_hot(idx, 5)


def death_context(cause, life):
    return jnp.concatenate([jax.nn.one_hot(cause, N_CAUSE), jnp.minimum(life / 1000.0, 3.0)[None]])


class OrganismEnvV5:
    def __init__(self, cfg: V5Config = V5Config()):
        self.cfg = cfg
        self.base = CraftaxClassicSymbolicEnvNoAutoReset()
        self.params = self.base.default_params.replace(max_timesteps=cfg.max_timesteps)
        self.v_dead = -5.0 / (1.0 - cfg.gamma_loc)      # D_max = 5 -> -500 at gamma 0.99

    def _obs(self, raw, st):
        cfg = self.cfg
        mp = raw[:MAP_END].reshape(7, 9, 21)
        xp = 1.0 - enclosure(mp) / 4.0
        theta = threat_field(mp, 1.0 - st.env.light_level, xp, cfg)
        body = jnp.concatenate([jnp.array([st.env.player_health, st.env.player_food, st.env.player_drink,
                                           st.env.player_energy], jnp.float32) / MAX_U, st.safety[None]])
        dmg = st.dmg if cfg.use_dmg else jnp.zeros(DMG_DIM)
        dc = st.dc if cfg.use_dc else death_context(0, 0.0)
        return dict(view=jnp.concatenate([raw[:MAP_END], raw[TAIL]]), body=body, dmg=dmg, dc=dc,
                    r_prev=st.r_prev[None], a_prev=st.a_prev, theta=theta, enc=(1.0 - xp)[None] * 4.0, p=st.p,
                    inv=raw[MAP_END:MAP_END + 12])     # inventory (12): never in the view; an input only when a trainer asks for it

    def reset(self, key, dc=None):
        raw, s = self.base.reset_env(key, self.params)
        dc = death_context(0, 0.0) if dc is None else dc
        b4 = jnp.array([s.player_health, s.player_food, s.player_drink, s.player_energy], jnp.float32) / MAX_U
        st = V5State(env=s, world_key=jax.random.key_data(key), acc=jnp.zeros(4), counts=jnp.zeros(N_ACH, jnp.int32), fail_u=jnp.float32(0.0),
                     fail_refr=jnp.int32(0), D_prev=drive5(jnp.concatenate([b4, jnp.ones(1)])), safety=jnp.float32(1.0),
                     prev_map=raw[:MAP_END].reshape(7, 9, 21), p=jnp.zeros(2, jnp.int32), r_prev=jnp.float32(0.0),
                     a_prev=jnp.int32(0), dmg=jnp.zeros(DMG_DIM), dc=dc, ep_return_std=jnp.float32(0.0))
        return self._obs(raw, st), st

    def step(self, key, st, action, t_glob=0, extra_cost=0.0, force_done=False):
        cfg = self.cfg
        k_step, k_reset = jax.random.split(key)
        s0 = st.env

        # --- game step with achievements zeroed (exact events)
        _, s1, _, _, _ = self.base.step_env(k_step, s0.replace(achievements=jnp.zeros_like(s0.achievements)), action, self.params)
        events = s1.achievements
        s1 = s1.replace(achievements=jnp.logical_or(s0.achievements, events))
        first = jnp.logical_and(events, jnp.logical_not(s0.achievements))
        r_std = first.sum().astype(jnp.float32) + 0.1 * (s1.player_health - s0.player_health)

        # --- exact damage attribution (before any wrapper edit)
        in_lava = s1.map[s1.player_position[0], s1.player_position[1]] == BlockType.LAVA.value
        nd = jnp.logical_and(s0.player_recover < -13.9, s1.player_recover == 0.0).astype(jnp.int32)
        drop = (s0.player_health - s1.player_health).astype(jnp.int32)
        cr = jnp.where(in_lava, 0, jnp.maximum(drop - nd, 0))
        zrel = s0.zombies.position - s0.player_position
        z_ok = s0.zombies.mask & (jnp.abs(zrel).sum(-1) == 1) & (s0.zombies.attack_cooldown <= 0)
        arel = s0.arrows.position - s0.player_position
        a_ok = s0.arrows.mask & (jnp.abs(arel).sum(-1) == 1)
        zombie_src = (cr > 0) & z_ok.any()
        arrow_src = (cr > 0) & ~z_ok.any()
        src = jnp.where(zombie_src, 1, jnp.where(arrow_src, 2, jnp.where(nd > 0, 3, 0)))
        rel = jnp.where(zombie_src, zrel[jnp.argmax(z_ok)], jnp.where(arrow_src & a_ok.any(), arel[jnp.argmax(a_ok)], 0))
        dmg = jnp.concatenate([jnp.array([cr / 9.0, nd], jnp.float32), jax.nn.one_hot(src, 4), direction_onehot(rel)])

        # --- development schedules (two clocks)
        ups = jnp.exp(-t_glob / cfg.t_wean) * jnp.exp(-s1.timestep / cfg.t_inf) if cfg.development else 0.0
        m_pred_eff = cfg.m_pred * (1.0 - (1.0 - cfg.eps_p) * ups)
        sub = NATIVE_AWAKE[:2] * ups

        # --- accumulators: predation (health), needs and costs (food, drink, energy)
        asleep = s0.is_sleeping
        moved = (action >= 1) & (action <= 4) & ~asleep
        face = s0.player_position + DIRECTIONS[s0.player_direction]
        mob_at = lambda m: (m.mask & jnp.all(m.position == face, -1)).any()
        attacked = (action == 5) & ~asleep & (mob_at(s0.zombies) | mob_at(s0.cows) | mob_at(s0.skeletons))
        placed = events[PLACE_EVENTS].any()
        act_cost = cfg.c_move * moved + cfg.c_att * attacked + cfg.c_place * placed
        rate = jnp.where(s1.is_sleeping, NATIVE_ASLEEP, NATIVE_AWAKE)
        dA = jnp.concatenate([((m_pred_eff - 1.0) * cr)[None],
                              (cfg.m_need - 1.0) * rate + (extra_cost + cfg.c_learn) * NU_BAR
                              + jnp.array([0.0, 0.0, 1.0]) * act_cost - jnp.concatenate([sub, jnp.zeros(1)])])
        acc = st.acc + dA
        drain = jnp.floor(jnp.maximum(acc, 0.0))
        gain = jnp.floor(jnp.maximum(-acc, 0.0))
        acc = acc - drain + gain
        units = jnp.array([s1.player_health, s1.player_food, s1.player_drink, s1.player_energy], jnp.float32)
        units = jnp.clip(units - drain + gain, 0, MAX_U)
        if cfg.health_floor:
            units = units.at[0].set(jnp.maximum(units[0], 1.0))
        dt = s1.player_food.dtype
        s1 = s1.replace(player_health=units[0].astype(dt), player_food=units[1].astype(dt),
                        player_drink=units[2].astype(dt), player_energy=units[3].astype(dt))

        timeout = s1.timestep >= self.params.max_timesteps
        dead = jnp.logical_or(in_lava, s1.player_health <= 0) if not cfg.health_floor else jnp.bool_(False)
        cut = jnp.logical_and(force_done, ~(timeout | dead))
        timeout = (timeout | cut) & ~dead  # actual death takes precedence over the time limit
        done = timeout | dead
        died = dead

        # --- observation-derived quantities, safety, body, drive
        raw1 = self.base.get_obs(s1)
        mp1 = raw1[:MAP_END].reshape(7, 9, 21)
        xp = 1.0 - enclosure(mp1) / 4.0
        theta = threat_field(mp1, 1.0 - s1.light_level, xp, cfg)
        hit = cr > 0
        safety = safety_step(st.safety, theta[X0], hit, cfg)
        b = jnp.concatenate([units / MAX_U, safety[None]])
        D = drive5(b)
        death_term = jnp.where(died, cfg.gamma_loc * self.v_dead, 0.0)
        dense_term = jnp.where(cfg.dense, -D, 0.0)
        r_loc = dense_term + death_term
        r_ach = jnp.sum(events * achievement_pay(st.counts, cfg.F0, cfg.eps, cfg.rho))
        counts = st.counts + events.astype(jnp.int32)
        valence = st.D_prev - D
        f = hit.astype(jnp.float32) + (valence < -cfg.v_thr).astype(jnp.float32)
        u, spike, refr = failure_step(st.fail_u, f, st.fail_refr, cfg.tau_fail, cfg.u_thresh, cfg.refractory)

        # --- path integration from the view shift
        p = st.p + path_delta(st.prev_map, mp1, action, asleep)
        true_rel = jnp.array([s1.player_position[1] - 32, s1.player_position[0] - 32])
        pi_err = jnp.abs(p - true_rel).sum()

        # --- cause of death (diagnostic) and the death context handed to the next life
        zero = jnp.array([units[1] == 0, units[2] == 0, (units[3] == 0) & ~s1.is_sleeping])
        need_cause = jnp.where(zero.sum() > 1, 6, 3 + jnp.argmax(zero))
        cause = jnp.where(in_lava, 7, jnp.where(zombie_src, 1, jnp.where(arrow_src, 2, jnp.where(zero.any(), need_cause, 9))))
        cause = jnp.where(died, cause, jnp.where(timeout, 8, 0))
        next_dc = death_context(cause, s1.timestep.astype(jnp.float32))

        ep_std = st.ep_return_std + r_std
        info = dict(
            r_std=r_std, r_loc=r_loc, r_ach=r_ach, events=events, first=first, died=died, timeout=timeout, done=done,
            dense_term=dense_term, death_term=death_term, cause=cause, asleep_at_death=died & asleep, dark_at_death=died & (s1.light_level < 0.5),
            ep_achievements=s1.achievements, ep_length=s1.timestep, ep_return_std=ep_std, body=b, D=D, safety=safety,
            theta0=theta[X0], enc=4.0 * (1.0 - xp), cr_dmg=cr, needs_dmg=nd, src=src, spike=spike, valence=valence,
            pi_err=pi_err, true_pos=s1.player_position, world_key=st.world_key,
            acc=acc, moved=moved, attacked=attacked, placed=placed)

        new_st = V5State(env=s1, world_key=st.world_key, acc=acc, counts=counts, fail_u=u, fail_refr=refr, D_prev=D, safety=safety, prev_map=mp1,
                         p=p, r_prev=r_loc + r_ach, a_prev=action.astype(jnp.int32), dmg=dmg, dc=st.dc, ep_return_std=ep_std)
        obs_step = self._obs(raw1, new_st)
        info["terminal_obs"] = obs_step  # final next-state observation, before the automatic reset
        obs_reset, st_reset = self.reset(k_reset, next_dc)
        pick = lambda x, y: jnp.where(done, x, y)
        return jax.tree.map(pick, obs_reset, obs_step), jax.tree.map(pick, st_reset, new_st), info

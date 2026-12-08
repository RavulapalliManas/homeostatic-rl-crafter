"""Line A on the v5 wrapper (SPEC_v5.md sections 4, 5, 16.2, 17.2-17.5): model-free PPO + GRU organism.

Input to the encoder: view (1,329) + damage context (11) + death context (11) + previous reward (1) + previous
action one-hot (17) + threat summary (max, mean, own cell) (3) + enclosure/4 (1). The 5-component body enters the
heads, so the price is a cheap one-unit difference. Price: myopic prior in value units, backward differences
(SPEC_v5 4.2); zeta pinned at 0 in Line A. Temperature tau = 1/(1 + lambda/lam_ref). Two value heads (V_loc on r_loc,
gamma 0.99; V_ext on omega * r_ach, gamma 0.997), return normalization per stream, GAE lambda 0.8, truncation
bootstraps from the last value. Cross-evaluation under a list of (m_need, m_pred) conditions at n_evals checkpoints.

Peak GPU memory per seed: rollout 48 x 96 x ~1,400 floats (26 MB) + params; evaluation eval_envs states.
Optional checkpoint output retains n_evals parameter trees; the CLI checks their
total batched size against checkpoint_max_mb before execution. Advantage diagnostics
describe the two GAE streams before the existing per-minibatch normalization.
"""
import argparse
import functools
import json
import os
import time
from dataclasses import asdict, dataclass, replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from organism.envs.organism_v5 import MAP_END, N_ACH, N_CAUSE, OrganismEnvV5, V5Config, drive5
from organism.models import slot_memory as sm
from organism.eval.crafter_metrics import crafter_score, reward_percent
from organism.train.ppo import ScannedGRU
from organism.train.ppo_organism import LIFE_EDGES, sample_lifespans
from organism.runinfo import code_sha, param_counts

UNIT = 1.0 / 9.0
LAM_EDGES = np.linspace(0, 150, 151)


@dataclass(frozen=True)
class LineAV5Config:
    total_steps: int = 1_000_000
    n_envs: int = 48
    n_steps: int = 96
    epochs: int = 4
    n_minibatches: int = 8
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma_loc: float = 0.99
    gamma_ext: float = 0.997
    gae_lambda: float = 0.8
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: int = 256
    m_need: float = 1.0
    m_pred: float = 1.0
    dense: bool = True
    health_floor: bool = False
    use_dmg: bool = True
    use_dc: bool = True
    development: bool = False
    t_wean: float = 2e5
    omega0: float = 1.0
    lam_ref: float = 18.5
    tau0: float = 1.0
    pricing: str = "on"            # "off": lambda replaced by lam_bar in the temperature rule
    lam_bar: float = 18.5
    eval_conds: str = "1,1"        # "m_need,m_pred;m_need,m_pred;..."
    n_evals: int = 8
    eval_envs: int = 64
    eval_cap: int = 500
    yoke_file: str = ""
    yoke_window: int = 50_000
    use_memory: bool = False       # Line A+: block and creature memory features (5 x 5) as extra encoder inputs
    use_position: bool = False     # Line A+: path-integrated position / 64 as extra encoder inputs
    mem_slots: int = 256
    use_inventory: bool = False    # inventory (12) as an extra encoder input (SPEC_v1 4.3 lists this as an ablation)
    eval_pricing: str = "train"    # train, on, off; independent of training action selection
    eval_temperature: float = -1.0 # positive: direct fixed evaluation temperature; -1: pricing rule
    eval_lam_bar: float = -1.0     # -1: use training lam_bar
    eval_mortality: str = "death"  # death (historical default), health_floor, train
    eval_seed: int = -1            # -1: historical training-derived keys; nonnegative: common explicit keys
    save_checkpoints: bool = False # optional curve weights; no optimizer or rollout states
    checkpoint_max_mb: float = 256.0 # total batched checkpoint parameter buffer, checked before execution
    entropy_control: str = "off"   # off, constant, need; experimental PPO coefficient feedback, not SAC
    entropy_target: float = 1.5    # nats; clipped to [0, log(17)]
    entropy_need_slope: float = 0.0 # target change per mean body deficit; either direction is permitted
    entropy_control_lr: float = 0.01
    entropy_coef_min: float = 1e-5
    entropy_coef_max: float = 1.0
    retrieval_mode: str = "off"  # off, fixed, static, dynamic, recurrent; exploratory episodic retrieval
    retrieval_slots: int = 16
    retrieval_dim: int = 32
    retrieval_steps: int = 4
    retrieval_eta: float = 0.25
    retrieval_tether: float = 0.25
    body_in_encoder: bool = False  # match context access across all pilot arms, including off
    retrieval_eval_mode: str = "train"  # train, fixed, static, empty, codebook; no-update interventions
    retrieval_bank: str = "episodic"  # episodic or fixed codebook; same writes and validity schedule

    @property
    def carry_size(self):
        return self.hidden if self.retrieval_mode == "off" else self.hidden + self.retrieval_slots * (self.retrieval_dim + 1)


def parse_conds(s):
    conds = [tuple(float(v) for v in c.split(",")) for c in s.split(";")]
    if not conds or any(len(c) != 2 or not all(np.isfinite(c)) or min(c) < 0 for c in conds):
        raise ValueError("eval_conds must contain nonnegative finite m_need,m_pred pairs")
    return conds


def executed_schedule(cfg):
    """Preserve the historical floor-to-equal-segments schedule and disclose its exact budget."""
    per_update = cfg.n_envs * cfg.n_steps
    if min(cfg.n_envs, cfg.n_steps, cfg.n_evals, cfg.n_minibatches, cfg.epochs) < 1:
        raise ValueError("environment, rollout, evaluation and optimizer counts must be positive")
    if cfg.n_envs % cfg.n_minibatches:
        raise ValueError("n_envs must be divisible by n_minibatches")
    requested_updates = cfg.total_steps // per_update
    segment_updates = requested_updates // cfg.n_evals
    if segment_updates < 1:
        raise ValueError("total_steps must allow at least one update per evaluation checkpoint")
    steps = [per_update * segment_updates * (i + 1) for i in range(cfg.n_evals)]
    return dict(requested_steps=cfg.total_steps, requested_updates=requested_updates,
                executed_updates=segment_updates * cfg.n_evals, executed_steps=steps[-1],
                checkpoint_steps=steps, steps_per_update=per_update, segment_updates=segment_updates)


def entropy_controller_step(log_coef, observed, deficit, cfg):
    """Once-per-rollout bounded feedback for PPO's entropy coefficient; no efficacy guarantee."""
    slope = cfg.entropy_need_slope if cfg.entropy_control == "need" else 0.0
    raw_target = cfg.entropy_target + slope * deficit
    target = jnp.clip(raw_target, 0.0, np.log(17.0))
    proposed = log_coef + cfg.entropy_control_lr * (target - observed)
    updated = jnp.clip(proposed, np.log(cfg.entropy_coef_min), np.log(cfg.entropy_coef_max))
    return updated, target, updated != proposed, target != raw_target


def compute_gae(rewards, values, dones, truncations, terminal_values, last_value, gamma, gae_lambda):
    """Bootstrap pure truncations from the final NEXT observation; stop recursion at every reset."""
    def step(carry, transition):
        advantage, next_value = carry
        reward, value, done, truncated, terminal_value = transition
        bootstrap = jnp.where(truncated, terminal_value, jnp.where(done, 0.0, next_value))
        delta = reward + gamma * bootstrap - value
        advantage = delta + gamma * gae_lambda * (1.0 - done) * advantage
        return (advantage, value), advantage
    return jax.lax.scan(step, (jnp.zeros_like(last_value), last_value),
                        (rewards, values, dones, truncations, terminal_values), reverse=True)[1]


class ScannedAttractorGRU(nn.Module):
    """Replayable episodic bank; each inner retrieval holds its bank fixed.

    Per environment, float32 carry uses 4 * (hidden + slots * (dim + 1)) bytes.
    The bounded configuration permits at most 64 slots of width 64. A FIFO write
    stores the current query only AFTER retrieval; reset clears the entire carry.
    """
    hidden: int
    slots: int
    dim: int
    steps: int
    mode: str
    eta: float = 0.25
    tether: float = 0.25
    empty_bank: bool = False
    retrieval_bank: str = "episodic"

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, inputs):
        from organism.models import attractor_memory as am

        ins, resets = inputs
        carry = jnp.where(resets[:, None], jnp.zeros_like(carry), carry)
        h = carry[:, :self.hidden]
        end = self.hidden + self.slots * self.dim
        bank = carry[:, self.hidden:end].reshape(-1, self.slots, self.dim)
        valid = carry[:, end:] > 0.5
        retrieval_valid = jnp.zeros_like(valid) if self.empty_bank else valid
        read_bank = bank
        if self.retrieval_bank == "codebook":
            # The fixed read vectors contain no episode information or learned parameters.
            codebook = jax.random.normal(jax.random.PRNGKey(1907), (self.slots, self.dim), dtype=bank.dtype)
            codebook = codebook / jnp.sqrt(jnp.maximum(jnp.square(codebook).sum(-1, keepdims=True), 1e-12))
            read_bank = jnp.broadcast_to(codebook, bank.shape)
        h, e = nn.GRUCell(features=self.hidden)(h, ins)
        query = nn.Dense(self.dim, name="query")(e)
        query = query / jnp.sqrt(jnp.maximum(jnp.square(query).sum(axis=-1, keepdims=True), 1e-12))
        control_hidden = nn.Dense(32, name="control_hidden")
        control_out = nn.Dense(3, kernel_init=constant(0.0), bias_init=constant(0.0), name="control_out")

        def control(x):
            return control_out(jnp.tanh(control_hidden(jnp.concatenate([query, x], -1))))

        initial_control = control(query)
        if self.mode == "fixed":
            initial_control = jnp.zeros_like(initial_control)
        if self.mode == "recurrent":
            recurrent_hidden = nn.Dense(32, name="recurrent_hidden")
            recurrent_out = nn.Dense(self.dim, name="recurrent_out")

            def refine(x, read):
                z = jnp.concatenate([query, x, read], -1)
                return recurrent_out(jnp.tanh(recurrent_hidden(z)))

            # Create parameters outside the JAX loop, then share them at every step.
            refine(query, jnp.zeros_like(query))

        def physical_parameters(m):
            beta = 8.0 + 6.0 * jnp.tanh(m[:, 0])
            field = jnp.zeros_like(query).at[:, :2].set(0.25 * jnp.tanh(m[:, 1:]))
            return beta, field

        def read_at(x, beta):
            weights = jax.vmap(am.masked_weights)(x, read_bank, retrieval_valid, beta)
            return jnp.einsum("bk,bkd->bd", weights, read_bank)

        def inner(_, state):
            x, beta = state
            m = control(x) if self.mode == "dynamic" else initial_control
            beta, field = physical_parameters(m)
            if self.mode == "recurrent":
                beta = jnp.full_like(beta, 8.0)
                x = x + self.eta * jnp.tanh(refine(x, read_at(x, beta)))
            else:
                x, _ = jax.vmap(lambda xx, bb, vv, qq, be, ff:
                    am.step(xx, bb, vv, qq, be, ff, eta=self.eta, tether=self.tether))(
                        x, read_bank, retrieval_valid, query, beta, field)
            return x, beta

        x, beta = jax.lax.fori_loop(0, self.steps, inner, (query, jnp.full(query.shape[:-1], 8.0)))
        # Only a mixture of stored vectors enters the decoder, never the field or x.
        read = read_at(x, beta)
        fused = e + nn.Dense(self.hidden, use_bias=False, name="memory_projection")(read)
        bank = jnp.concatenate([jax.lax.stop_gradient(query)[:, None], bank[:, :-1]], axis=1)
        valid = jnp.concatenate([jnp.ones((valid.shape[0], 1), bool), valid[:, :-1]], axis=1)
        packed = jnp.concatenate([h, bank.reshape(bank.shape[0], -1), valid.astype(h.dtype)], -1)
        return packed, fused


class Encoder(nn.Module):
    hidden: int
    retrieval_mode: str = "off"
    retrieval_slots: int = 16
    retrieval_dim: int = 32
    retrieval_steps: int = 4
    retrieval_eta: float = 0.25
    retrieval_tether: float = 0.25
    empty_bank: bool = False
    retrieval_bank: str = "episodic"

    @nn.compact
    def __call__(self, h, x):
        inp, resets = x
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(inp))
        e = nn.relu(nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(e))
        if self.retrieval_mode == "off":
            return ScannedGRU()(h, (e, resets))
        return ScannedAttractorGRU(self.hidden, self.retrieval_slots, self.retrieval_dim,
                                  self.retrieval_steps, self.retrieval_mode,
                                  self.retrieval_eta, self.retrieval_tether, self.empty_bank,
                                  self.retrieval_bank)(h, (e, resets))


class Heads(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, e, body):
        z = jnp.concatenate([e, body], -1)
        dense = lambda n, g: nn.Dense(n, kernel_init=orthogonal(g), bias_init=constant(0.0))
        logits = dense(17, 0.01)(nn.relu(dense(self.hidden, 2.0)(z)))
        vl = dense(1, 1.0)(nn.relu(dense(self.hidden, 2.0)(z)))[..., 0]
        vg = dense(1, 1.0)(nn.relu(dense(self.hidden, 2.0)(z)))[..., 0]
        return logits, vl, vg


class Net(nn.Module):
    hidden: int = 256
    retrieval_mode: str = "off"
    retrieval_slots: int = 16
    retrieval_dim: int = 32
    retrieval_steps: int = 4
    retrieval_eta: float = 0.25
    retrieval_tether: float = 0.25
    empty_bank: bool = False
    retrieval_bank: str = "episodic"

    def setup(self):
        self.enc = Encoder(self.hidden, self.retrieval_mode, self.retrieval_slots, self.retrieval_dim,
                           self.retrieval_steps, self.retrieval_eta, self.retrieval_tether, self.empty_bank,
                           self.retrieval_bank)
        self.hd = Heads(self.hidden)

    def __call__(self, h, x):
        return self.enc(h, x)

    def heads(self, e, body):
        return self.hd(e, body)

    def all(self, h, x, body):
        h, e = self.enc(h, x)
        return h, self.hd(e, body)


def encoder_input(obs):
    th = obs["theta"]
    stats = jnp.stack([th.max(-1), th.mean(-1), th[..., 31]], -1)
    return jnp.concatenate([obs["view"], obs["dmg"], obs["dc"], obs["r_prev"], jax.nn.one_hot(obs["a_prev"], 17),
                            stats, obs["enc"] / 4.0], -1)


def model_input(obs, extra, body_in_encoder=False):
    """One input definition for acting, sequence replay, and both bootstrap paths."""
    parts = [encoder_input(obs), extra]
    if body_in_encoder:
        parts.append(obs["body"])
    return jnp.concatenate(parts, -1)


QUERY_BLOCKS = jnp.array([sm.WATER, sm.RIPE_PLANT, sm.TABLE, sm.STONE])


def memory_step(mem, obs, t_life, k_w=4):
    """Line A+ memory: write up to k_w view cells whose content is a query type (water, ripe plant, table, stone,
    cow, zombie, skeleton), nearest to the organism first; read the five SPEC_v5 8.7 features."""
    mp = obs["view"][:MAP_END].reshape(7, 9, 21)
    blk, cr = sm.cell_contents(mp)
    salient = jnp.isin(blk, QUERY_BLOCKS) | (cr > 0)
    rows, cols = jnp.divmod(jnp.arange(63), 9)
    dist = jnp.abs(rows - 3) + jnp.abs(cols - 4)
    score = jnp.where(salient, -dist.astype(jnp.float32), -1e9)
    _, top = jax.lax.top_k(score, k_w)
    gains = jnp.where(salient[top], 1.0, -1.0)                # non-salient candidates fail the price test (0)
    cells = sm.world_cells(obs["p"])[top]
    mem, _, _ = sm.write(mem, cells, blk[top], cr[top], gains, t_life, 0.0, 0.0)
    return mem, sm.features(mem, obs["p"], t_life).reshape(-1)


def prior_price(body, gamma):
    """SPEC_v5 4.2: backward one-unit differences of the drive, in value units; forward below one unit."""
    down = body >= UNIT - 1e-6
    step = jnp.where(down, -UNIT, UNIT)
    shifted = body[..., None, :] + jnp.eye(5) * step[..., None, :]
    d0 = jax.vmap(drive5)(body.reshape(-1, 5)).reshape(body.shape[:-1])
    d1 = jax.vmap(drive5)(shifted.reshape(-1, 5)).reshape(shifted.shape[:-1])
    return jnp.maximum(jnp.where(down, d1 - d0[..., None], d0[..., None] - d1), 0.0) / (1.0 - gamma)


def make_train(cfg: LineAV5Config, evaluation_only=False):
    if cfg.retrieval_mode not in ("off", "fixed", "static", "dynamic", "recurrent"):
        raise ValueError("retrieval_mode must be off, fixed, static, dynamic, or recurrent")
    if cfg.retrieval_eval_mode not in ("train", "fixed", "static", "empty", "codebook"):
        raise ValueError("retrieval_eval_mode must be train, fixed, static, empty, or codebook")
    if cfg.retrieval_mode != "dynamic" and cfg.retrieval_eval_mode != "train":
        raise ValueError("retrieval evaluation interventions require a dynamic checkpoint")
    if cfg.retrieval_bank not in ("episodic", "codebook"):
        raise ValueError("retrieval_bank must be episodic or codebook")
    if cfg.retrieval_mode == "off" and cfg.retrieval_bank != "episodic":
        raise ValueError("a codebook bank requires retrieval to be enabled")
    if not (1 <= cfg.retrieval_slots <= 64 and 2 <= cfg.retrieval_dim <= 64 and 1 <= cfg.retrieval_steps <= 16):
        raise ValueError("retrieval requires slots in [1,64], dim in [2,64], and steps in [1,16]")
    if not (np.isfinite(cfg.retrieval_eta) and 0 < cfg.retrieval_eta <= 0.25
            and np.isfinite(cfg.retrieval_tether) and 0 <= cfg.retrieval_tether <= 1):
        raise ValueError("retrieval eta must be in (0,.25] and tether in [0,1]")
    if cfg.save_checkpoints and (cfg.n_evals > 32 or not np.isfinite(cfg.checkpoint_max_mb) or cfg.checkpoint_max_mb <= 0):
        raise ValueError("checkpoint saving requires n_evals <= 32 and a positive finite checkpoint_max_mb")
    if cfg.pricing not in ("on", "off") or cfg.eval_pricing not in ("train", "on", "off"):
        raise ValueError("pricing must be on/off; eval_pricing must be train/on/off")
    if cfg.eval_mortality not in ("death", "health_floor", "train"):
        raise ValueError("eval_mortality must be death, health_floor, or train")
    if cfg.entropy_control not in ("off", "constant", "need"):
        raise ValueError("entropy_control must be off, constant, or need")
    if cfg.eval_temperature != -1 and (not np.isfinite(cfg.eval_temperature) or cfg.eval_temperature <= 0):
        raise ValueError("eval_temperature must be -1 or a positive finite value")
    if not (cfg.lam_ref > 0 and cfg.tau0 > 0 and cfg.lam_bar >= 0):
        raise ValueError("lam_ref/tau0 must be positive and lam_bar nonnegative")
    if not all(np.isfinite(x) for x in (cfg.lam_ref, cfg.tau0, cfg.lam_bar, cfg.eval_lam_bar)) or (cfg.eval_lam_bar != -1 and cfg.eval_lam_bar < 0):
        raise ValueError("temperature and price constants must be finite; eval_lam_bar must be -1 or nonnegative")
    if cfg.entropy_control != "off":
        if cfg.pricing != "off" or cfg.eval_pricing == "on":
            raise ValueError("entropy controls require fixed training and evaluation temperatures")
        if not (0 < cfg.entropy_coef_min <= cfg.ent_coef <= cfg.entropy_coef_max and cfg.entropy_control_lr > 0):
            raise ValueError("entropy coefficient must start inside positive bounds; controller lr must be positive")
        if not all(np.isfinite(x) for x in (cfg.entropy_target, cfg.entropy_need_slope, cfg.entropy_control_lr,
                                             cfg.entropy_coef_min, cfg.entropy_coef_max)):
            raise ValueError("entropy controller settings must be finite")
    base = V5Config(m_need=cfg.m_need, m_pred=cfg.m_pred, dense=cfg.dense, health_floor=cfg.health_floor,
                    use_dmg=cfg.use_dmg, use_dc=cfg.use_dc, development=cfg.development, t_wean=cfg.t_wean,
                    gamma_loc=cfg.gamma_loc)
    env = OrganismEnvV5(base)
    conds = parse_conds(cfg.eval_conds)
    eval_floor = cfg.health_floor if cfg.eval_mortality == "train" else cfg.eval_mortality == "health_floor"
    eval_envs = [OrganismEnvV5(replace(base, m_need=mn, m_pred=mp, dense=True, health_floor=eval_floor, development=False))
                 for mn, mp in conds]
    per_update = cfg.n_envs * cfg.n_steps
    schedule = executed_schedule(cfg)
    n_updates = schedule["requested_updates"]
    seg = schedule["segment_updates"]
    mb = cfg.n_envs // cfg.n_minibatches
    net = Net(cfg.hidden, cfg.retrieval_mode, cfg.retrieval_slots, cfg.retrieval_dim,
              cfg.retrieval_steps, cfg.retrieval_eta, cfg.retrieval_tether, retrieval_bank=cfg.retrieval_bank)
    eval_mode = cfg.retrieval_eval_mode if cfg.retrieval_eval_mode in ("fixed", "static") else cfg.retrieval_mode
    eval_net = Net(cfg.hidden, eval_mode, cfg.retrieval_slots, cfg.retrieval_dim,
                   cfg.retrieval_steps, cfg.retrieval_eta, cfg.retrieval_tether,
                   empty_bank=cfg.retrieval_eval_mode == "empty",
                   retrieval_bank="codebook" if cfg.retrieval_eval_mode == "codebook" else cfg.retrieval_bank)
    if cfg.yoke_file and not evaluation_only:
        yk = np.load(cfg.yoke_file)
        yoke_cdf, yoke_edges = jnp.asarray(yk["cdf"]), jnp.asarray(yk["edges"])
    life_edges = jnp.asarray(LIFE_EDGES)
    lam_edges = jnp.asarray(LAM_EDGES)
    ex_dim = 25 * cfg.use_memory + 2 * cfg.use_position + 12 * cfg.use_inventory

    def inputs(obs, ex):
        return model_input(obs, ex, cfg.body_in_encoder)

    def mem_init(n):
        return jax.vmap(lambda _: sm.init(cfg.mem_slots))(jnp.arange(n))

    def extra_features(mem, obs, t_life):
        parts = []
        if cfg.use_memory:
            mem, mf = jax.vmap(memory_step)(mem, obs, t_life)
            parts.append(mf)
        if cfg.use_position:
            parts.append(obs["p"].astype(jnp.float32) / 64.0)
        if cfg.use_inventory:
            parts.append(obs["inv"])
        n = obs["p"].shape[0]
        return mem, (jnp.concatenate(parts, -1) if parts else jnp.zeros((n, 0)))

    def mem_reset(mem, done):
        fresh = mem_init(done.shape[0])
        return jax.tree.map(lambda f, o: jnp.where(done.reshape(-1, *([1] * (o.ndim - 1))), f, o), fresh, mem)

    def policy(params, h, obs, done, key, ex, evaluation=False):
        policy_net = eval_net if evaluation else net
        h, e = policy_net.apply(params, h, (inputs(obs, ex)[None], done[None]))
        e = e[0]
        logits, vl, vg = policy_net.apply(params, e, obs["body"], method=Net.heads)
        lam = prior_price(obs["body"], cfg.gamma_loc).sum(-1)
        pricing = cfg.eval_pricing if evaluation and cfg.eval_pricing != "train" else cfg.pricing
        lam_bar = cfg.eval_lam_bar if evaluation and cfg.eval_lam_bar >= 0 else cfg.lam_bar
        lam_used = lam if pricing == "on" else jnp.full_like(lam, lam_bar)
        tau = cfg.tau0 / (1.0 + lam_used / cfg.lam_ref)
        if evaluation and cfg.eval_temperature > 0:
            tau = jnp.full_like(tau, cfg.eval_temperature)
        lp = jax.nn.log_softmax(logits / tau[:, None])
        a = jax.random.categorical(key, lp)
        entropy = -(jnp.exp(lp) * lp).sum(-1)
        return h, a, lp[jnp.arange(a.shape[0]), a], vl, vg, lam, tau, entropy

    def evaluate(params, key):
        out = []
        for i, eenv in enumerate(eval_envs):
            k = jax.random.fold_in(key, i)
            k_reset, k_rollout = jax.random.split(k) if cfg.eval_seed >= 0 else (k, k)
            obs, st = jax.vmap(eenv.reset)(jax.random.split(k_reset, cfg.eval_envs))
            h = jnp.zeros((cfg.eval_envs, cfg.carry_size))
            mem0 = mem_init(cfg.eval_envs)

            def step(c, kk):
                st, obs, h, alive, ach, life, cause, mem = c
                ka, ks = jax.random.split(kk)
                mem, ex = extra_features(mem, obs, st.env.timestep)
                h, a, *_ = policy(params, h, obs, ~alive, ka, ex, evaluation=True)
                obs2, st2, info = jax.vmap(eenv.step)(jax.random.split(ks, cfg.eval_envs), st, a)
                mem = mem_reset(mem, info["done"])
                ach = jnp.where(alive[:, None], ach | info["events"], ach)
                life = life + alive
                cause = jnp.where(alive & info["done"], info["cause"], cause)
                alive = alive & ~info["done"]
                return (st2, obs2, h, alive, ach, life, cause, mem), None

            init = (st, obs, h, jnp.ones(cfg.eval_envs, bool), jnp.zeros((cfg.eval_envs, N_ACH), bool),
                    jnp.zeros(cfg.eval_envs, jnp.int32), jnp.zeros(cfg.eval_envs, jnp.int32), mem0)
            (_, _, _, alive, ach, life, cause, _), _ = jax.lax.scan(step, init, jax.random.split(k_rollout, cfg.eval_cap))
            out.append(dict(rates=100.0 * ach.mean(0), life=life.mean(), still_alive=alive.mean(),
                            causes=jax.nn.one_hot(cause, N_CAUSE).sum(0)))
        return jax.tree.map(lambda *x: jnp.stack(x), *out)

    if evaluation_only:
        return evaluate

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.n_minibatches * cfg.epochs)) / n_updates
        return cfg.lr * frac if cfg.anneal_lr else cfg.lr

    def train(rng):
        rng, k_init, k_env = jax.random.split(rng, 3)
        obs0, st0 = jax.vmap(env.reset)(jax.random.split(k_env, cfg.n_envs))
        h0 = jnp.zeros((cfg.n_envs, cfg.carry_size))
        inp0 = inputs(obs0, jnp.zeros((cfg.n_envs, ex_dim)))
        params = net.init(k_init, h0, (inp0[None], jnp.zeros((1, cfg.n_envs), bool)), obs0["body"][None], method=Net.all)
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr_schedule, eps=1e-5))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)

        def update(carry, _):
            ts, st, obs, done, h, rng, rn, cut, upd_i, mem = carry
            h_start = h
            window = (upd_i * per_update) // cfg.yoke_window
            t_glob = upd_i * per_update

            def env_step(c, _):
                ts, st, obs, done, h, rng, cut, mem = c
                rng, k_a, k_s, k_c = jax.random.split(rng, 4)
                mem, ex = extra_features(mem, obs, st.env.timestep)
                h, a, logp, vl, vg, lam, tau, entropy = policy(ts.params, h, obs, done, k_a, ex)
                force = (st.env.timestep + 1 >= cut) if cfg.yoke_file else jnp.zeros(cfg.n_envs, bool)
                obs2, st2, info = jax.vmap(env.step, (0, 0, 0, None, None, 0))(
                    jax.random.split(k_s, cfg.n_envs), st, a, t_glob, 0.0, force)
                d = info["done"]
                def terminal_values(_):
                    terminal = info["terminal_obs"]
                    _, terminal_extra = extra_features(mem, terminal, st.env.timestep + 1)
                    _, terminal_encoded = net.apply(ts.params, h, (inputs(
                        terminal, terminal_extra)[None], jnp.zeros((1, cfg.n_envs), bool)))
                    _, terminal_vl, terminal_vg = net.apply(ts.params, terminal_encoded[0], terminal["body"], method=Net.heads)
                    return terminal_vl, terminal_vg
                terminal_vl, terminal_vg = jax.lax.cond(info["timeout"].any(), terminal_values,
                    lambda _: (jnp.zeros_like(vl), jnp.zeros_like(vg)), operand=None)
                if cfg.yoke_file:
                    cut = jnp.where(d, sample_lifespans(k_c, yoke_cdf[jnp.minimum(window, yoke_cdf.shape[0] - 1)],
                                                        yoke_edges, cfg.n_envs), cut)
                mem = mem_reset(mem, d)
                tr = dict(inp=inputs(obs, ex), body=obs["body"], done=done, a=a, vl=vl, vg=vg, logp=logp, tau=tau,
                          rl=info["r_loc"], rg=cfg.omega0 * info["r_ach"], dense=info["dense_term"], death=info["death_term"],
                          d=d, trunc=info["timeout"], terminal_vl=terminal_vl, terminal_vg=terminal_vg)
                life_bin = jnp.clip(jnp.searchsorted(life_edges, info["ep_length"], side="right") - 1, 0, 63)
                lam_bin = jnp.clip(jnp.searchsorted(lam_edges, lam, side="right") - 1, 0, 149)
                log = dict(n_eps=d.sum(), died=info["died"].sum(), ach=(info["ep_achievements"] & d[:, None]).sum(0),
                           length=(info["ep_length"] * d).sum(), causes=(jax.nn.one_hot(info["cause"], N_CAUSE) * d[:, None]).sum(0),
                           asleep_death=info["asleep_at_death"].sum(), dark_death=info["dark_at_death"].sum(),
                           life_hist=(jax.nn.one_hot(life_bin, 64) * d[:, None]).sum(0),
                           lam_hist=jax.nn.one_hot(lam_bin, 150).sum(0), lam=lam.mean(), tau=tau.mean(),
                           D=info["D"].mean(), safety=info["safety"].mean(), cr_dmg=info["cr_dmg"].sum(),
                           needs_dmg=info["needs_dmg"].sum(), pi_err=info["pi_err"].mean(),
                           sleep=st.env.is_sleeping.mean(), enc=info["enc"].mean(), theta0=info["theta0"].mean(),
                           dense_reward=info["dense_term"].mean(), death_reward=info["death_term"].mean(),
                           achievement_reward=info["r_ach"].mean(), policy_entropy=entropy.mean(),
                           body_deficit=(1.0 - obs["body"]).mean(), timeout_count=info["timeout"].sum(),
                           timeout_bootstrap_loc_sum=jnp.where(info["timeout"], terminal_vl, 0.0).sum(),
                           timeout_bootstrap_ext_sum=jnp.where(info["timeout"], terminal_vg, 0.0).sum())
                return (ts, st2, obs2, d, h, rng, cut, mem), (tr, log)

            (ts, st, obs, done, h, rng, cut, mem), (tr, log) = jax.lax.scan(
                env_step, (ts, st, obs, done, h, rng, cut, mem), None, cfg.n_steps)

            def disc(c, t):
                R_l, R_g = c
                R_l = R_l * cfg.gamma_loc * (1 - t["done"]) + t["rl"]
                R_g = R_g * cfg.gamma_ext * (1 - t["done"]) + t["rg"]
                return (R_l, R_g), (R_l, R_g)
            (R_l, R_g), (Rs_l, Rs_g) = jax.lax.scan(disc, (rn["R_l"], rn["R_g"]), tr)

            def upd(stat, x):
                n, mean, var = stat
                bn, bm, bv = x.size, x.mean(), x.var()
                tot = n + bn
                dlt = bm - mean
                return (tot, mean + dlt * bn / tot, (var * n + bv * bn + dlt ** 2 * n * bn / tot) / tot)
            rn = dict(R_l=R_l, R_g=R_g, s_l=upd(rn["s_l"], Rs_l), s_g=upd(rn["s_g"], Rs_g), log_ent_coef=rn["log_ent_coef"])
            norm_l, norm_g = jnp.sqrt(rn["s_l"][2] + 1e-8), jnp.sqrt(rn["s_g"][2] + 1e-8)
            tr = dict(tr, rl=tr["rl"] / jnp.sqrt(rn["s_l"][2] + 1e-8), rg=tr["rg"] / jnp.sqrt(rn["s_g"][2] + 1e-8))

            _, ex_l = extra_features(mem, obs, st.env.timestep)
            h_l, e_l = net.apply(ts.params, h, (inputs(obs, ex_l)[None], done[None]))
            _, vl_last, vg_last = net.apply(ts.params, e_l[0], obs["body"], method=Net.heads)

            def gae(gamma, rk, vk, v_last):
                terminal_key = "terminal_vl" if vk == "vl" else "terminal_vg"
                return compute_gae(tr[rk], tr[vk], tr["d"], tr["trunc"], tr[terminal_key],
                                   v_last, gamma, cfg.gae_lambda)

            adv_l, adv_g = gae(cfg.gamma_loc, "rl", "vl", vl_last), gae(cfg.gamma_ext, "rg", "vg", vg_last)
            tgt_l, tgt_g = adv_l + tr["vl"], adv_g + tr["vg"]
            adv = adv_l + adv_g
            entropy_coef = jnp.exp(rn["log_ent_coef"]) if cfg.entropy_control != "off" else cfg.ent_coef

            def epoch(c, _):
                ts, rng = c
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, cfg.n_envs)
                hs = jnp.take(h_start, perm, 0).reshape(cfg.n_minibatches, mb, -1)
                sh = lambda x: jnp.swapaxes(jnp.take(x, perm, 1).reshape(x.shape[0], cfg.n_minibatches, mb, *x.shape[2:]), 0, 1)
                mbs = (hs, jax.tree.map(sh, tr), sh(adv), sh(tgt_l), sh(tgt_g))

                def mb_step(ts, m_):
                    h_mb, t, a_mb, tl, tg = m_

                    def loss_fn(p):
                        _, e = net.apply(p, h_mb, (t["inp"], t["done"]))
                        logits, vl, vg = net.apply(p, e, t["body"], method=Net.heads)
                        lp_all = jax.nn.log_softmax(logits / t["tau"][..., None])
                        logp = jnp.take_along_axis(lp_all, t["a"][..., None], -1)[..., 0]
                        ratio = jnp.exp(logp - t["logp"])
                        an = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * an).mean()
                        def vloss(v, vo, tgt):
                            vc = vo + jnp.clip(v - vo, -cfg.clip, cfg.clip)
                            return 0.5 * jnp.maximum((v - tgt) ** 2, (vc - tgt) ** 2).mean()
                        ent = -(jnp.exp(lp_all) * lp_all).sum(-1).mean()
                        vl_l, vg_l = vloss(vl, t["vl"], tl), vloss(vg, t["vg"], tg)
                        clipfrac = (jnp.abs(ratio - 1.0) > cfg.clip).mean()
                        approx_kl = ((ratio - 1.0) - jnp.log(ratio)).mean()
                        return pg + cfg.vf_coef * (vl_l + vg_l) - entropy_coef * ent, (vl_l, ent, clipfrac, approx_kl)

                    (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=g), aux + (optax.global_norm(g),)

                ts, aux = jax.lax.scan(mb_step, ts, mbs)
                return (ts, rng), aux

            (ts, rng), aux = jax.lax.scan(epoch, (ts, rng), None, cfg.epochs)
            log = jax.tree.map(lambda x: x.sum(0), log)
            for k in ("lam", "tau", "D", "safety", "pi_err", "sleep", "enc", "theta0", "dense_reward", "death_reward",
                      "achievement_reward", "policy_entropy", "body_deficit"):
                log[k] = log[k] / cfg.n_steps
            log.update(return_std_loc=norm_l, return_std_ext=norm_g, normalized_dense_abs=jnp.abs(tr["dense"]).mean() / norm_l,
                       normalized_death_abs=jnp.abs(tr["death"]).mean() / norm_l,
                       normalized_achievement_abs=jnp.abs(tr["rg"]).mean(), adv_loc_mean=adv_l.mean(), adv_ext_mean=adv_g.mean(),
                       adv_loc_std=adv_l.std(), adv_ext_std=adv_g.std(),
                       adv_loc_ext_cov=((adv_l - adv_l.mean()) * (adv_g - adv_g.mean())).mean(),
                       entropy_coefficient=entropy_coef)
            if cfg.entropy_control != "off":
                next_coef, target, clipped, target_clipped = entropy_controller_step(
                    rn["log_ent_coef"], log["policy_entropy"], log["body_deficit"], cfg)
                rn = dict(rn, log_ent_coef=next_coef)
                log.update(entropy_target=target, entropy_coefficient_clipped=clipped.astype(jnp.float32),
                           entropy_target_clipped=target_clipped.astype(jnp.float32))
            else:
                log.update(entropy_target=jnp.float32(0.0), entropy_coefficient_clipped=jnp.float32(0.0),
                           entropy_target_clipped=jnp.float32(0.0))
            log.update(vl_loss=aux[0].mean(), ent=aux[1].mean(), clipfrac=aux[2].mean(), approx_kl=aux[3].mean(),
                       gnorm=aux[4].mean())
            return (ts, st, obs, done, h, rng, rn, cut, upd_i + 1, mem), log

        def segment(carry, index):
            carry, logs = jax.lax.scan(update, carry, None, seg)
            eval_key = (jax.random.fold_in(jax.random.PRNGKey(cfg.eval_seed), index) if cfg.eval_seed >= 0
                        else jax.random.fold_in(carry[5], 7))
            outputs = (logs, evaluate(carry[0].params, eval_key))
            return carry, outputs + (carry[0].params,) if cfg.save_checkpoints else outputs

        stat0 = (jnp.float32(1e-4), jnp.float32(0.0), jnp.float32(1.0))
        rn0 = dict(R_l=jnp.zeros(cfg.n_envs), R_g=jnp.zeros(cfg.n_envs), s_l=stat0, s_g=stat0,
                   log_ent_coef=jnp.float32(np.log(max(cfg.ent_coef, 1e-12))))
        cut0 = (sample_lifespans(jax.random.fold_in(rng, 11), yoke_cdf[0], yoke_edges, cfg.n_envs)
                if cfg.yoke_file else jnp.zeros(cfg.n_envs, jnp.int32))
        carry = (ts, st0, obs0, jnp.zeros(cfg.n_envs, bool), h0, rng, rn0, cut0, jnp.int32(0), mem_init(cfg.n_envs))
        carry, outputs = jax.lax.scan(segment, carry, jnp.arange(cfg.n_evals))
        logs, evs = outputs[:2]
        result = (jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), logs), evs, carry[0].params)
        return result + (outputs[2],) if cfg.save_checkpoints else result

    return train, n_updates


def summarize(logs, evs, cfg):
    n_eps = logs["n_eps"].sum(1)
    rates = 100.0 * logs["ach"].sum(1) / np.maximum(n_eps[:, None], 1)
    ev_score = crafter_score(evs["rates"])                         # (seeds, n_evals, n_cond)
    auc = ev_score.mean(1)
    causes = logs["causes"].sum((0, 1))
    lam_hist = logs["lam_hist"].sum((0, 1))
    lam_med = float(LAM_EDGES[np.searchsorted(np.cumsum(lam_hist) / lam_hist.sum(), 0.5)])
    return dict(
        train_score_per_seed=crafter_score(rates).tolist(), train_reward_pct_per_seed=reward_percent(rates).tolist(),
        episodes_per_seed=n_eps.tolist(), mean_lifespan=float(logs["length"].sum() / max(n_eps.sum(), 1)),
        eval_conds=parse_conds(cfg.eval_conds), eval_score=ev_score.tolist(), eval_life=evs["life"].tolist(),
        eval_still_alive=evs["still_alive"].tolist(), eval_causes=evs["causes"].sum((0, 1)).tolist(),
        auc_per_seed_condition=auc.tolist(), auc_mean_condition=auc.mean(0).tolist(),
        auc_sd_condition=auc.std(0, ddof=1).tolist() if auc.shape[0] > 1 else None,
        train_causes={c: int(v) for c, v in zip(["first_life", "zombie", "arrow", "food", "drink", "energy",
                                                 "needs_several", "lava", "truncation", "unexplained"], causes)},
        median_lambda_prior=lam_med, safety_mean=float(logs["safety"].mean()), pi_err_mean=float(logs["pi_err"].mean()),
        sleep_frac=float(logs["sleep"].mean()), asleep_deaths=int(logs["asleep_death"].sum()),
        dark_deaths=int(logs["dark_death"].sum()), deaths=int(logs["died"].sum()),
        # per-seed means over all updates of the step-size quantities (per update: logs.npz)
        step_size={k: logs[k].mean(1).tolist() for k in ("approx_kl", "clipfrac", "gnorm", "ent", "tau")},
        reward_diagnostics={k: logs[k].mean(1).tolist() for k in (
            "dense_reward", "death_reward", "achievement_reward", "return_std_loc", "return_std_ext",
            "normalized_dense_abs", "normalized_death_abs", "normalized_achievement_abs", "adv_loc_mean", "adv_ext_mean",
            "adv_loc_std", "adv_ext_std", "adv_loc_ext_cov")},
        entropy_diagnostics={k: logs[k].mean(1).tolist() for k in (
            "entropy_coefficient", "entropy_target", "policy_entropy", "body_deficit",
            "entropy_coefficient_clipped", "entropy_target_clipped")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_params", type=lambda s: s.lower() == "true", default=True)
    for f, v in asdict(LineAV5Config()).items():
        ap.add_argument(f"--{f}", type=(lambda s: s.lower() == "true") if isinstance(v, bool) else type(v), default=v)
    args = ap.parse_args()
    source_sha = code_sha()
    cfg = LineAV5Config(**{k: getattr(args, k) for k in asdict(LineAV5Config())})
    train, n_updates = make_train(cfg)
    if args.seeds < 1:
        ap.error("seeds must be positive")
    schedule = executed_schedule(cfg)
    if any(os.path.exists(os.path.join(args.out, name)) for name in ("summary.json", "params.msgpack", "logs.npz", "evals.npz", "checkpoints.json")):
        ap.error("output contains existing run artifacts; choose a new --out path")
    keys = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
    if cfg.save_checkpoints:
        if cfg.n_evals > 32 or cfg.checkpoint_max_mb <= 0:
            ap.error("checkpoint saving requires n_evals <= 32 and a positive checkpoint_max_mb")
        shapes = jax.eval_shape(jax.vmap(train), keys)[3]
        checkpoint_bytes = sum(int(np.prod(x.shape)) * np.dtype(x.dtype).itemsize for x in jax.tree.leaves(shapes))
        if checkpoint_bytes > cfg.checkpoint_max_mb * 1024 ** 2:
            ap.error(f"checkpoint parameter buffer needs {checkpoint_bytes} bytes; exceeds checkpoint_max_mb")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    result = jax.block_until_ready(jax.jit(jax.vmap(train))(keys))
    logs, evs, params = result[:3]
    wall = time.time() - t0
    if args.save_params:
        from flax import serialization
        open(f"{args.out}/params.msgpack", "wb").write(serialization.to_bytes(jax.device_get(params)))
    if cfg.save_checkpoints:
        from flax import serialization
        checkpoint_dir = os.path.join(args.out, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        entries = []
        for i, steps in enumerate(schedule["checkpoint_steps"]):
            name = f"checkpoints/params_{steps:09d}.msgpack"
            weights = jax.tree.map(lambda x: np.asarray(x[:, i]), result[3])
            with open(os.path.join(args.out, name), "wb") as f:
                f.write(serialization.to_bytes(weights))
            entries.append(dict(index=i, executed_steps=steps, path=name))
        with open(os.path.join(args.out, "checkpoints.json"), "w") as f:
            json.dump(dict(config=asdict(cfg), code_sha=source_sha, seed0=args.seed0, n_seeds=args.seeds,
                           checkpoints=entries, scope="full_curve"), f, indent=1)
    logs, evs = jax.tree.map(np.asarray, (logs, evs))
    np.savez_compressed(f"{args.out}/logs.npz", **logs)
    np.savez_compressed(f"{args.out}/evals.npz", **evs)
    s = summarize(logs, evs, cfg)
    s.update(config=asdict(cfg), seed0=args.seed0, n_seeds=args.seeds, n_updates=n_updates, schedule=schedule,
             executed_steps=schedule["executed_steps"], executed_updates=schedule["executed_updates"],
             checkpoint_steps=schedule["checkpoint_steps"], eval_seed=cfg.eval_seed, wall_s=wall, code_sha=source_sha,
             ending_code_sha=code_sha(), source_changed_during_run=code_sha() != source_sha,
             param_count=param_counts(params, args.seeds))
    json.dump(s, open(f"{args.out}/summary.json", "w"), indent=1)
    print(json.dumps(dict(auc=s["auc_mean_condition"], train=float(np.mean(s["train_score_per_seed"])),
                          life=s["mean_lifespan"], lam_med=s["median_lambda_prior"], wall_s=wall,
                          kl=float(np.mean(s["step_size"]["approx_kl"])), clipfrac=float(np.mean(s["step_size"]["clipfrac"])))), flush=True)


if __name__ == "__main__":
    main()

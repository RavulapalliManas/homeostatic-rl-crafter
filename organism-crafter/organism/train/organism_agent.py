"""Line B on the v5 wrapper. Repaired mode uses logged transition targets and rejects uncertified planning.

`--preset repaired_base` supplies the fixed-temperature module-free control. `repaired_wm` adds an isolated
logged-transition world model and death head. `legacy_mode=True` explicitly restores privileged other-action
simulator targets and the historical, uncertified planner. Their query costs are recorded separately.

Per environment step the agent:
 1. perceives the view (CNN tokens), scores its last prediction against the logged next view;
    legacy mode instead uses other-action views -> surprise S and curiosity I;
 2. computes the prior price and arousal; the priority map weights the cell tokens;
 3. reads memory (nearest water, food, table, stone, threat) and the place code of its path-integrated position;
 4. runs the encode pass (K loops of one block), halts at the first loop whose predicted gain is below the price
    of a loop, blends the learned price by zeta, samples an action at temperature tau;
 5. updates the prefrontal state, predicts the next view for the chosen action, writes up to k_w cells to memory
    when the gain exceeds the price, and pays loops and writes through the wrapper's accumulators.
Training uses PPO on both reward streams, per-loop values, logged code CE and normalized latent regression,
body changes, events and death. Legacy mode retains InfoNCE with oracle negatives. Sampled-depth PPO uses
the joint depth/action likelihood because depth affects the recurrent state. Training-fit errors are not held-out validation.

Peak GPU memory per seed (size S): rollout 48 x 96 x (17 x 63 int16 codes + ~1,600 floats) (about 40 MB); training
forward per minibatch 96 x 6 x (2K block passes of 73 x 64) with remat, plus 17 x 63 negative tokens per step.
"""
import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from craftax.craftax_classic.constants import BlockType

from organism.envs.organism_v5 import MAP_END, N_ACH, N_CAUSE, NU_BAR, OrganismEnvV5, V5Config
from organism.eval.crafter_metrics import crafter_score, decision_gate, decision_metrics, reward_percent
from organism.models import slot_memory as sm
from organism.models.organism_net import NO_ACTION, OrgNet, codes_from_map, flat_input, map_from_codes, place_code
from organism.runinfo import code_sha, param_counts
from organism.body.drive import achievement_pay
from organism.envs.organism_v5 import drive5
from organism.train.ppo_v5 import parse_conds, prior_price

UNIT = 1.0 / 9.0
SIZES = dict(S=dict(d=64, heads=4, K=2, d_h=64, M=256, k_w=4, N_c=8, L_max=4),
             M=dict(d=128, heads=4, K=4, d_h=128, M=1024, k_w=4, N_c=16, L_max=8))
LAM_BINS = jnp.array([0.5, 1.0, 2.0])          # lambda / lambda_ref bin edges for depth selection (4 bins)
INTENDED = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]] + [[0, 0]] * 12)   # (dx, dy) per action
NU5 = jnp.concatenate([jnp.zeros(1), NU_BAR, jnp.zeros(1)])     # cost direction over (h, f, d, e, s)
QUERY_BLK = jnp.array([sm.WATER, sm.RIPE_PLANT, sm.TABLE, sm.STONE])
MOVE_DELTAS = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], jnp.int32)
PLANNING_SCHEMA = "logged_stochastic_v1"


# --- v7 helpers: pure functions, each with a planted-data test in tests/test_lineB_v7.py ---

def input_price(prior, Lam_prev, lrn_prev, zeta, valid, mode):
    """The price the inputs read, (n, 5). "prior": the prior price of the current body. "actual" (BUILD_v6): last step's
    blended price, which with zeta 0 never re-reads the body. "blend" (v7): (1 - zeta) * prior(current body) + zeta * last
    step's learned price."""
    if mode == "actual":
        return jnp.where(valid[:, None], Lam_prev, prior)
    if mode == "blend":
        return jnp.where(valid[:, None], (1.0 - zeta) * prior + zeta * lrn_prev, prior)
    return prior


def halt_probs(eta):
    """Depth distribution from halting logits eta (K, ...): stop after loop k with probability sigmoid(eta_k) if loop k is
    reached; the last loop always stops. Returns q (K, ...), summing to 1 over K."""
    h = jax.nn.sigmoid(eta).at[-1].set(1.0)
    reach = jnp.concatenate([jnp.ones_like(h[:1]), jnp.cumprod(1.0 - h[:-1], 0)], 0)
    return reach * h


def mixture_logp(logits, eta, tau):
    """Log-probabilities (..., 17) of the policy that mixes the K loop policies by the depth distribution:
    pi(a) = sum_k q_k softmax(logits_k / tau)(a). logits (K, ..., 17), eta (K, ...), tau (...)."""
    lp = jax.nn.log_softmax(logits / tau[..., None], -1)
    return jax.nn.logsumexp(jnp.log(halt_probs(eta) + 1e-12)[..., None] + lp, axis=0)


def write_candidates(att, blk, cr, k_w, mode):
    """Memory write candidates (..., k_w) and whether each may be written. "att": the top-k attention cells (v5).
    "salient" (v7): the top-k attention cells among those holding water, a ripe plant, a table, stone or a creature."""
    if mode == "salient":
        ok = jnp.isin(blk, QUERY_BLK) | (cr > 0)
        _, top = jax.lax.top_k(jnp.where(ok, att, -1.0), k_w)
        return top, jnp.take_along_axis(ok, top, -1)
    _, top = jax.lax.top_k(att, k_w)
    return top, jnp.ones(top.shape, bool)


def joint_depth_logp(logits, eta, tau, depth, action):
    """Log p(depth, action). Depth selects the next recurrent state and must receive trajectory credit."""
    lp = jax.nn.log_softmax(logits / tau[..., None], -1)
    joint = lp + jnp.log(halt_probs(eta) + 1e-12)[..., None]
    chosen = jnp.take_along_axis(joint, depth[None, ..., None], 0)[0]
    return jnp.take_along_axis(chosen, action[..., None], -1)[..., 0]


def normalized_latent_error(predicted, target):
    """Per-cell error on logged targets; no counterfactual simulator query is required."""
    norm = lambda x: x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
    return ((norm(predicted) - norm(target)) ** 2).sum(-1)


def generalized_advantage(reward, value, last_value, done, timeout, terminal_value, gamma, gae_lambda):
    """GAE with the true final-state value at truncation; reset observations never supply that value."""
    def step(carry, row):
        advantage, next_value = carry
        r, v, ended, truncated, final_value = row
        bootstrap = jnp.where(truncated, final_value, next_value * (1.0 - ended))
        delta = r + gamma * bootstrap - v
        advantage = delta + gamma * gae_lambda * (1.0 - ended) * advantage
        return (advantage, v), advantage
    return jax.lax.scan(step, (jnp.zeros_like(last_value), last_value),
                        (reward, value, done, timeout, terminal_value), reverse=True)[1]


def distill_loss(logp, planned, mean_all):
    """Planner distillation: -log pi of planned actions. mean_all False (v5): averaged over planned samples, so each one
    weighs 1 / n_planned; True (v7): averaged over all samples, the same weight per sample as the PPO term."""
    den = planned.size if mean_all else jnp.maximum(planned.sum(), 1.0)
    return (-logp * planned).sum() / den


def clip_tree(g, max_norm):
    """Scale a gradient tree to global norm <= max_norm."""
    sc = jnp.minimum(1.0, max_norm / (optax.global_norm(g) + 1e-8))
    return jax.tree.map(lambda x: x * sc, g)


def simulator_chain(env, state, actions, key, gamma_ext=0.997, extra_cost=0.0):
    """Privileged fixed-action diagnostic, capped at 32 steps. It never feeds the policy or training loss.

    Returns separate discounted reward streams and per-step simulator evidence. Queries after termination
    remain counted because scan still executes them, but their outcomes do not enter the chain's return.
    """
    if actions.ndim != 1 or not 0 < actions.shape[0] <= 32:
        raise ValueError("simulator_chain requires one fixed sequence containing 1 to 32 actions")
    def step(carry, inp):
        st, alive = carry
        a, k = inp
        _, nxt, info = env.step(k, st, a, extra_cost=extra_cost)
        record = dict(r_loc=info["r_loc"] * alive, r_ach=info["r_ach"] * alive, alive=alive,
                      died=info["died"] & alive, done=info["done"] & alive, body=info["body"],
                      position=info["true_pos"], events=info["events"], counts_before=st.counts)
        return (nxt, alive & ~info["done"]), record
    _, rows = jax.lax.scan(step, (state, jnp.bool_(True)), (actions, jax.random.split(key, actions.shape[0])))
    time = jnp.arange(actions.shape[0])
    return dict(rows=rows, local_return=(env.cfg.gamma_loc ** time * rows["r_loc"]).sum(),
                achievement_return=(gamma_ext ** time * rows["r_ach"]).sum(),
                simulator_queries=jnp.int32(actions.shape[0]), privileged_diagnostic=jnp.bool_(True))


def simulator_rank_chains(env, state, chains, key, gamma_ext=0.997, local_scale=1.0, achievement_scale=1.0, extra_cost=0.0):
    """Rank fixed sequences by finite-horizon simulator return with explicit stream scales and common randomness.

    This privileged diagnostic has no bootstrap and is not a production learned planner.
    """
    if chains.ndim != 2 or not 0 < chains.shape[0] <= 17:
        raise ValueError("simulator_rank_chains requires 1 to 17 fixed action sequences")
    results = jax.vmap(lambda actions: simulator_chain(env, state, actions, key, gamma_ext, extra_cost))(chains)
    scores = results["local_return"] / local_scale + results["achievement_return"] / achievement_scale
    return dict(scores=scores, best=jnp.argmax(scores), traces=results,
                simulator_queries=results["simulator_queries"].sum(), privileged_diagnostic=jnp.bool_(True))


def planning_config_identity(cfg):
    irrelevant = {"planning_validation", "planning_test_fixture", "force_plan_depth", "use_planning",
                  "total_steps", "n_envs", "n_steps", "epochs", "n_minibatches", "lr", "anneal_lr", "n_evals"}
    return {name: value for name, value in asdict(cfg).items() if name not in irrelevant}


def expected_decision_metrics(predicted, actual_draws, predicted_death, death_draws):
    """Rank candidate expected returns per world; retain individual draws only for hazard/calibration counts."""
    pred, draws, probability, labels = map(np.asarray, (predicted, actual_draws, predicted_death, death_draws))
    if draws.ndim != 3 or draws.shape[0] != pred.shape[0] or draws.shape[2] != pred.shape[1] or labels.shape != draws.shape:
        raise ValueError("expected-return validation needs matching world/sample/candidate draw arrays")
    means = draws.mean(1)
    metrics = decision_metrics(pred, means)
    repeat = lambda values: np.repeat(values[:, None, :], draws.shape[1], axis=1).reshape(-1, pred.shape[1])
    hazard = decision_metrics(repeat(pred), repeat(means), repeat(probability), labels.reshape(-1, pred.shape[1]))
    metrics.update({key: value for key, value in hazard.items() if key.startswith(("death_", "missed_", "safe_", "false_death_"))})
    metrics.update(simulator_draws_per_world=draws.shape[1], expected_return_worlds=draws.shape[0])
    return metrics


def parameter_sha(params):
    from flax import serialization
    return hashlib.sha256(serialization.to_bytes(jax.device_get(params))).hexdigest()


def world_key_id(value):
    if isinstance(value, str) and ":" in value:
        return value
    pair = np.asarray([0, value] if np.isscalar(value) else value, dtype=np.uint32)
    if pair.shape != (2,):
        raise ValueError("world key must be a seed or uint32 pair")
    return f"{int(pair[0])}:{int(pair[1])}"


def checkpoint_training_exposure(directory, seed_index, params, cfg):
    """Reconstruct visited world roots from the checkpoint's dense log and bind them to these parameters.

    Exposure loading is capped at 512 MiB uncompressed. Unknown historical exposure cannot pass admission.
    """
    from flax import serialization
    import zipfile
    summary = json.load(open(os.path.join(directory, "summary.json")))
    if summary.get("source_changed_during_run") or not summary.get("world_exposure_recorded"):
        raise ValueError("checkpoint lacks a fixed-source visited-world exposure record")
    saved_cfg = AgentConfig(**summary["config"])
    if planning_config_identity(saved_cfg) != planning_config_identity(cfg):
        raise ValueError("exposure checkpoint behavior configuration does not match validation")
    path = os.path.join(directory, "logs.npz")
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("world_keys.npy")
        if member.file_size > 512 * 1024 ** 2:
            raise ValueError("visited-world log exceeds the 512 MiB validation read cap")
    with np.load(path) as data:
        rows = np.asarray(data["world_keys"][seed_index], np.uint32).reshape(-1, 2)
    unique = np.unique(rows, axis=0)
    if not len(unique):
        raise ValueError("visited-world exposure is empty")
    params_path = os.path.join(directory, "params.msgpack")
    if os.path.getsize(params_path) > 512 * 1024 ** 2:
        raise ValueError("checkpoint parameter file exceeds the 512 MiB validation read cap")
    stacked = serialization.msgpack_restore(open(params_path, "rb").read())
    saved_params = jax.tree.map(lambda value: jnp.asarray(value[seed_index]), stacked)
    model_identity = parameter_sha(saved_params) if params is None else parameter_sha(params)
    if parameter_sha(saved_params) != model_identity:
        raise ValueError("visited-world exposure belongs to a different saved model")
    digest = hashlib.sha256(unique.astype("<u4", copy=False).tobytes()).hexdigest()
    return {world_key_id(pair) for pair in unique}, dict(checkpoint=os.path.abspath(directory), seed_index=seed_index,
              unique_worlds=len(unique), exposure_sha=digest, model_sha=model_identity, source="dense visited-world roots in logs.npz")


def validate_planning_artifact(path, cfg):
    """Verify a recorded gate; passing it remains scoped to its checkpoint, keys and thresholds."""
    with open(path) as handle:
        record = json.load(handle)
    if record.get("schema") != PLANNING_SCHEMA or record.get("code_sha") != code_sha():
        raise ValueError("planning validation schema/source does not match this implementation")
    if record.get("source_changed_during_run") or record.get("bootstrap") is not False or record.get("prefix_failures"):
        raise ValueError("planning validation must use fixed source and the finite-horizon no-bootstrap objective")
    if record.get("model_config") != planning_config_identity(cfg):
        raise ValueError("planning validation does not match the model/environment configuration")
    development, confirmation = record.get("development_world_keys", []), record.get("confirmation_world_keys", [])
    if not development or not confirmation or {world_key_id(k) for k in development} & {world_key_id(k) for k in confirmation}:
        raise ValueError("planning validation needs disjoint development and confirmation world keys")
    if not record.get("decisions_frozen_before_confirmation") or not record.get("model_sha"):
        raise ValueError("planning validation lacks frozen decisions or checkpoint identity")
    exposure = record.get("training_exposure")
    if not exposure:
        raise ValueError("training exposure is unknown; this artifact is diagnostic-only")
    exposure = dict(exposure)
    if not os.path.isabs(exposure["checkpoint"]):
        exposure["checkpoint"] = os.path.abspath(os.path.join(os.path.dirname(path), exposure["checkpoint"]))
    visited, reconstructed_exposure = checkpoint_training_exposure(exposure["checkpoint"], exposure["seed_index"], None, cfg)
    if reconstructed_exposure != exposure or exposure["model_sha"] != record["model_sha"]:
        raise ValueError("training exposure/checkpoint identity changed after validation")
    if visited & {world_key_id(k) for k in development + confirmation}:
        raise ValueError("validation world keys overlap the checkpoint's visited training worlds")
    reconstructed = expected_decision_metrics(record["predicted_returns"], record["actual_return_draws"],
                                               record["predicted_death"], record["actual_death_draws"])
    if not decision_gate(reconstructed, **record["thresholds"])["passes"]:
        raise ValueError("held-out planning decision gate failed")
    scales = record.get("return_scales", [])
    if len(scales) != 2 or not all(np.isfinite(x) and x > 0 for x in scales):
        raise ValueError("planning validation needs two positive return scales")
    return record


def sample_model_transition(code_logits, body_delta, event_logits, death_logit, context, state, key, gamma_loc):
    """Sample a factored logged-transition model; no simulator call or intended-motion substitute occurs here."""
    keys = jax.random.split(key, 7)
    alive = state["alive"]
    codes = jax.random.categorical(keys[0], code_logits).astype(jnp.int16)
    body = jnp.clip(state["body"] + body_delta, 0.0, 1.0)
    events = jax.random.bernoulli(keys[1], jax.nn.sigmoid(event_logits)) & alive[..., None]
    physical_death = (body[..., 0] <= 0) | (codes[..., 31] // 5 == BlockType.LAVA.value)
    died = (jax.random.bernoulli(keys[2], jax.nn.sigmoid(death_logit)) | physical_death) & alive
    delta = MOVE_DELTAS[jax.random.categorical(keys[3], context["move_logits"])]
    direction = jax.nn.one_hot(jax.random.categorical(keys[4], context["direction_logits"]), 4)
    asleep = jax.random.bernoulli(keys[5], jax.nn.sigmoid(context["sleep_logit"])).astype(jnp.float32)
    tail = jnp.concatenate([direction, jax.nn.sigmoid(context["light_logit"])[..., None], asleep[..., None]], -1)
    damage = context["damage_raw"]
    source_key, direction_key = jax.random.split(keys[6])
    dmg = jnp.concatenate([jax.nn.sigmoid(damage[..., :2]),
                           jax.nn.one_hot(jax.random.categorical(source_key, damage[..., 2:6]), 4),
                           jax.nn.one_hot(jax.random.categorical(direction_key, damage[..., 6:11]), 5)], -1)
    pay = achievement_pay(state["counts"], 1.0, 0.2, 0.7)
    r_ach = (events * pay).sum(-1)
    r_loc = -jnp.sum((1.0 - body) ** 2, -1) * alive - gamma_loc * 5.0 / (1.0 - gamma_loc) * died
    nxt = dict(state, codes=codes, body=body, p=state["p"] + delta, tail=tail, theta=context["theta"], dmg=dmg,
               inv=jnp.maximum(state["inv"] + context["inventory_delta"], 0.0),
               counts=state["counts"] + events.astype(state["counts"].dtype), r_prev=(r_loc + r_ach)[..., None],
               alive=alive & ~died, dead=state.get("dead", jnp.zeros_like(alive)) | died, t=state["t"] + 1)
    return nxt, dict(r_loc=r_loc, r_ach=r_ach, died=died, events=events, displacement=delta)


@dataclass(frozen=True)
class AgentConfig:
    legacy_mode: bool = False      # explicit reproduction of oracle negatives and uncertified planner semantics
    planning_validation: str = ""  # JSON validation record; fresh held-out decision gate required for repaired planning
    planning_test_fixture: bool = False  # planted tests only; main refuses this flag
    force_plan_depth: int = 0      # test fixture: fixed depth, no accuracy warm-up; never accepted by production CLI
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
    max_grad_norm: float = 1.0
    c_V: float = 0.5
    c_WM: float = 1.0
    c_a: float = 0.1
    c_eta: float = 0.1
    c_lc: float = 0.1
    tau_c: float = 0.1
    n_batch_neg: int = 8
    size: str = "S"
    m_need: float = 1.0
    m_pred: float = 1.0
    use_dmg: bool = True
    use_dc: bool = True
    omega0: float = 1.0
    kappa0: float = 0.1
    lam_ref: float = 18.5
    tau0: float = 1.0
    c_loop: float = 0.002
    c_write: float = 0.0005
    c_slot: float = 0.002
    alpha_m: float = 0.2
    beta_m: float = 1.0
    b_w: float = 1.0
    b_l: float = 0.5
    b_a: float = 0.5
    u_off: float = 0.3
    eps_V: float = 0.0            # 0 disables the learned price (zeta stays 0)
    T_zeta: float = 5e4
    t_freeze: int = 200_000
    use_memory: bool = True
    use_pi: bool = True
    use_priority: bool = True
    use_emotion: bool = True
    use_halting: bool = True
    use_curiosity: bool = True
    use_planning: bool = False
    wm_sep: bool = False           # diagnostic: world model in its own block on stop-gradient input (no gradient to the trunk)
    grad_split: bool = False       # clip the RL gradient and the auxiliary gradient separately, then add
    final_ln: bool = False         # backbone options (BUILD_v6 Stage 1), see OrgNet
    pool: bool = False
    flat_skip: bool = False
    # BUILD_v6 fixes (4 Oct); every default keeps the SPEC_v5 behaviour
    curiosity: str = "lp"          # fix 1: "lp" learning progress (v5); "error" per-step prediction error; "disagree" head disagreement;
                                   # "ens": disagreement above its running level, extra heads trained on bootstrap halves of the batch
    n_wm_heads: int = 1            # fix 1: next-cell heads (>= 2 for "disagree")
    cur_share: float = 0.0         # fix 1: > 0 = target share of the extrinsic return held by a controller on kappa
    pri_value: float = 0.0         # fix 2: weight of value relevance |dV/dE(x)| in the priority target
    code_head: bool = False        # fix 3: decode predicted cells to codes (trained with cross-entropy)
    c_code: float = 1.0
    plan_decode: bool = False      # fix 3: imagined views are decoded to codes and re-perceived before re-encoding
    plan_gate: str = "acc"         # fix 3: "acc" = one-step accuracy >= a_min; "adv" = accuracy >= a_floor, the depth bandit decides
    a_floor: float = 0.6
    wm_epochs: int = 0             # fix 3: extra world-model-only passes over each rollout
    n_vheads: int = 1              # fix 4: local-value heads (>= 2 for the disagreement gate)
    price_gate: str = "loss"       # fix 4: "loss" (v5, eps_V) or "snr" (one-unit value difference / head disagreement)
    snr_thr: float = 1.0
    price_bound: bool = False      # fix 4: learned price clipped to [0.5, 2] x the prior price
    temp_mode: str = "price"       # fix 4: "price" = tau from lambda (v5); "fixed" = tau_fixed (Stage 0: fixed beat price-set)
    tau_fixed: float = 0.407
    # wiring fixes (4 Oct audit, checks/wiring_audit_2026-10-04.md); every default keeps the earlier behaviour
    att_mode: str = "input"        # "input": gain on the cell tokens (removed by the block's pre-LayerNorm); "bias": log gain on the attention logits
    flat_gain: bool = False        # the flat-view path reads each cell scaled by its attention gain (63 x att, mean 1)
    price_in: str = "prior"        # "prior": inputs read the prior price; "actual": they read last step's price (prior + learned);
                                   # with zeta 0 "actual" never re-reads the body, so the price stays at its birth value (v7 fix: "blend")
    wm_to_policy: bool = False     # the world model's summary token after the last action feeds the policy (needs wm_sep)
    # v7 fixes (15 Oct systems review; research/organism-theory-2026-10/PROPOSAL.md §0.2). Every default keeps the BUILD_v6
    # behaviour when legacy_mode=True. Repaired mode uses logged targets and blocks uncertified planning.
    halt_mode: str = "eta"         # "eta": halt at the first loop whose predicted value gain is below the loop price (v5; the
                                   # target has mean near 0, so the decision never learned); "mix": the policy is a mixture over
                                   # depths with learned halting probabilities, trained through the PPO loss plus a ponder cost
    c_ponder: float = 0.01         # "mix": loss per expected extra loop, times lambda / lambda_ref (the body prices thinking)
    wm_tok_ln: bool = False        # LayerNorm on the world-model token before it re-enters the policy (the W NaN path)
    clip_wm_pass: bool = False     # clip the world-model-only pass under grad_split (it ran unclipped Adam)
    write_select: str = "att"      # "att": top-k attention (v5; attention is near uniform, so cells are near arbitrary);
                                   # "salient": top-k attention among cells holding water, a ripe plant, a table, stone or a creature
    arousal_weights: bool = True   # per-sample loss weights mu = 1 + b_l * u (v5, no measured target); False: mu = 1
    plan_units: str = "raw"        # "norm": chain values and the thinking price in normalized-return units, like the bandit score
    distill_mean: bool = False     # planner distillation averaged over all samples (v5 averaged over planned ones only)
    c_think: float = 0.001
    c_pl: float = 0.5
    a_min: float = 0.8
    T_pl: int = 100_000
    s_thr: float = 2.0
    eps_L: float = 0.1
    eval_conds: str = "1,1"
    n_evals: int = 8
    eval_envs: int = 64
    eval_cap: int = 500


# --- Presets: one named configuration per arm, so run scripts do not carry flag strings of their own ---
BACKBONE = dict(final_ln=True, pool=True, flat_skip=True, wm_sep=True, grad_split=True, t_freeze=10 ** 9, temp_mode="fixed")
NO_MODULES = dict(use_memory=False, use_pi=False, use_priority=False, use_emotion=False, use_halting=False,
                  use_curiosity=False, c_a=0.0, c_lc=0.0, c_eta=0.0)
V7_FIXES = dict(att_mode="bias", price_in="blend", wm_tok_ln=True, clip_wm_pass=True, halt_mode="mix",
                write_select="salient", arousal_weights=False, plan_units="norm", distill_mean=True)
PRESETS = dict(
    legacy=dict(legacy_mode=True),
    repaired_base=dict(BACKBONE, **NO_MODULES, c_WM=0.0, legacy_mode=False),
    repaired_wm=dict(BACKBONE, **NO_MODULES, c_WM=1.0, code_head=True, legacy_mode=False),
    B=dict(BACKBONE, **NO_MODULES, legacy_mode=True),     # historical BUILD_v6 Stage 2 arm B
    v7_base=dict(BACKBONE, **NO_MODULES, **V7_FIXES),     # repaired targets; modules are switched on one at a time
    v7_full=dict(BACKBONE, **V7_FIXES, curiosity="ens", n_wm_heads=3, cur_share=0.01, pri_value=1.0, code_head=True,
                 wm_epochs=1, wm_to_policy=True),         # SMOKE TEST ONLY (15 Oct reviews): halting, priority and curiosity are
                                                          # not build targets until their oracle tests pass. cur_share 0.01 is about the
)                                                         # 1 : 100 intrinsic : extrinsic weight of Simulus (arXiv 2502.11537,
                                                          # Table 4; reported by a subagent, not checked here)

# --- Module registry: the one map from each module to its flags, spec, planted-data tests, logs and measured status.
# tests/test_lineB_v7.py fails if a config field is in no module and not in GENERAL, or if a named test does not exist.
# Update `status` here when a result lands, with the STAGE_REPORT section that holds it.
MODULES = dict(
    backbone=dict(flags=("size", "final_ln", "pool", "flat_skip", "t_freeze", "grad_split"), spec="BUILD_v6.md §3",
                  tests=("test_backbone_options_shapes_and_gradient_paths", "test_bare_skips_world_model_and_trains"),
                  log=("g_trunk", "approx_kl"),
                  status="admitted: all 4.013 vs bare 3.323, n 20 (STAGE_REPORT, Stage 1 confirmation)"),
    world_model=dict(flags=("c_WM", "wm_sep", "n_wm_heads", "code_head", "c_code", "wm_epochs", "wm_to_policy", "wm_tok_ln",
                            "clip_wm_pass", "tau_c", "n_batch_neg"), spec="SPEC_v5.md §9.3",
                     tests=("test_wm_sep_blocks_world_model_gradient_to_trunk", "test_world_model_pass_moves_only_world_model",
                            "test_world_model_token_reaches_policy_without_gradient_back", "test_wm_token_layernorm_removes_scale",
                            "test_lr_schedule_counts_world_model_passes", "test_clip_tree_bounds_the_norm"),
                     log=("nce", "acc1", "code_acc", "wm_latent", "changed_code_acc", "death_false_negative_n", "g_wm"),
                     status="isolated world model: no cost, no gain (Line B, n 5); accuracy below its own 0.8 gate"),
    priority=dict(flags=("use_priority", "c_a", "pri_value", "att_mode", "flat_gain"), spec="SPEC_v5.md §7.2",
                  tests=("test_attention_gain_removed_by_layernorm_but_bias_is_not", "test_value_relevance_reaches_the_priority_target"),
                  log=("att_ent", "g_priority"), status="not admitted: add-one +0.148 (p 0.36, n 5); attention near uniform in Stage 2"),
    memory=dict(flags=("use_memory", "write_select", "c_write", "c_slot", "alpha_m", "beta_m"), spec="SPEC_v5.md §8.3-8.7",
                tests=("test_write_read_and_price_gate", "test_nearest_not_average_and_creatures", "test_eviction_lowest_priority",
                       "test_salient_selection_skips_empty_cells", "test_v7_memory_requires_path_integration"),
                log=("writes", "allocs", "slots"),
                status="not admitted: add-one +0.054 (p 0.73, n 5) ran with use_pi false, so keys were view coordinates; writes near arbitrary; no erase of stale cells"),
    path_integration=dict(flags=("use_pi", "c_lc"), spec="SPEC_v5.md §8.1-8.2",
                          tests=("test_path_integration_error_rate", "test_path_integration_with_blocked_moves"),
                          log=("pi_err", "lc"), status="works: exact on random walks; score-neutral (Line A+)"),
    emotion=dict(flags=("use_emotion", "arousal_weights", "b_w", "b_l", "b_a", "u_off"), spec="SPEC_v5.md §5",
                 tests=("test_arousal_weights_off_gives_unit_weights",), log=("u",),
                 status="not admitted: add-one -0.050 (p 0.76, n 5); arousal reweights the loss with no measured target"),
    halting=dict(flags=("use_halting", "halt_mode", "c_ponder", "c_eta", "c_loop"), spec="SPEC_v5.md §9.4; v7 mixture over depths",
                 tests=("test_halting_mixture_is_a_distribution_with_the_right_limits",
                        "test_halting_gradient_needs_loops_that_disagree", "test_joint_depth_likelihood_retains_delayed_credit"),
                 log=("L",), status="v5 form failed; sampled-depth training now uses joint depth/action likelihood; learning benefit untested"),
    curiosity=dict(flags=("use_curiosity", "curiosity", "kappa0", "cur_share"), spec="BUILD_v6.md fix 1",
                   tests=("test_disagreement_is_zero_for_identical_heads",), log=("I", "I_var", "cur_frac", "kappa"),
                   status="not admitted: historical mean I 0.999 does not establish constancy; dispersion and noise controls required"),
    price=dict(flags=("price_in", "eps_V", "T_zeta", "price_gate", "snr_thr", "price_bound", "n_vheads", "temp_mode",
                      "tau_fixed", "tau0", "lam_ref"), spec="SPEC_v5.md §4.2",
               tests=("test_price_planted_value_function", "test_input_price_follows_the_body"),
               log=("lam", "zeta", "snr_ema", "tau"),
               status="prior is deterministic in body; learned sensitivity is not a calibrated body intervention; no demonstrated gain"),
    planning=dict(flags=("use_planning", "plan_decode", "plan_gate", "a_floor", "a_min", "T_pl", "c_think", "c_pl", "s_thr",
                         "eps_L", "plan_units", "distill_mean", "planning_validation", "planning_test_fixture", "force_plan_depth"), spec="SPEC_v5.md §10",
                  tests=("test_all_fixes_train_and_log", "test_distillation_weight_matches_ppo_per_sample"),
                  log=("planned", "L_pl"), status="historical F2 failed; repaired mode rejects uncertified learned planning; simulator_chain is privileged diagnosis only"),
)
GENERAL = ("legacy_mode", "total_steps", "n_envs", "n_steps", "epochs", "n_minibatches", "lr", "anneal_lr", "gamma_loc", "gamma_ext",
           "gae_lambda", "clip", "ent_coef", "max_grad_norm", "c_V", "m_need", "m_pred", "use_dmg", "use_dc", "omega0",
           "eval_conds", "n_evals", "eval_envs", "eval_cap")


def make_train(cfg: AgentConfig):
    planning_record = None
    if cfg.use_planning and not cfg.legacy_mode:
        if not cfg.planning_test_fixture and not cfg.planning_validation:
            raise ValueError("Learned planning is uncertified: supply a held-out planning_validation artifact; planted fixtures are tests only")
        if cfg.use_memory or cfg.use_halting or cfg.use_priority or cfg.use_emotion or cfg.wm_to_policy:
            raise ValueError("Repaired planning currently validates only the module-free fixed-depth policy")
        if cfg.temp_mode != "fixed" or cfg.eps_V > 0 or cfg.n_vheads != 1:
            raise ValueError("Repaired planning requires fixed temperature and disabled learned body sensitivity")
        if parse_conds(cfg.eval_conds) != [(cfg.m_need, cfg.m_pred)]:
            raise ValueError("Repaired planning needs one evaluation condition matching its validated environment")
        if cfg.force_plan_depth and not cfg.planning_test_fixture:
            raise ValueError("force_plan_depth requires a planted planning_test_fixture")
        if not cfg.planning_test_fixture:
            planning_record = validate_planning_artifact(cfg.planning_validation, cfg)
    has_code_head = cfg.code_head or not cfg.legacy_mode
    sz = SIZES[cfg.size]
    K, d, M, k_w = sz["K"], sz["d"], sz["M"], sz["k_w"]
    if planning_record is not None:
        candidates = np.asarray(planning_record.get("candidate_actions"))
        if candidates.ndim != 2 or candidates.shape[1] != sz["L_max"] or not 1 <= candidates.shape[0] <= 17:
            raise ValueError("planning artifact candidate horizon must match this configured planner")
        if not np.isin(candidates, np.arange(17)).all() or not 1 <= planning_record.get("model_samples", 0) <= 16:
            raise ValueError("planning artifact candidate actions or Monte Carlo budget are invalid")
    base = V5Config(m_need=cfg.m_need, m_pred=cfg.m_pred, use_dmg=cfg.use_dmg, use_dc=cfg.use_dc, gamma_loc=cfg.gamma_loc)
    env = OrganismEnvV5(base)
    eval_envs = [OrganismEnvV5(replace(base, m_need=mn, m_pred=mp)) for mn, mp in parse_conds(cfg.eval_conds)]
    net = OrgNet(d=d, heads=sz["heads"], K=K, d_h=sz["d_h"], wm_sep=cfg.wm_sep, final_ln=cfg.final_ln, pool=cfg.pool,
                 flat_skip=cfg.flat_skip, n_wm_heads=cfg.n_wm_heads, code_head=has_code_head, n_vheads=cfg.n_vheads,
                 wm_to_policy=cfg.wm_to_policy, wm_tok_ln=cfg.wm_tok_ln, transition_heads=not cfg.legacy_mode)
    per_update = cfg.n_envs * cfg.n_steps
    requested_updates = cfg.total_steps // per_update
    n_updates = (requested_updates // cfg.n_evals) * cfg.n_evals
    if n_updates == 0:
        raise ValueError("total_steps must provide at least one complete update per evaluation")
    seg = n_updates // cfg.n_evals
    mbe = cfg.n_envs // cfg.n_minibatches
    cu = jnp.array([2.0, 1.0, 1.0, 2.0, 1.5])

    ap = lambda p, *a, m, **kw: net.apply(p, *a, method=m, **kw)
    # The world model runs only when something consumes it: its own loss, surprise (emotion, memory gate, planning),
    # curiosity, or the priority target. Otherwise its passes and the 17 other-action environment steps are skipped.
    wm_active = bool(cfg.c_WM > 0 or cfg.use_curiosity or cfg.use_emotion or cfg.use_memory or cfg.use_planning
                     or (cfg.use_priority and cfg.c_a > 0) or cfg.code_head or cfg.wm_epochs > 0)
    oracle_active = wm_active and cfg.legacy_mode
    assert cfg.curiosity in ("lp", "error", "disagree", "ens") and cfg.plan_gate in ("acc", "adv")
    assert cfg.att_mode in ("input", "bias") and cfg.price_in in ("prior", "actual", "blend")
    assert cfg.halt_mode in ("eta", "mix") and cfg.write_select in ("att", "salient") and cfg.plan_units in ("raw", "norm")
    # v7: without path integration the position is 0, so memory keys are view coordinates, not world cells. The Line B
    # add-one memory arm (--use_pi false) measured exactly that; v7 memory refuses it. The old setting still runs with "att".
    assert not (cfg.use_memory and cfg.write_select == "salient") or cfg.use_pi, "v7 memory needs use_pi (world-cell keys)"
    assert cfg.price_gate in ("loss", "snr") and cfg.temp_mode in ("price", "fixed")
    assert cfg.curiosity not in ("disagree", "ens") or cfg.n_wm_heads >= 2, "disagreement curiosity needs n_wm_heads >= 2"
    assert cfg.price_gate != "snr" or cfg.n_vheads >= 2, "the disagreement price gate needs n_vheads >= 2"
    assert not cfg.plan_decode or cfg.code_head, "plan_decode needs code_head"
    assert not cfg.wm_to_policy or cfg.wm_sep, "wm_to_policy needs wm_sep (the policy reads the world model, not the reverse)"
    rho_on = bool(cfg.use_priority and cfg.pri_value > 0)
    mix_halt = bool(cfg.use_halting and cfg.halt_mode == "mix")
    a_gate = cfg.a_min if cfg.plan_gate == "acc" else cfg.a_floor   # fix 3: with "adv" the depth bandit (realized advantage) decides
    GROUPS = dict(perception=("c1", "c2", "c3", "off"),
                  trunk=("block", "W_q", "W_b", "W_th", "emb_a", "W_h", "W_m", "emb_q", "flat1", "flat2", "ln_out", "W_wm", "ln_wm"),
                  heads=("pi", "vl1", "vl2", "vg1", "vg2", "eta"), pfc=("gru", "gate"),
                  wm=("W_E", "W_db", "W_ach", "W_death", "W_context", "W_inventory", "block_wm"), priority=("pri_ctx", "pri1", "pri2"), pos=("W_pos",))

    PREFIX = dict(wm=("W_Ex", "W_code"), heads=("vle",))

    def is_wm(k):
        return k in GROUPS["wm"] or any(k.startswith(x) for x in PREFIX["wm"])

    def keep_wm(new, old):
        """World-model entries from new, every other entry from old (a params-shaped tree)."""
        out = dict(new)
        out["params"] = {k: (new["params"][k] if is_wm(k) else old["params"][k]) for k in new["params"]}
        return type(new)(out)

    def only_wm_moves(ts_new, ts_old):
        """Train state after a world-model-only step: non-world-model parameters and Adam moments stay as before."""
        fix = lambda a_, b_: (a_._replace(mu=keep_wm(a_.mu, b_.mu), nu=keep_wm(a_.nu, b_.nu))
                              if isinstance(a_, optax.ScaleByAdamState) else a_)
        return ts_new.replace(params=keep_wm(ts_new.params, ts_old.params),
                              opt_state=jax.tree.map(fix, ts_new.opt_state, ts_old.opt_state,
                                                     is_leaf=lambda z: isinstance(z, optax.ScaleByAdamState)))

    def group_norms(g):
        """Gradient norm per module group, then the total (logged per update)."""
        gp = g["params"]
        member = lambda grp, k: k in GROUPS[grp] or any(k.startswith(x) for x in PREFIX.get(grp, ()))
        sq = lambda grp: sum((optax.global_norm(gp[k]) ** 2 for k in gp if member(grp, k)), jnp.float32(0.0))
        return jnp.sqrt(jnp.stack([sq(k) for k in GROUPS] + [optax.global_norm(g) ** 2]))

    def nce_cells(E_hat, E_true, E_alt, alt_codes, true_codes, extra=None, extra_mask=None):
        """Per-cell InfoNCE: positive = true next token; negatives = other-action tokens whose content differs
        (deduplicated), plus optional in-batch negatives. E_hat, E_true (…, 63, d); E_alt (…, 17, 63, d)."""
        nrm = lambda x: x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
        q = nrm(E_hat)
        pos = (q * nrm(E_true)).sum(-1) / cfg.tau_c                                  # (…, 63)
        neg = (q[..., None, :, :] * nrm(E_alt)).sum(-1) / cfg.tau_c                  # (…, 17, 63)
        differs = alt_codes != true_codes[..., None, :]
        earlier_same = jnp.tril(jnp.ones((17, 17), bool), -1)                        # a' < a
        dup = ((alt_codes[..., :, None, :] == alt_codes[..., None, :, :]) & earlier_same[..., None]).any(-2)
        mask = differs & ~dup
        logits = jnp.concatenate([pos[..., None, :], jnp.where(mask, neg, -1e9)], -2)
        if extra is not None:
            logits = jnp.concatenate([logits, jnp.where(extra_mask, (q[..., None, :, :] * nrm(extra)).sum(-1) / cfg.tau_c, -1e9)], -2)
        l = jax.nn.logsumexp(logits, -2) - pos
        informative = mask.any(-2)
        hit = pos >= jnp.max(jnp.where(mask, neg, -1e9), -2)
        return l, informative, hit

    def learned_price(p, s, body, v_scale):
        """Direct-input value sensitivity with the encoded summary fixed; not a causal body intervention."""
        down = body >= UNIT - 1e-6
        E5 = jnp.eye(5) * jnp.where(down, -UNIT, UNIT)[..., None, :]
        v0, _ = ap(p, s, body, m=OrgNet.values)
        v1, _ = ap(p, jnp.broadcast_to(s[..., None, :], (*s.shape[:-1], 5, s.shape[-1])), body[..., None, :] + E5, m=OrgNet.values)
        return jnp.maximum(jnp.where(down, v0[..., None] - v1, v1 - v0[..., None]), 0.0) * v_scale

    def learned_price_ens(p, s, body, v_scale):
        """Per-head direct-input sensitivities; head agreement does not certify intervention calibration."""
        down = body >= UNIT - 1e-6
        E5 = jnp.eye(5) * jnp.where(down, -UNIT, UNIT)[..., None, :]
        v0 = ap(p, s, body, m=OrgNet.vloc_ens)                                                    # (H, n)
        v1 = ap(p, jnp.broadcast_to(s[..., None, :], (*s.shape[:-1], 5, s.shape[-1])), body[..., None, :] + E5,
                m=OrgNet.vloc_ens)                                                                 # (H, n, 5)
        dv = jnp.where(down, v0[..., None] - v1, v1 - v0[..., None])                               # (H, n, 5)
        mean, sd = dv.mean(0), dv.std(0, ddof=1)
        snr = (jnp.abs(mean) / (sd + 1e-6)).mean(-1)
        return jnp.maximum(mean, 0.0) * v_scale, snr

    def init_agent(obs):
        n = obs["body"].shape[0]
        mp = obs["view"][:, :MAP_END].reshape(n, 7, 9, 21)
        return dict(h=jnp.zeros((n, sz["d_h"])), mem=jax.vmap(lambda _: sm.init(M))(jnp.arange(n)), prev_map=mp,
                    prev_vl=jnp.zeros(n), E_pred=jnp.zeros((n, 63, d)), alt_codes=jnp.zeros((n, 17, 63), jnp.int16),
                    valid=jnp.zeros(n, bool), nce_bar=jnp.ones(n), nce_fast=jnp.ones(n), nce_slow=jnp.ones(n), spk=jnp.zeros(n),
                    dis_bar=jnp.ones(n), Lam_prev=jnp.zeros((n, 5)), lrn_prev=jnp.zeros((n, 5)), wm_tok=jnp.zeros((n, d)),
                    plan=jnp.zeros((n, sz["L_max"]), jnp.int32), plan_len=jnp.zeros(n, jnp.int32))

    def legacy_plan_chains(p, x_L, logits_L, h, body, pos, mem, counts, t_life, tail, dc, threat3, tau, key, scales, acc1):
        """SPEC_v5 10.2-10.3 for one environment: N_c sampled chains of L_max imagined steps (one loop per pass).
        Returns chain values for every prefix length (L_max, N_c) and the chain actions (L_max, N_c)."""
        N_c, L_max = sz["N_c"], sz["L_max"]
        pay = achievement_pay(counts, 1.0, 0.2, 0.7)
        keys = jax.random.split(key, L_max)
        a0 = jax.random.categorical(keys[0], logits_L / tau, shape=(N_c,))
        def step(c, k):
            x, hh, bb, pp, a, kk = c
            E_hat, db, ach = ap(p, x, a, 1, m=OrgNet.predict)
            b2 = jnp.clip(bb + db[0], 0.0, 1.0)
            if cfg.plan_decode:                      # fix 3: stay on the encoder's input distribution
                mp_im = map_from_codes(jnp.argmax(ap(p, E_hat[0], m=OrgNet.decode), -1))
                E_in = ap(p, mp_im, m=OrgNet.perceive)
            else:
                mp_im, E_in = None, E_hat[0]
            p2 = pp + INTENDED[a]
            mf = jax.vmap(sm.features, (None, 0, None))(mem, p2, t_life + k + 1) if cfg.use_memory else jnp.zeros((N_c, 5, 5))
            body_in = jnp.concatenate([b2, prior_price(b2, cfg.gamma_loc) / cfg.lam_ref, jnp.zeros((N_c, 1)), jnp.zeros((N_c, 11)),
                                       jnp.broadcast_to(dc, (N_c, dc.shape[-1])), jnp.broadcast_to(tail, (N_c, tail.shape[-1]))], -1)
            xs = ap(p, E_in, place_code(p2), body_in, jnp.broadcast_to(threat3, (N_c, 3)), a, hh, mf, 1, m=OrgNet.encode,
                    flat=flat_input(mp_im, body_in) if (cfg.flat_skip and mp_im is not None) else None)
            lg, vl, vg, _, s_ = ap(p, xs, b2, m=OrgNet.loop_heads)
            h2 = ap(p, hh, s_[0], m=OrgNet.pfc)
            r_loc_im, r_ach_im = -jax.vmap(drive5)(b2), cfg.omega0 * (jax.nn.sigmoid(ach[0]) * pay).sum(-1)
            if cfg.plan_units == "norm":             # v7: normalized-return units, the units of the bandit score U
                r, v_end = r_loc_im / scales[0] + r_ach_im / scales[1], vl[0] + vg[0]
            else:
                r, v_end = r_loc_im + r_ach_im, vl[0] * scales[0] + vg[0] * scales[1]
            a2 = jax.random.categorical(keys[k], lg[0] / tau, axis=-1)
            return (xs[0], h2, b2, p2, a2, kk), (r, v_end, a)
        x0 = jnp.broadcast_to(x_L, (N_c, *x_L.shape))
        init = (x0, jnp.broadcast_to(h, (N_c, h.shape[-1])), jnp.broadcast_to(body, (N_c, 5)), jnp.broadcast_to(pos, (N_c, 2)), a0, 0)
        _, (r, v_end, acts) = jax.lax.scan(step, init, jnp.arange(L_max))       # (L_max, N_c)
        g = cfg.gamma_loc ** jnp.arange(1, L_max + 1) * acc1 ** jnp.arange(1, L_max + 1)
        cum = jnp.cumsum(g[:, None] * r, 0)
        Q = cum + g[:, None] * v_end
        return Q, acts

    def repaired_plan_chains(p, x_L, logits_L, h, obs, counts, t_life, tau, key, scales,
                             fixed_actions=None, bootstrap=True):
        """Stochastic logged-model rollouts. Fixed actions enable matched simulator validation without policy search."""
        horizon, candidates = (sz["L_max"], sz["N_c"]) if fixed_actions is None else fixed_actions.shape
        if horizon < 1 or horizon > 32 or candidates < 1 or candidates > 17:
            raise ValueError("model rollout is bounded to 32 steps and 17 candidates")
        expand = lambda x: jnp.broadcast_to(x, (candidates, *x.shape))
        mp = obs["view"][:MAP_END].reshape(7, 9, 21)
        state = dict(codes=expand(codes_from_map(mp)), body=expand(obs["body"]), p=expand(obs["p"]),
                     tail=expand(obs["view"][MAP_END:]), theta=expand(obs["theta"]), dmg=expand(obs["dmg"]),
                     inv=expand(obs["inv"]), counts=expand(counts), r_prev=expand(obs["r_prev"]),
                     dc=expand(obs["dc"]), alive=jnp.ones(candidates, bool), dead=jnp.zeros(candidates, bool), t=jnp.full(candidates, t_life))
        _, _, _, _, summary = ap(p, x_L[None], obs["body"], m=OrgNet.loop_heads)
        initial_h = ap(p, h, summary[0], m=OrgNet.pfc)
        init = (expand(x_L), expand(initial_h), state, expand(logits_L), jnp.zeros(candidates), jnp.zeros(candidates))
        keys = jax.random.split(key, horizon)
        def step(carry, inp):
            x, hh, current, logits, sum_l, sum_g = carry
            time, k = inp
            ka, kt = jax.random.split(k)
            action = jax.random.categorical(ka, logits / tau) if fixed_actions is None else fixed_actions[time]
            pred = ap(p, x, action, m=OrgNet.predict, ret_x=True, inventory=current["inv"])
            cell, db, event, wm_summary = pred
            context = ap(p, wm_summary, m=OrgNet.transition_context)
            nxt, row = sample_model_transition(ap(p, cell[-1], m=OrgNet.decode), db[-1], event[-1],
                                                ap(p, wm_summary, m=OrgNet.death_logits), context, current, kt, cfg.gamma_loc)
            nxt["alive"] = nxt["alive"] & (nxt["t"] < base.max_timesteps)
            next_mp = map_from_codes(nxt["codes"])
            E = ap(p, next_mp, m=OrgNet.perceive)
            prior = prior_price(nxt["body"], cfg.gamma_loc)
            body_in = jnp.concatenate([nxt["body"], prior / cfg.lam_ref, nxt["r_prev"], nxt["dmg"], nxt["dc"], nxt["tail"]], -1)
            theta = nxt["theta"]
            th3 = jnp.stack([theta.max(-1), theta.mean(-1), theta[..., 31]], -1)
            place = place_code(nxt["p"] if cfg.use_pi else jnp.zeros_like(nxt["p"]))
            xs = ap(p, E, place, body_in, th3, action, hh, jnp.zeros((candidates, 5, 5)), m=OrgNet.encode,
                    flat=flat_input(next_mp, body_in) if cfg.flat_skip else None)
            lg, vl, vg, _, s = ap(p, xs, nxt["body"], m=OrgNet.loop_heads)
            h2 = ap(p, hh, s[-1], m=OrgNet.pfc)
            sum_l = sum_l + cfg.gamma_loc ** time * row["r_loc"] / scales[0]
            sum_g = sum_g + cfg.gamma_ext ** time * cfg.omega0 * row["r_ach"] / scales[1]
            end_l = cfg.gamma_loc ** (time + 1) * vl[-1] * nxt["alive"] if bootstrap else jnp.zeros(candidates)
            end_g = cfg.gamma_ext ** (time + 1) * vg[-1] * nxt["alive"] if bootstrap else jnp.zeros(candidates)
            evidence = dict(Q=sum_l + sum_g + end_l + end_g, action=action, local_return=sum_l,
                            achievement_return=sum_g, dead=nxt["dead"], codes=nxt["codes"], body=nxt["body"],
                            theta=nxt["theta"], tail=nxt["tail"], displacement=row["displacement"], counts=nxt["counts"])
            return (xs[-1], h2, nxt, lg[-1], sum_l, sum_g), evidence
        _, rows = jax.lax.scan(step, init, (jnp.arange(horizon), keys))
        return rows

    def encode_reset(p, obs, h=None, first=True):
        """The module-free real-observation encoder, shared with reset and declared-prefix validation."""
        mp = obs["view"][:MAP_END].reshape(7, 9, 21)
        prior = prior_price(obs["body"], cfg.gamma_loc)
        body_in = jnp.concatenate([obs["body"], prior / cfg.lam_ref, obs["r_prev"], obs["dmg"], obs["dc"], obs["view"][MAP_END:]], -1)
        theta = obs["theta"]
        th3 = jnp.stack([theta.max(), theta.mean(), theta[31]])
        h = jnp.zeros(sz["d_h"]) if h is None else h
        xs = ap(p, ap(p, mp, m=OrgNet.perceive), place_code(obs["p"] if cfg.use_pi else jnp.zeros_like(obs["p"])),
                body_in, th3, jnp.int32(NO_ACTION) if first else obs["a_prev"], h, jnp.zeros((5, 5)), m=OrgNet.encode,
                flat=flat_input(mp, body_in) if cfg.flat_skip else None)
        logits = ap(p, xs, obs["body"], m=OrgNet.loop_heads)[0][-1]
        return xs[-1], logits, h

    def validate_model_planning(p, *, development_world_keys, confirmation_world_keys, candidate_actions, thresholds,
                                decisions_frozen_before_confirmation=False, model_samples=4, simulator_samples=4,
                                return_scales=(1.0, 1.0), prefix_actions=(), training_world_keys=(),
                                training_checkpoint="", training_seed_index=0):
        """Held-out fixed-action validation from reset states. No confirmation outcome selects a threshold or candidate.

        Peak retained evidence: worlds * simulator_samples * candidates * four float64 scalars, plus one
        model graph bounded to 32 steps * 17 candidates. Candidate/state cases do not replicate training runs.
        """
        dev, confirm = list(development_world_keys), list(confirmation_world_keys)
        if not decisions_frozen_before_confirmation or not dev or not confirm or set(dev) & set(confirm):
            raise ValueError("freeze decisions and provide disjoint nonempty development/confirmation world keys")
        if {world_key_id(k) for k in training_world_keys} & {world_key_id(k) for k in dev + confirm} or len(set(confirm)) != len(confirm):
            raise ValueError("recorded training, development and confirmation world keys must be disjoint and confirmation keys unique")
        exposure_record = None
        if training_checkpoint:
            visited, exposure_record = checkpoint_training_exposure(training_checkpoint, training_seed_index, p, cfg)
            if visited & {world_key_id(k) for k in dev + confirm}:
                raise ValueError("development/confirmation worlds overlap logged training exposure")
        prefix = list(prefix_actions)
        if len(prefix) > 256 or not np.isin(prefix, np.arange(17)).all():
            raise ValueError("declared prefix must contain at most 256 valid fixed actions")
        if len(confirm) > 128 or not 1 <= model_samples <= 16 or not 1 <= simulator_samples <= 16:
            raise ValueError("validation cap: 128 worlds and 16 samples per model/simulator")
        if cfg.legacy_mode or cfg.use_memory or cfg.use_halting or cfg.use_priority or cfg.use_emotion or cfg.wm_to_policy:
            raise ValueError("validator requires the repaired module-free policy")
        actions = jnp.asarray(candidate_actions, jnp.int32)
        if actions.ndim != 2 or not 1 <= actions.shape[0] <= 17 or not 1 <= actions.shape[1] <= 32:
            raise ValueError("candidate_actions must contain 1..17 sequences of length 1..32")
        if not np.isin(np.asarray(actions), np.arange(17)).all():
            raise ValueError("candidate actions must lie in 0..16")
        scales = np.asarray(return_scales, float)
        if scales.shape != (2,) or not np.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("return scales must be two finite positive numbers")
        # Validate threshold syntax before any confirmation trajectory is read.
        decision_gate({}, **thresholds)
        predicted, actual, death_pred, death_true, source_rows, prefix_failures = [], [], [], [], [], []
        start_sha = code_sha()
        for world in confirm:
            obs, state = env.reset(jax.random.PRNGKey(int(world)))
            batch = lambda tree: jax.tree.map(lambda value: jnp.asarray(value)[None], tree)
            ag = init_agent(batch(obs))
            prefix_failed = False
            for step_index, action in enumerate(prefix):
                prefix_key = jax.random.fold_in(jax.random.PRNGKey(int(world)), 300_000 + step_index)
                ka, ks = jax.random.split(prefix_key)
                _, _, ag2, _, _ = act(p, ag, batch(obs), batch(state), ka, 0.0, scales[0], True, 0.0,
                                      forced_action=jnp.array([action], jnp.int32))
                obs2, state2, info = env.step(ks, state, jnp.int32(action))
                if bool(jax.device_get(info["done"])):
                    prefix_failures.append(dict(world_key=int(world), prefix_step=step_index + 1,
                                                died=bool(jax.device_get(info["died"])), cause=int(jax.device_get(info["cause"]))))
                    prefix_failed = True
                    break
                ag = after_step(ag2, batch(obs2), batch(info), jnp.zeros((1, 17, 63), jnp.int16))
                obs, state = obs2, state2
            if prefix_failed:
                continue  # preserved failure invalidates admission; this is not an outcome-selected successful subset
            x, logits, h = encode_reset(p, obs, ag["h"][0], first=not prefix)
            model_rows = []
            for sample in range(model_samples):
                model_key = jax.random.fold_in(jax.random.PRNGKey(int(world)), 100_000 + sample)
                rows = repaired_plan_chains(p, x, logits, h, obs, state.counts, state.env.timestep,
                                            cfg.tau_fixed, model_key, jnp.asarray(scales), actions.T, bootstrap=False)
                model_rows.append(jax.device_get((rows["Q"][-1], rows["dead"][-1])))
            mean_return = np.mean([r[0] for r in model_rows], axis=0)
            probability = np.mean([r[1] for r in model_rows], axis=0)
            for sample in range(simulator_samples):
                sim_key = jax.random.fold_in(jax.random.PRNGKey(int(world)), 200_000 + sample)
                truth = simulator_rank_chains(env, state, actions, sim_key, cfg.gamma_ext, extra_cost=0.0)
                traces = truth["traces"]
                actual_return = np.asarray(jax.device_get(traces["local_return"] / scales[0] + cfg.omega0 * traces["achievement_return"] / scales[1]))
                dead = np.asarray(jax.device_get(truth["traces"]["rows"]["died"])).any(-1)
                predicted.append(mean_return); actual.append(actual_return); death_pred.append(probability); death_true.append(dead)
                source_rows.append(dict(world_key=int(world), simulator_sample=sample))
        if predicted:
            world_pred = np.asarray(predicted).reshape(-1, simulator_samples, actions.shape[0])[:, 0]
            return_draws = np.asarray(actual).reshape(-1, simulator_samples, actions.shape[0])
            world_probability = np.asarray(death_pred).reshape(-1, simulator_samples, actions.shape[0])[:, 0]
            death_draws = np.asarray(death_true).reshape(-1, simulator_samples, actions.shape[0])
            metrics = expected_decision_metrics(world_pred, return_draws, world_probability, death_draws)
        else:
            world_pred = world_probability = np.empty((0, actions.shape[0]))
            return_draws = death_draws = np.empty((0, simulator_samples, actions.shape[0]))
            metrics = {}
        ending_sha = code_sha()
        gate = decision_gate(metrics, **thresholds)
        if prefix_failures:
            gate = dict(passes=False, checks=dict(gate["checks"], all_declared_prefixes_survived=False))
        if exposure_record is None:
            gate = dict(passes=False, checks=dict(gate["checks"], training_exposure_known=False))
        return dict(schema=PLANNING_SCHEMA, code_sha=start_sha, ending_code_sha=ending_sha,
                    source_changed_during_run=start_sha != ending_sha, model_sha=parameter_sha(p), model_config=planning_config_identity(cfg),
                    development_world_keys=dev, confirmation_world_keys=confirm, decisions_frozen_before_confirmation=True,
                    training_world_keys=list(training_world_keys), training_world_exposure="verified_checkpoint_log" if exposure_record else "not_recorded",
                    training_exposure=exposure_record, diagnostic_only=exposure_record is None,
                    prefix_actions=prefix, prefix_failures=prefix_failures, declared_worlds=len(confirm), completed_worlds=len(confirm) - len(prefix_failures),
                    candidate_actions=np.asarray(actions).tolist(), model_samples=model_samples, simulator_samples=simulator_samples,
                    return_scales=scales.tolist(), bootstrap=False, thresholds=thresholds, metrics=metrics,
                    gate=gate, source_rows=source_rows,
                    predicted_returns=world_pred.tolist(), actual_return_draws=return_draws.tolist(), actual_returns=return_draws.mean(1).tolist(),
                    predicted_death=world_probability.tolist(), actual_death_draws=death_draws.astype(int).tolist(),
                    privileged_simulator_queries=(len(confirm) - len(prefix_failures)) * simulator_samples * actions.size,
                    prefix_simulator_queries=(len(confirm) - len(prefix_failures)) * len(prefix) + sum(row["prefix_step"] for row in prefix_failures),
                    computational_energy_charge=0.0, sampling_rule="candidate means across simulator draws; common simulator keys; independent model Monte Carlo; fixed candidates",
                    inference_scope="fixed reset worlds/candidates; cases do not establish training-run stability")

    def gate_inputs(E, mp, att, body_in):
        """How attention enters the encode pass: (cell tokens, attention-logit bias, flat-view input)."""
        g = 63.0 * att                                                              # mean 1 over the 63 cells
        if cfg.att_mode == "bias":
            E_in, bias = E, jnp.log(g + 1e-8)
        else:
            E_in, bias = E * (0.5 + 31.5 * att[..., None]), None
        flat = None
        if cfg.flat_skip:
            flat = flat_input(mp * g.reshape(*g.shape[:-1], 7, 9, 1) if cfg.flat_gain else mp, body_in)
        return E_in, bias, flat

    def act(p, ag, obs, st, key, zeta, v_scale, frozen, charge, plan_ctx=None, forced_action=None):
        """One step for a batch of environments. Returns action, record, agent state (pre-reset), extra cost, alternatives."""
        n = obs["body"].shape[0]
        mp = obs["view"][:, :MAP_END].reshape(n, 7, 9, 21)
        tail = obs["view"][:, MAP_END:]
        body = obs["body"]
        pos = obs["p"] if cfg.use_pi else jnp.zeros_like(obs["p"])
        E = ap(p, mp, m=OrgNet.perceive)
        E = jnp.where(frozen, jax.lax.stop_gradient(E), E)
        codes = codes_from_map(mp)
        if oracle_active:
            E_alt = ap(p, map_from_codes(ag["alt_codes"]), m=OrgNet.perceive)
            l_cell, informative, hit = nce_cells(ag["E_pred"], E, E_alt, ag["alt_codes"], codes)
            l = jnp.where(ag["valid"], l_cell.mean(-1), ag["nce_bar"])
            acc1 = (hit & informative).sum(-1) / jnp.maximum(informative.sum(-1), 1)
        elif wm_active:
            l_cell = optax.softmax_cross_entropy_with_integer_labels(ap(p, ag["E_pred"], m=OrgNet.decode), codes.astype(jnp.int32))
            l = jnp.where(ag["valid"], l_cell.mean(-1), ag["nce_bar"])
            acc1 = (jnp.argmax(ap(p, ag["E_pred"], m=OrgNet.decode), -1) == codes).mean(-1)
        else:
            l, acc1 = ag["nce_bar"], jnp.zeros(n)
        S = l / (ag["nce_bar"] + 1e-6)
        upd = lambda x, r: jnp.where(ag["valid"], x + r * (l - x), x)
        nce_bar, nce_fast, nce_slow = upd(ag["nce_bar"], 0.01), upd(ag["nce_fast"], 1 / 250), upd(ag["nce_slow"], 1 / 1000)
        if not cfg.use_curiosity:
            I = jnp.zeros(n)
        elif cfg.curiosity == "lp":
            I = jnp.maximum(nce_slow - nce_fast, 0.0)
        elif cfg.curiosity == "error":                 # fix 1: this step's prediction error above its running level
            I = jnp.where(ag["valid"], jnp.maximum(S - 1.0, 0.0), 0.0)
        else:
            I = jnp.zeros(n)                           # "disagree": set after the prediction pass below
        prior = prior_price(body, cfg.gamma_loc)
        # the learned price reaches the inputs one step late (it needs the encode pass)
        price0 = input_price(prior, ag["Lam_prev"], ag["lrn_prev"], zeta, ag["valid"], cfg.price_in)
        lam0 = price0.sum(-1)
        if cfg.use_emotion:
            u = jax.nn.sigmoid(cu[1] * lam0 / cfg.lam_ref + cu[2] * S + cu[3] * ag["spk"] + cu[4] * (1 - body[:, 4]) - cu[0])
        else:
            u = jnp.full(n, cfg.u_off)
        sharp, g_w = 1 + cfg.b_a * u, 1 + cfg.b_w * u
        mu = 1 + cfg.b_l * u if cfg.arousal_weights else jnp.ones(n)
        d_obs = jnp.abs(mp - ag["prev_map"]).sum(-1).reshape(n, 63)
        if cfg.use_priority:
            att = ap(p, E, ag["h"], body, price0 / cfg.lam_ref, obs["theta"], d_obs, sharp, m=OrgNet.priority)
        else:
            att = jnp.full((n, 63), 1 / 63)
        t_life = st.env.timestep
        mf = jax.vmap(sm.features)(ag["mem"], pos, t_life) if cfg.use_memory else jnp.zeros((n, 5, 5))
        th = obs["theta"]
        threat3 = jnp.stack([th.max(-1), th.mean(-1), th[:, 31]], -1)
        body_in = jnp.concatenate([body, price0 / cfg.lam_ref, obs["r_prev"], obs["dmg"], obs["dc"], tail], -1)
        place = place_code(pos)
        a_prev = jnp.where(ag["valid"], obs["a_prev"], NO_ACTION)
        Eg, att_b, flat_in = gate_inputs(E, mp, att, body_in)
        wm_in = jnp.where(ag["valid"][:, None], ag["wm_tok"], 0.0) if cfg.wm_to_policy else None
        xs = ap(p, Eg, place, body_in, threat3, a_prev, ag["h"], mf, m=OrgNet.encode, flat=flat_in, att_bias=att_b, wm_tok=wm_in)
        logits, vl, vg, eta, s = ap(p, xs, body, m=OrgNet.loop_heads)           # (K, n, ...)
        if rho_on:                                     # fix 2: how much the value depends on each cell's content
            def vtot(e):
                xs_ = ap(p, e, place, body_in, threat3, a_prev, ag["h"], mf, m=OrgNet.encode, flat=flat_in, wm_tok=wm_in)
                _, vl_, vg_, _, _ = ap(p, xs_, body, m=OrgNet.loop_heads)
                return (vl_[-1] + vg_[-1]).sum()
            if cfg.att_mode == "bias":                 # value change per unit of log attention gain on each cell
                def vtot_b(b):
                    fl = flat_input(mp * jnp.exp(b).reshape(n, 7, 9, 1), body_in) if (cfg.flat_skip and cfg.flat_gain) else flat_in
                    xs_ = ap(p, E, place, body_in, threat3, a_prev, ag["h"], mf, m=OrgNet.encode, flat=fl, att_bias=b, wm_tok=wm_in)
                    _, vl_, vg_, _, _ = ap(p, xs_, body, m=OrgNet.loop_heads)
                    return (vl_[-1] + vg_[-1]).sum()
                rho = jnp.abs(jax.grad(vtot_b)(jax.lax.stop_gradient(att_b)))                       # (n, 63)
            else:
                rho = jnp.linalg.norm(jax.grad(vtot)(jax.lax.stop_gradient(Eg)), axis=-1)            # (n, 63)
        if cfg.price_gate == "snr":                    # fix 4
            lrn, snr = learned_price_ens(p, s[0], body, v_scale)
        else:
            lrn, snr = learned_price(p, s[0], body, v_scale), jnp.zeros(n)
        base = prior if cfg.price_in == "blend" else price0      # "blend": the blend always starts from the current body
        if cfg.price_bound:
            lrn = jnp.clip(lrn, 0.5 * base, 2.0 * base)
        Lam = (1 - zeta) * base + zeta * lrn
        lam = Lam.sum(-1)
        price_loop = (Lam * NU5).sum(-1) * cfg.c_loop
        mix = cfg.use_halting and cfg.halt_mode == "mix"
        if mix:                                        # v7: sample a depth from the learned halting distribution
            L = jax.random.categorical(jax.random.fold_in(key, 11), jnp.log(halt_probs(eta).T + 1e-12))
        elif cfg.use_halting:
            below = eta <= price_loop[None]
            L = jnp.where(below.any(0), jnp.argmax(below, 0), K - 1)
        else:
            L = jnp.full(n, K - 1)
        pick = lambda x: jnp.take_along_axis(x, L[(None, slice(None)) + (None,) * (x.ndim - 2)], 0)[0]
        tau = jnp.full(n, cfg.tau_fixed) if cfg.temp_mode == "fixed" else cfg.tau0 / (1 + lam / cfg.lam_ref)
        lp = jax.nn.log_softmax(pick(logits) / tau[:, None])
        k_a, k_p = jax.random.split(key)
        a = jax.random.categorical(k_a, lp)            # with "mix", depth then action: a draw from the mixture policy
        if forced_action is not None:
            a = forced_action
        s_L = pick(s)
        x_L = pick(xs)
        plan, plan_len = ag["plan"], ag["plan_len"]
        planned = jnp.zeros(n, bool)
        L_pl = jnp.zeros(n, jnp.int32)
        dbin = jnp.digitize(lam / cfg.lam_ref, LAM_BINS)
        think = jnp.zeros(n)
        if cfg.use_planning and plan_ctx is not None:
            follow = (plan_len > 0) & (S < cfg.s_thr) & (ag["spk"] == 0) & plan_ctx["on"]
            if not cfg.legacy_mode:
                follow = jnp.zeros_like(follow)  # receding horizon: replan from each real observation
            Lvals = jnp.arange(sz["L_max"] + 1)
            price_think = (Lam * NU5).sum(-1) * cfg.c_think
            if cfg.plan_units == "norm":               # v7: value units -> normalized-return units, like U
                price_think = price_think / plan_ctx["scales"][0]
            score = plan_ctx["U"][dbin] - Lvals[None] * sz["N_c"] * price_think[:, None]
            k_e, k_r, k_c = jax.random.split(k_p, 3)
            explore = jax.random.uniform(k_e, (n,)) < cfg.eps_L
            L_choice = jnp.where(explore, jax.random.randint(k_r, (n,), 0, sz["L_max"] + 1), jnp.argmax(score, -1))
            if not cfg.legacy_mode:
                depth = cfg.force_plan_depth if cfg.planning_test_fixture and cfg.force_plan_depth else sz["L_max"]
                L_choice = jnp.full(n, depth)
            L_pl = jnp.where(plan_ctx["on"] & ~follow, L_choice, 0)
            counts = st.counts
            if cfg.legacy_mode:
                Q, acts = jax.vmap(legacy_plan_chains, (None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None))(
                    p, x_L, pick(logits), ag["h"], body, pos, ag["mem"], counts, t_life, tail, obs["dc"], threat3, tau,
                    jax.random.split(k_c, n), plan_ctx["scales"], plan_ctx["acc1"])
            else:
                def finite_chains(*args):
                    if planning_record is None:
                        return repaired_plan_chains(*args, bootstrap=False)
                    fixed = jnp.asarray(planning_record["candidate_actions"], jnp.int32).T
                    samples = []
                    for sample in range(planning_record["model_samples"]):
                        call_args = list(args)
                        call_args[8] = jax.random.fold_in(args[8], sample)
                        samples.append(repaired_plan_chains(*call_args, fixed_actions=fixed, bootstrap=False))
                    result = dict(samples[0])
                    result["Q"] = jnp.stack([row["Q"] for row in samples]).mean(0)
                    return result
                imagined = jax.vmap(finite_chains, (None, 0, 0, 0, 0, 0, 0, 0, 0, None))(
                    p, x_L, pick(logits), ag["h"], obs, counts, t_life, tau, jax.random.split(k_c, n), plan_ctx["scales"])
                Q, acts = imagined["Q"], imagined["action"]
            Qsel = jnp.take_along_axis(Q, jnp.maximum(L_pl - 1, 0)[:, None, None], 1)[:, 0]     # (n, N_c)
            best = jnp.argmax(Qsel, -1)
            chain = jnp.take_along_axis(acts, best[:, None, None], 2)[..., 0]                     # (n, L_max)
            new_plan = jnp.concatenate([chain[:, 1:], jnp.zeros((n, 1), jnp.int32)], -1)
            shifted = jnp.concatenate([plan[:, 1:], jnp.zeros((n, 1), jnp.int32)], -1)
            a = jnp.where(follow, plan[:, 0], jnp.where(L_pl >= 1, chain[:, 0], a))
            plan = jnp.where(follow[:, None], shifted, jnp.where((L_pl >= 1)[:, None], new_plan, plan))
            plan_len = jnp.where(follow, plan_len - 1, jnp.where(L_pl >= 1, L_pl - 1, 0))
            planned = follow | (L_pl >= 1)
            planning_queries = sz["N_c"] if planning_record is None else len(planning_record["candidate_actions"]) * planning_record["model_samples"]
            think = ((planning_queries * L_pl).astype(jnp.float32) if cfg.legacy_mode
                     else jnp.full(n, planning_queries * sz["L_max"], jnp.float32))
        logp = joint_depth_logp(logits, eta, tau, L, a) if mix else lp[jnp.arange(n), a]
        h_new = ap(p, ag["h"], s_L, m=OrgNet.pfc)
        dis_bar = ag["dis_bar"]
        wm_tok = ag["wm_tok"]
        if wm_active and cfg.n_wm_heads > 1:
            pr = ap(p, x_L, a, m=OrgNet.predict, ens=True, ret_x=True, inventory=obs["inv"])
            E_ens, wm_tok = pr[3], pr[-1]                                                         # (H, n, 63, d)
            E_pred = E_ens[0]
            z = E_ens / (jnp.linalg.norm(E_ens, axis=-1, keepdims=True) + 1e-8)
            dis = ((z - z.mean(0)) ** 2).sum(-1).mean((0, -1))                                    # (n,)
            dis_bar = dis_bar + 0.01 * (dis - dis_bar)
            if cfg.use_curiosity and cfg.curiosity == "disagree":
                I = dis / (dis_bar + 1e-8)
            elif cfg.use_curiosity and cfg.curiosity == "ens":   # only disagreement above its running level pays
                I = jnp.where(ag["valid"], jnp.maximum(dis / (dis_bar + 1e-8) - 1.0, 0.0), 0.0)
        else:
            if wm_active:
                pr = ap(p, x_L, a, m=OrgNet.predict, ret_x=True, inventory=obs["inv"])
                E_pred, wm_tok = pr[0][-1], pr[-1]
            else:
                E_pred, wm_tok = ag["E_pred"], ag["wm_tok"]
        if mix:
            # The baseline precedes the sampled depth; a depth-conditioned baseline removes the gate's credit.
            depth_weights = halt_probs(eta)
            vl_L, vg_L = (depth_weights * vl).sum(0), (depth_weights * vg).sum(0)
        else:
            vl_L, vg_L = pick(vl), pick(vg)
        n_ow = n_al = jnp.zeros(n, jnp.int32)
        mem = ag["mem"]
        if cfg.use_memory:
            delta = obs["r_prev"][:, 0] / v_scale + cfg.gamma_loc * vl_L - ag["prev_vl"]
            gains = g_w[:, None] * att * S[:, None] * (cfg.alpha_m + cfg.beta_m * jnp.abs(delta))[:, None]
            blk, cr = jax.vmap(sm.cell_contents)(mp)
            top, ok = write_candidates(att, blk, cr, k_w, cfg.write_select)
            cells = jax.vmap(sm.world_cells)(pos)
            tk = lambda x: jnp.take_along_axis(x, top if x.ndim == 2 else top[..., None], 1)
            pw, ps = (Lam * NU5).sum(-1) * cfg.c_write, (Lam * NU5).sum(-1) * cfg.c_slot
            g_top = jnp.where(ok, tk(gains), -1.0)     # a candidate that may not be written fails both price tests
            mem, n_ow, n_al = jax.vmap(sm.write)(mem, tk(cells), tk(blk), tk(cr), g_top, t_life, pw, ps)
        thinking_energy = think * cfg.c_think if cfg.legacy_mode else jnp.zeros_like(think)
        extra = (L * cfg.c_loop + n_ow * cfg.c_write + n_al * cfg.c_slot + thinking_energy) * charge
        if not cfg.legacy_mode:
            extra = jnp.zeros_like(extra)  # repaired mode reports computational work; it does not invent a physical energy conversion
        rec = dict(codes=codes, tail=tail, body=body, inv=obs["inv"], price0=price0, r_prev=obs["r_prev"], dmg=obs["dmg"], dc=obs["dc"],
                   theta=obs["theta"], p=pos, mf=mf, a_prev=a_prev, first=~ag["valid"], a=a, logp=logp, vl=vl_L, vg=vg_L,
                   L=L, tau=tau, sharp=sharp, mu=mu, d_obs=d_obs, I=I, h=ag["h"], planned=planned, L_pl=L_pl, dbin=dbin,
                   decided=~planned | (L_pl >= 1), lam_rel=lam / cfg.lam_ref, model_queries=think)
        if cfg.wm_to_policy:
            rec["wm_tok"] = wm_in
        if rho_on:
            rec["rho"] = jax.lax.stop_gradient(rho)
        diag = dict(S=S, u=u, lam=lam, L=L, n_ow=n_ow, n_al=n_al, slots=mem["u"].sum(-1), I=I, att=att, Lam=Lam, planned=planned, L_pl=L_pl,
                    acc1=acc1, valid=ag["valid"], snr=snr,
                    att_ent=-(att * jnp.log(att + 1e-12)).sum(-1))
        ag = dict(ag, h=h_new, mem=mem, prev_map=mp, prev_vl=vl_L, E_pred=E_pred, nce_bar=nce_bar, nce_fast=nce_fast,
                  nce_slow=nce_slow, plan=plan, plan_len=plan_len, dis_bar=dis_bar, Lam_prev=jax.lax.stop_gradient(Lam), lrn_prev=jax.lax.stop_gradient(lrn),
                  wm_tok=jax.lax.stop_gradient(wm_tok))
        return a, rec, ag, extra, diag

    def alternatives(st, key):
        """Next views under all 17 actions from the same state and random key as the real step (compact codes)."""
        if not oracle_active:
            raise ValueError("Counterfactual simulator queries require legacy_mode=True and an active world model")
        k_step, _ = jax.random.split(key)
        s0 = st.env.replace(achievements=jnp.zeros_like(st.env.achievements))
        nxt = jax.vmap(lambda a: env.base.get_obs(env.base.step_env(k_step, s0, a, env.params)[1]))(jnp.arange(17))
        return codes_from_map(nxt[:, :MAP_END].reshape(17, 7, 9, 21))

    def after_step(ag, obs2, info, alt):
        done = info["done"]
        n = done.shape[0]
        fresh = init_agent(obs2)
        mp2 = obs2["view"][:, :MAP_END].reshape(n, 7, 9, 21)
        keep = dict(ag, alt_codes=alt, valid=~done, spk=info["spike"].astype(jnp.float32), prev_map=ag["prev_map"])
        out = {}
        for k in ag:
            if k in ("nce_bar", "nce_fast", "nce_slow", "dis_bar"):
                out[k] = keep[k]                                          # per slot, not reset at birth
            elif k == "prev_map":
                out[k] = jnp.where(done[:, None, None, None], mp2, ag["prev_map"])
            else:
                dv = done.reshape(-1, *([1] * (keep[k].ndim - 1))) if not isinstance(keep[k], dict) else None
                out[k] = (jax.tree.map(lambda f, o: jnp.where(done.reshape(-1, *([1] * (o.ndim - 1))), f, o), fresh[k], keep[k])
                          if isinstance(keep[k], dict) else jnp.where(dv, fresh[k], keep[k]))
        return out

    def evaluate(p, key, pctx=None, zeta=0.0, v_scale=1.0):
        """zeta and v_scale: the training run's price gate and local-value scale, so acting matches training."""
        out = []
        for i, eenv in enumerate(eval_envs):
            k = jax.random.fold_in(key, i)
            obs, st = jax.vmap(eenv.reset)(jax.random.split(k, cfg.eval_envs))
            ag = init_agent(obs)

            def step(c, kk):
                st, obs, ag, alive, ach, life, cause = c
                ka, ks = jax.random.split(kk)
                keys = jax.random.split(ks, cfg.eval_envs)
                a, _, ag, _, _ = act(p, ag, obs, st, ka, zeta, v_scale, True, 0.0, pctx)
                alt = jax.vmap(alternatives)(st, keys) if oracle_active else jnp.zeros((keys.shape[0], 17, 63), jnp.int16)
                obs2, st2, info = jax.vmap(eenv.step)(keys, st, a)
                ag = after_step(ag, obs2, info, alt)
                ach = jnp.where(alive[:, None], ach | info["events"], ach)
                life = life + alive
                cause = jnp.where(alive & info["done"], info["cause"], cause)
                return (st2, obs2, ag, alive & ~info["done"], ach, life, cause), None

            init = (st, obs, ag, jnp.ones(cfg.eval_envs, bool), jnp.zeros((cfg.eval_envs, N_ACH), bool),
                    jnp.zeros(cfg.eval_envs, jnp.int32), jnp.zeros(cfg.eval_envs, jnp.int32))
            (_, _, _, alive, ach, life, cause), _ = jax.lax.scan(step, init, jax.random.split(k, cfg.eval_cap))
            out.append(dict(rates=100.0 * ach.mean(0), life=life.mean(), still_alive=alive.mean(),
                            simulator_queries=jnp.int32(17 * cfg.eval_envs * cfg.eval_cap if oracle_active else 0),
                            causes=jax.nn.one_hot(cause, N_CAUSE).sum(0)))
        return jax.tree.map(lambda *x: jnp.stack(x), *out)

    def lr_schedule(count):
        # optimizer steps per update include the world-model-only passes; clip so the rate never turns negative
        frac = jnp.maximum(1.0 - (count // (cfg.n_minibatches * (cfg.epochs + cfg.wm_epochs))) / n_updates, 0.0)
        return cfg.lr * frac if cfg.anneal_lr else cfg.lr

    def train(rng):
        if cfg.use_planning and not cfg.legacy_mode and not cfg.planning_test_fixture:
            raise ValueError("A planning validation is checkpoint-specific; training would invalidate it. Use evaluate_validated.")
        rng, k_init, k_env = jax.random.split(rng, 3)
        obs0, st0 = jax.vmap(env.reset)(jax.random.split(k_env, cfg.n_envs))
        ag0 = init_agent(obs0)
        n = cfg.n_envs
        dummy = dict(cells=ag0["prev_map"], h=ag0["h"], body=obs0["body"], price0=jnp.zeros((n, 5)), theta=obs0["theta"],
                     d_obs=jnp.zeros((n, 63)), sharp=jnp.ones(n), place=place_code(obs0["p"]),
                     body_in=jnp.zeros((n, 39)), threat3=jnp.zeros((n, 3)), a_prev=jnp.full(n, NO_ACTION),
                     mf=jnp.zeros((n, 5, 5)), a=jnp.zeros(n, jnp.int32))
        params = net.init(k_init, **dummy)
        tx = (optax.adam(lr_schedule, eps=1e-5) if cfg.grad_split
              else optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr_schedule, eps=1e-5)))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)

        def update(carry, _):
            ts, st, obs, ag, rng, rn, gate, upd_i = carry
            t_glob = upd_i * per_update
            frozen = t_glob >= cfg.t_freeze
            v_scale = jnp.sqrt(rn["s_l"][2])
            ag_start = ag

            def env_step(c, _):
                st, obs, ag, rng = c
                rng, k_a, k_s = jax.random.split(rng, 3)
                keys = jax.random.split(k_s, n)
                pctx = dict(on=(gate["acc1_ema"] >= a_gate) & (t_glob >= cfg.T_pl), U=gate["U"],
                            scales=jnp.array([v_scale, jnp.sqrt(rn["s_g"][2])]), acc1=gate["acc1_ema"])
                if cfg.planning_test_fixture:
                    pctx["on"] = jnp.bool_(True)
                a, rec, ag2, extra, diag = act(ts.params, ag, obs, st, k_a, gate["zeta"], v_scale, frozen, 1.0, pctx)
                alt = jax.vmap(alternatives)(st, keys) if oracle_active else jnp.zeros((keys.shape[0], 17, 63), jnp.int16)
                obs2, st2, info = jax.vmap(env.step, (0, 0, 0, None, 0))(keys, st, a, t_glob, extra)
                def timeout_values(_):
                    terminal_obs = info["terminal_obs"]
                    terminal_ag = after_step(ag2, terminal_obs, dict(info, done=jnp.zeros_like(info["done"])), alt)
                    terminal_st = st.replace(env=st.env.replace(timestep=info["ep_length"]),
                                             counts=st.counts + info["events"].astype(st.counts.dtype))
                    _, final_rec, _, _, _ = act(ts.params, terminal_ag, terminal_obs, terminal_st,
                                                jax.random.fold_in(k_a, 29), gate["zeta"], v_scale, frozen, 0.0)
                    return final_rec["vl"], final_rec["vg"]
                terminal_vl, terminal_vg = jax.lax.cond(info["timeout"].any(), timeout_values,
                                                      lambda _: (jnp.zeros(n), jnp.zeros(n)), operand=None)
                ag3 = after_step(ag2, obs2, info, alt)
                d = info["done"]
                rec = dict(rec, alt=alt, rl=info["r_loc"], r_ach=info["r_ach"], d=d, trunc=info["timeout"].astype(jnp.float32),
                           events=info["events"].astype(jnp.float32), next_body=info["body"], died=info["died"].astype(jnp.float32),
                           terminal_vl=terminal_vl, terminal_vg=terminal_vg)
                if not cfg.legacy_mode:
                    terminal_obs = info["terminal_obs"]
                    actual_delta = (info["true_pos"] - st.env.player_position)[:, ::-1]
                    move_target = jnp.argmax(jnp.all(actual_delta[:, None] == MOVE_DELTAS[None], -1), -1)
                    rec = dict(rec, next_tail=terminal_obs["view"][:, MAP_END:], next_theta=terminal_obs["theta"],
                               next_dmg=terminal_obs["dmg"], next_inv=terminal_obs["inv"], actual_move=move_target,
                               next_codes=codes_from_map(terminal_obs["view"][:, :MAP_END].reshape(n, 7, 9, 21)),
                               move_target_valid=jnp.all(actual_delta[:, None] == MOVE_DELTAS[None], -1).any(-1))
                log = dict(n_eps=d.sum(), died=info["died"].sum(), ach=(info["ep_achievements"] & d[:, None]).sum(0),
                           world_keys=info["world_key"], model_queries=rec["model_queries"].sum(),
                           length=(info["ep_length"] * d).sum(), causes=(jax.nn.one_hot(info["cause"], N_CAUSE) * d[:, None]).sum(0),
                           S=diag["S"].mean(), u=diag["u"].mean(), lam=diag["lam"].mean(), L=diag["L"].mean(),
                           writes=(diag["n_ow"] + diag["n_al"]).mean(), allocs=diag["n_al"].mean(), slots=diag["slots"].mean(),
                           I=diag["I"].mean(), I_sq=(diag["I"] ** 2).mean(),
                           simulator_queries=jnp.int32(17 * n if oracle_active else 0),
                           acc1=(diag["acc1"] * diag["valid"]).sum() / jnp.maximum(diag["valid"].sum(), 1),
                           att_ent=diag["att_ent"].mean(), pi_err=info["pi_err"].mean(), safety=info["safety"].mean(),
                           planned=diag["planned"].mean(), L_pl=diag["L_pl"].mean(),
                           sleep=st.env.is_sleeping.mean(), asleep_death=info["asleep_at_death"].sum(), snr=diag["snr"].mean())
                return (st2, obs2, ag3, rng), (rec, log)

            (st, obs, ag, rng), (tr, log) = jax.lax.scan(env_step, (st, obs, ag, rng), None, cfg.n_steps)
            # rewards, normalization, GAE
            kappa = gate["kappa"]
            rg = cfg.omega0 * tr["r_ach"] + kappa * tr["I"]
            cur_frac = (kappa * tr["I"]).sum() / ((kappa * tr["I"]).sum() + jnp.abs(cfg.omega0 * tr["r_ach"]).sum() + 1e-8)
            if cfg.cur_share > 0:                      # fix 1: hold curiosity's share of the extrinsic return at the target
                kappa = jnp.clip(kappa * jnp.exp(0.1 * (cfg.cur_share - cur_frac) / cfg.cur_share), 1e-4, 1e3)

            def disc(c, t):
                R_l, R_g = c
                R_l = R_l * cfg.gamma_loc * (1 - t[2]) + t[0]
                R_g = R_g * cfg.gamma_ext * (1 - t[2]) + t[1]
                return (R_l, R_g), (R_l, R_g)
            (R_l, R_g), (Rs_l, Rs_g) = jax.lax.scan(disc, (rn["R_l"], rn["R_g"]), (tr["rl"], rg, tr["first"].astype(jnp.float32)))

            def upd_stat(stat, x):
                cnt, mean, var = stat
                bn, bm, bv = x.size, x.mean(), x.var()
                tot = cnt + bn
                dl = bm - mean
                return (tot, mean + dl * bn / tot, (var * cnt + bv * bn + dl ** 2 * cnt * bn / tot) / tot)
            rn = dict(R_l=R_l, R_g=R_g, s_l=upd_stat(rn["s_l"], Rs_l), s_g=upd_stat(rn["s_g"], Rs_g))
            rl_n = tr["rl"] / jnp.sqrt(rn["s_l"][2] + 1e-8)
            rg_n = rg / jnp.sqrt(rn["s_g"][2] + 1e-8)
            # bootstrap values at the rollout end
            _, rec_last, _, _, _ = act(ts.params, ag, obs, st, jax.random.fold_in(rng, 3), gate["zeta"], v_scale, frozen, 0.0)

            adv_l = generalized_advantage(rl_n, tr["vl"], rec_last["vl"], tr["d"], tr["trunc"], tr["terminal_vl"], cfg.gamma_loc, cfg.gae_lambda)
            adv_g = generalized_advantage(rg_n, tr["vg"], rec_last["vg"], tr["d"], tr["trunc"], tr["terminal_vg"], cfg.gamma_ext, cfg.gae_lambda)
            tgt_l, tgt_g = adv_l + tr["vl"], adv_g + tr["vg"]
            adv = adv_l + adv_g

            def seq_forward(p, h0, t):
                def f(h, x):
                    h = jnp.where(x["first"][:, None], 0.0, h)
                    mp_x = map_from_codes(x["codes"])
                    E = ap(p, mp_x, m=OrgNet.perceive)
                    E = jnp.where(frozen, jax.lax.stop_gradient(E), E)
                    if cfg.use_priority:
                        att = ap(p, E, h, x["body"], x["price0"] / cfg.lam_ref, x["theta"], x["d_obs"], x["sharp"], m=OrgNet.priority)
                    else:
                        att = jnp.full(E.shape[:-1], 1 / 63)
                    th = x["theta"]
                    threat3 = jnp.stack([th.max(-1), th.mean(-1), th[:, 31]], -1)
                    body_in = jnp.concatenate([x["body"], x["price0"] / cfg.lam_ref, x["r_prev"], x["dmg"], x["dc"], x["tail"]], -1)
                    E_in, att_b, flat = gate_inputs(E, mp_x, att, body_in)
                    xs = ap(p, E_in, place_code(x["p"]), body_in, threat3, x["a_prev"], h, x["mf"], m=OrgNet.encode,
                            flat=flat, att_bias=att_b, wm_tok=x["wm_tok"] if cfg.wm_to_policy else None)
                    logits, vl, vg, eta, s = ap(p, xs, x["body"], m=OrgNet.loop_heads)
                    Lx = x["L"]
                    pick = lambda y: jnp.take_along_axis(y, Lx[(None, slice(None)) + (None,) * (y.ndim - 2)], 0)[0]
                    h2 = ap(p, h, pick(s), m=OrgNet.pfc)
                    x_L = pick(xs)
                    if wm_active and cfg.n_wm_heads > 1:
                        E_hat, db, ach, E_ens, wm_summary = ap(p, x_L, x["a"], m=OrgNet.predict, ens=True, ret_x=True, inventory=x["inv"])
                    elif wm_active:
                        E_hat, db, ach, wm_summary = ap(p, x_L, x["a"], m=OrgNet.predict, ret_x=True, inventory=x["inv"])
                        E_ens = jnp.zeros(())
                    else:
                        E_hat = db = ach = E_ens = jnp.zeros(())
                    death = ap(p, wm_summary, m=OrgNet.death_logits) if (wm_active and not cfg.legacy_mode) else jnp.zeros(x["a"].shape)
                    context = ap(p, wm_summary, m=OrgNet.transition_context) if (wm_active and not cfg.legacy_mode) else {}
                    vens = ap(p, jax.lax.stop_gradient(s), x["body"], m=OrgNet.vloc_ens) if cfg.n_vheads > 1 else jnp.zeros(())
                    pe = ap(p, x_L, m=OrgNet.pos_embed)
                    return h2, (pick(logits), vl, vg, eta, E_hat, db, ach, att, pe, E_ens, vens, logits, death, context)
                return jax.lax.scan(f, h0, t)[1]

            def epoch(c, _, wm_only=False):
                ts, rng = c
                rng, k, k_neg = jax.random.split(rng, 3)
                perm = jax.random.permutation(k, n)
                sh = lambda x: jnp.swapaxes(jnp.take(x, perm, 1).reshape(x.shape[0], cfg.n_minibatches, mbe, *x.shape[2:]), 0, 1)
                hs = jnp.take(ag_start["h"], perm, 0).reshape(cfg.n_minibatches, mbe, -1)
                mbs = (hs, jax.tree.map(sh, tr), sh(adv), sh(tgt_l), sh(tgt_g), jax.random.split(k_neg, cfg.n_minibatches))

                def mb_step(ts, m_):
                    h_mb, t, a_mb, tl, tg, kn = m_

                    def loss_fn(p):
                        logits, vl, vg, eta, E_hat, db, ach, att, pe, E_ens, vens, logits_all, death, context = seq_forward(p, h_mb, t)
                        T_ = logits.shape[0]
                        mu = t["mu"]
                        wmean = lambda x: (x * mu).sum() / mu.sum()
                        # policy
                        if mix_halt:                            # marginal action entropy; the PPO ratio below uses joint depth/action likelihood
                            lp_all = mixture_logp(jnp.moveaxis(logits_all, 1, 0), jnp.moveaxis(eta, 1, 0), t["tau"])
                        else:
                            lp_all = jax.nn.log_softmax(logits / t["tau"][..., None])
                        logp = jnp.take_along_axis(lp_all, t["a"][..., None], -1)[..., 0]
                        if mix_halt:
                            logp = joint_depth_logp(jnp.moveaxis(logits_all, 1, 0), jnp.moveaxis(eta, 1, 0), t["tau"], t["L"], t["a"])
                        ratio = jnp.exp(logp - t["logp"])
                        an = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * an)
                        pl = t["planned"].astype(jnp.float32)
                        pg = pg * (1.0 - pl)                                    # PPO only on the student's own choices
                        distill = distill_loss(logp, pl, cfg.distill_mean)
                        ent = -(jnp.exp(lp_all) * lp_all).sum(-1)
                        # values at every loop
                        vloss = ((jnp.moveaxis(vl, 1, 0) - tl[None]) ** 2 + (jnp.moveaxis(vg, 1, 0) - tg[None]) ** 2).mean(0)
                        valid = (1.0 - t["d"][:-1].astype(jnp.float32))
                        if wm_active:
                            # world model: targets are the next step's tokens in the same sequence
                            next_codes = t["codes"][1:] if cfg.legacy_mode else t["next_codes"][:-1]
                            target_valid = valid if cfg.legacy_mode else jnp.ones_like(valid)
                            E_next = jax.lax.stop_gradient(ap(p, map_from_codes(next_codes), m=OrgNet.perceive))
                            if oracle_active:
                                E_alt = jax.lax.stop_gradient(ap(p, map_from_codes(t["alt"][:-1]), m=OrgNet.perceive))
                                idx = jax.random.randint(kn, (cfg.n_batch_neg,), 0, (T_ - 1) * mbe)
                                flatE = E_next.reshape((T_ - 1) * mbe, 63, -1)[idx]
                                flatC = t["codes"][1:].reshape((T_ - 1) * mbe, 63)[idx]
                                extra = jnp.broadcast_to(flatE, (T_ - 1, mbe, *flatE.shape))
                                extra_mask = flatC[None, None] != t["codes"][1:][:, :, None, :]
                            l_loops = []
                            for li in range(K):
                                if oracle_active:
                                    lc, _, _ = nce_cells(E_hat[:-1, li], E_next, E_alt, t["alt"][:-1], t["codes"][1:], extra, extra_mask)
                                else:
                                    lc = normalized_latent_error(E_hat[:-1, li], E_next)
                                l_loops.append(lc)
                            l_loops = jnp.stack(l_loops)                                             # (K, T-1, mb, 63)
                            latent = l_loops.mean((0, -1))
                            nce = latent if oracle_active else jnp.zeros_like(latent)
                            dbody = (t["body"][1:] if cfg.legacy_mode else t["next_body"][:-1]) - t["body"][:-1]
                            bl = ((db[:-1] - dbody[:, None]) ** 2).sum(-1).mean(1)
                            yl = optax.sigmoid_binary_cross_entropy(ach[:-1], t["events"][:-1][:, None]).sum(-1).mean(1)
                            wm = latent
                            for hi in range(1, cfg.n_wm_heads):    # fix 1: every extra head learns the same next cells
                                if oracle_active:
                                    lh, _, _ = nce_cells(E_ens[:-1, hi], E_next, E_alt, t["alt"][:-1], t["codes"][1:], extra, extra_mask)
                                else:
                                    lh = normalized_latent_error(E_ens[:-1, hi], E_next)
                                if cfg.curiosity == "ens":         # each head sees its own random half of the environments
                                    bm = jax.random.bernoulli(jax.random.fold_in(kn, hi), 0.5, (mbe,)).astype(jnp.float32)
                                    lh = lh * bm[None, :, None] / jnp.maximum(bm.mean(), 1.0 / mbe)
                                wm = wm + lh.mean(-1) / (cfg.n_wm_heads - 1)
                            changed_acc = changed_n = jnp.float32(0.0)
                            if has_code_head:
                                clog = ap(p, E_hat[:-1, -1], m=OrgNet.decode)                        # (T-1, mb, 63, 85)
                                tgt = next_codes.astype(jnp.int32)
                                ce = optax.softmax_cross_entropy_with_integer_labels(clog, tgt).mean(-1)
                                wm = wm + cfg.c_code * ce
                                code_acc = ((jnp.argmax(clog, -1) == tgt).mean(-1) * target_valid).sum() / jnp.maximum(target_valid.sum(), 1)
                                changed = (tgt != t["codes"][:-1]) * target_valid[..., None]
                                changed_n = changed.sum()
                                changed_acc = ((jnp.argmax(clog, -1) == tgt) * changed).sum() / jnp.maximum(changed_n, 1)
                            else:
                                code_acc = jnp.float32(0.0)
                            wm = (wm + bl + yl) * valid if cfg.legacy_mode else wm + bl + yl
                            context_loss = jnp.zeros_like(wm)
                            move_acc = jnp.float32(0.0)
                            if not cfg.legacy_mode:
                                wm = wm + optax.sigmoid_binary_cross_entropy(death[:-1], t["died"][:-1])
                                cx = jax.tree.map(lambda v: v[:-1], context)
                                tail_target, damage_target = t["next_tail"][:-1], t["next_dmg"][:-1]
                                move_valid = t["move_target_valid"][:-1]
                                context_loss = optax.softmax_cross_entropy_with_integer_labels(cx["move_logits"], t["actual_move"][:-1]) * move_valid
                                move_acc = ((jnp.argmax(cx["move_logits"], -1) == t["actual_move"][:-1]) * move_valid).sum() / jnp.maximum(move_valid.sum(), 1)
                                context_loss += optax.softmax_cross_entropy(cx["direction_logits"], tail_target[..., :4])
                                context_loss += (jax.nn.sigmoid(cx["light_logit"]) - tail_target[..., 4]) ** 2
                                context_loss += optax.sigmoid_binary_cross_entropy(cx["sleep_logit"], tail_target[..., 5])
                                context_loss += ((cx["theta"] - t["next_theta"][:-1]) ** 2).mean(-1)
                                context_loss += ((cx["inventory_delta"] - (t["next_inv"][:-1] - t["inv"][:-1])) ** 2).mean(-1)
                                context_loss += ((jax.nn.sigmoid(cx["damage_raw"][..., :2]) - damage_target[..., :2]) ** 2).mean(-1)
                                context_loss += optax.softmax_cross_entropy(cx["damage_raw"][..., 2:6], damage_target[..., 2:6])
                                context_loss += optax.softmax_cross_entropy(cx["damage_raw"][..., 6:11], damage_target[..., 6:11])
                                wm += context_loss
                            target_valid = valid if cfg.legacy_mode else jnp.ones_like(valid)
                            body_mse = (bl * target_valid).sum() / jnp.maximum(target_valid.sum() * 5, 1)
                            event_n = (t["events"][:-1] * target_valid[..., None]).sum()
                            event_fn = ((ach[:-1, -1] < 0) * t["events"][:-1] * target_valid[..., None]).sum()
                            death_n = t["died"][:-1].sum()
                            death_fn = ((death[:-1] < 0) * t["died"][:-1]).sum() if not cfg.legacy_mode else jnp.float32(0.0)
                            death_negative_n = (1.0 - t["died"][:-1]).sum()
                            death_fp = ((death[:-1] >= 0) * (1.0 - t["died"][:-1])).sum() if not cfg.legacy_mode else jnp.float32(0.0)
                            death_brier = ((jax.nn.sigmoid(death[:-1]) - t["died"][:-1]) ** 2).mean() if not cfg.legacy_mode else jnp.float32(0.0)
                            event_fp = ((ach[:-1, -1] >= 0) * (1.0 - t["events"][:-1]) * target_valid[..., None]).sum()
                            y_err = jax.lax.stop_gradient(l_loops[-1])
                            y_err = y_err / (y_err.sum(-1, keepdims=True) + 1e-8)
                        else:
                            nce = wm = jnp.zeros_like(valid)
                            y_err, code_acc = None, jnp.float32(0.0)
                            latent = jnp.zeros_like(valid)
                            changed_acc = changed_n = body_mse = event_n = event_fn = death_n = death_fn = jnp.float32(0.0)
                            death_negative_n = death_fp = death_brier = event_fp = jnp.float32(0.0)
                            context_loss = jnp.zeros_like(valid)
                            move_acc = jnp.float32(0.0)
                        # priority target: where the next prediction errs (v5) plus where the value depends on the cell (fix 2)
                        y = y_err
                        if rho_on:
                            r_ = t["rho"][:-1]
                            r_ = r_ / (r_.sum(-1, keepdims=True) + 1e-8)
                            y = cfg.pri_value * r_ if y is None else (y + cfg.pri_value * r_) / (1.0 + cfg.pri_value)
                        pri = (-(y * jnp.log(att[:-1] + 1e-12)).sum(-1) * valid if (y is not None and cfg.use_priority)
                               else jnp.zeros_like(valid))
                        # halting: predicted gain of one more loop
                        vsum = vl + vg
                        eta_l = ((eta[:, :-1] - jax.lax.stop_gradient(vsum[:, 1:] - vsum[:, :-1])) ** 2).sum(1) if K > 1 else jnp.zeros_like(tl)
                        ponder = jnp.zeros_like(tl)
                        if mix_halt:                            # v7: no regression target; a cost per expected extra loop
                            q = halt_probs(jnp.moveaxis(eta, 1, 0))                                 # (K, T, mb)
                            ponder = cfg.c_ponder * t["lam_rel"] * (q * jnp.arange(K)[:, None, None]).sum(0)
                            eta_l = jnp.zeros_like(tl)
                        # loop closure within each sequence: same path-integrated position, > 10 steps apart, same life
                        life_id = jnp.cumsum(t["first"].astype(jnp.int32), 0)
                        same_p = jnp.all(t["p"][:, None] == t["p"][None, :], -1)                  # (T, T, mb)
                        far = jnp.abs(jnp.arange(T_)[:, None] - jnp.arange(T_)[None, :]) > 10
                        same_life = life_id[:, None] == life_id[None, :]
                        posm = same_p & far[..., None] & same_life
                        z = pe / (jnp.linalg.norm(pe, axis=-1, keepdims=True) + 1e-8)
                        sim = jnp.einsum("imd,jmd->ijm", z, z) / cfg.tau_c
                        sim = jnp.where(jnp.eye(T_, dtype=bool)[..., None], -1e9, sim)
                        lse_all = jax.nn.logsumexp(sim, 1)
                        lse_pos = jax.nn.logsumexp(jnp.where(posm, sim, -1e9), 1)
                        has = posm.any(1)
                        lc_loss = jnp.where(has, lse_all - lse_pos, 0.0).sum() / jnp.maximum(has.sum(), 1)
                        main = wmean(pg - cfg.ent_coef * ent + cfg.c_V * vloss + cfg.c_eta * eta_l + ponder)
                        aux = (wm * mu[:-1]).sum() / mu[:-1].sum() * cfg.c_WM + (pri * mu[:-1]).sum() / mu[:-1].sum() * cfg.c_a
                        rl_total = main + cfg.c_pl * distill
                        aux_total = aux + cfg.c_lc * lc_loss
                        if cfg.n_vheads > 1:                      # fix 4: extra local-value heads on the frozen summary
                            aux_total = aux_total + cfg.c_V * ((vens[:, 1:] - tl[:, None, None]) ** 2).mean()
                        wm_total = (wm * mu[:-1]).sum() / mu[:-1].sum() * max(cfg.c_WM, 1.0 if cfg.wm_epochs > 0 else 0.0)
                        total = rl_total + aux_total
                        clipfrac = (jnp.abs(ratio - 1.0) > cfg.clip).mean()
                        approx_kl = ((ratio - 1.0) - jnp.log(ratio)).mean()
                        return total, (vloss.mean(), nce.mean(), lc_loss, has.mean(), ent.mean(), clipfrac, approx_kl, (pg * mu).sum() / mu.sum(),
                                       rl_total, aux_total, wm_total, code_acc, latent.mean(), changed_acc, changed_n,
                                       body_mse, event_n, event_fn, death_n, death_fn, death_negative_n, death_fp, death_brier, event_fp,
                                       context_loss.mean(), move_acc)

                    if wm_only:                            # fix 3: world-model-only pass (with wm_sep it touches only the world model)
                        (_, aux), g = jax.value_and_grad(lambda q: (lambda o: (o[1][10], o[1]))(loss_fn(q)), has_aux=True)(ts.params)
                        if cfg.grad_split and cfg.clip_wm_pass:   # v7: under grad_split the optimizer has no clip of its own
                            g = clip_tree(g, cfg.max_grad_norm)
                    elif cfg.grad_split:
                        (_, aux), g_rl = jax.value_and_grad(lambda q: (loss_fn(q)[1][8], loss_fn(q)[1]), has_aux=True)(ts.params)
                        g_aux = jax.grad(lambda q: loss_fn(q)[1][9])(ts.params)
                        def clip(gr):
                            sc = jnp.minimum(1.0, cfg.max_grad_norm / (optax.global_norm(gr) + 1e-8))
                            return jax.tree.map(lambda x: x * sc, gr)
                        g = jax.tree.map(lambda a_, b_: a_ + b_, clip(g_rl), clip(g_aux))
                    else:
                        (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    ts_new = ts.apply_gradients(grads=g)
                    if wm_only and cfg.wm_sep:             # Adam momentum must not move the policy during a world-model pass
                        ts_new = only_wm_moves(ts_new, ts)
                    return ts_new, (aux, group_norms(g))

                ts, aux = jax.lax.scan(mb_step, ts, mbs)
                return (ts, rng), aux

            (ts, rng), (aux, gn) = jax.lax.scan(epoch, (ts, rng), None, cfg.epochs)
            if cfg.wm_epochs > 0:
                (ts, rng), _ = jax.lax.scan(lambda c, x: epoch(c, x, wm_only=True), (ts, rng), None, cfg.wm_epochs)
            gn = gn.mean((0, 1))
            vl_loss = aux[0].mean()
            vl_ema = gate["vl_ema"] + 0.01 * (vl_loss - gate["vl_ema"])
            snr_ema = gate["snr_ema"] + 0.1 * (log["snr"].mean() - gate["snr_ema"])
            if cfg.price_gate == "snr":                # fix 4: open when the price's signal exceeds the heads' disagreement
                t_star = jnp.where((gate["t_star"] < 0) & (snr_ema > cfg.snr_thr), t_glob, gate["t_star"])
            else:
                t_star = jnp.where((cfg.eps_V > 0) & (gate["t_star"] < 0) & (vl_ema < cfg.eps_V), t_glob, gate["t_star"])
            zeta = jnp.where(t_star >= 0, jnp.clip((t_glob - t_star) / cfg.T_zeta, 0.0, 1.0), 0.0)
            acc1_ema = gate["acc1_ema"] + 0.1 * (log["acc1"].mean() - gate["acc1_ema"])
            dec = tr["decided"]
            onehot = jax.nn.one_hot(tr["dbin"], 4)[..., :, None] * jax.nn.one_hot(tr["L_pl"], sz["L_max"] + 1)[..., None, :] * dec[..., None, None]
            cnt = onehot.sum((0, 1))
            mean_adv = (onehot * adv[..., None, None]).sum((0, 1)) / jnp.maximum(cnt, 1.0)
            U = jnp.where(cnt > 0, gate["U"] + 0.1 * (mean_adv - gate["U"]), gate["U"])
            gate = dict(vl_ema=vl_ema, t_star=t_star, zeta=zeta, acc1_ema=acc1_ema, U=U, kappa=kappa, snr_ema=snr_ema)
            world_keys = log.pop("world_keys")
            log = jax.tree.map(lambda x: x.sum(0), log)
            log["world_keys"] = world_keys
            for k in ("S", "u", "lam", "L", "writes", "allocs", "slots", "I", "acc1", "att_ent", "pi_err", "safety", "planned", "L_pl", "sleep", "snr"):
                log[k] = log[k] / cfg.n_steps
            log.update(vl_loss=vl_loss, nce=aux[1].mean(), lc=aux[2].mean(), lc_frac=aux[3].mean(), zeta=zeta, vl_ema=vl_ema,
                       acc1_ema=acc1_ema, ent=aux[4].mean(), clipfrac=aux[5].mean(), approx_kl=aux[6].mean(), pg=aux[7].mean(),
                       tau=tr["tau"].mean(), kappa=kappa, cur_frac=cur_frac, code_acc=aux[11].mean(), snr_ema=snr_ema,
                       **{f"g_{k}": gn[i] for i, k in enumerate(list(GROUPS) + ["total"])})
            log.update(I_var=jnp.maximum(log["I_sq"] / cfg.n_steps - log["I"] ** 2, 0.0),
                       wm_latent=aux[12].mean(), changed_code_acc=aux[13].mean(), changed_code_n=aux[14].sum(),
                       body_mse=aux[15].mean(), event_positive_n=aux[16].sum(), event_false_negative_n=aux[17].sum(),
                       death_positive_n=aux[18].sum(), death_false_negative_n=aux[19].sum(),
                       death_negative_n=aux[20].sum(), death_false_positive_n=aux[21].sum(), death_brier=aux[22].mean(),
                       event_false_positive_n=aux[23].sum(),
                       context_loss=aux[24].mean(), actual_move_acc=aux[25].mean(),
                       reward_scale_local=v_scale, reward_scale_achievement=jnp.sqrt(rn["s_g"][2]),
                       death_head_available=jnp.int32(wm_active and not cfg.legacy_mode))
            log["I_cv"] = jnp.sqrt(log["I_var"]) / (jnp.abs(log["I"]) + 1e-8)
            return (ts, st, obs, ag, rng, rn, gate, upd_i + 1), log

        def segment(carry, _):
            carry, logs = jax.lax.scan(update, carry, None, seg)
            g_ = carry[6]
            pctx = dict(on=(g_["acc1_ema"] >= a_gate) & (carry[7] * per_update >= cfg.T_pl), U=g_["U"],
                        scales=jnp.array([jnp.sqrt(carry[5]["s_l"][2]), jnp.sqrt(carry[5]["s_g"][2])]), acc1=g_["acc1_ema"])
            return carry, (logs, evaluate(carry[0].params, jax.random.fold_in(carry[4], 7), pctx, g_["zeta"],
                                          jnp.sqrt(carry[5]["s_l"][2])))

        stat0 = (jnp.float32(1e-4), jnp.float32(0.0), jnp.float32(1.0))
        rn0 = dict(R_l=jnp.zeros(n), R_g=jnp.zeros(n), s_l=stat0, s_g=stat0)
        gate0 = dict(vl_ema=jnp.float32(1.0), t_star=jnp.int32(-1), zeta=jnp.float32(0.0), acc1_ema=jnp.float32(0.0),
                     kappa=jnp.float32(cfg.kappa0), snr_ema=jnp.float32(0.0),
                     U=jnp.zeros((4, sz["L_max"] + 1)))
        carry = (ts, st0, obs0, ag0, rng, rn0, gate0, jnp.int32(0))
        carry, (logs, evs) = jax.lax.scan(segment, carry, None, cfg.n_evals)
        return jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), logs), evs, carry[0].params

    def evaluate_validated(p, key):
        record = validate_planning_artifact(cfg.planning_validation, cfg)
        if parameter_sha(p) != record["model_sha"]:
            raise ValueError("planning validation belongs to a different model checkpoint")
        pctx = dict(on=jnp.bool_(True), U=jnp.zeros((4, sz["L_max"] + 1)), scales=jnp.asarray(record["return_scales"]), acc1=jnp.float32(1.0))
        return evaluate(p, key, pctx, 0.0, record["return_scales"][0])

    fns = dict(act=act, alternatives=alternatives, after_step=after_step, init_agent=init_agent, env=env, net=net, lr_schedule=lr_schedule,
               only_wm_moves=only_wm_moves, evaluate=evaluate, oracle_active=oracle_active, evaluate_validated=evaluate_validated,
               validate_model_planning=validate_model_planning, model_rollout=repaired_plan_chains, encode_reset=encode_reset)
    return train, n_updates, fns


def summarize(logs, evs, cfg):
    n_eps = logs["n_eps"].sum(1)
    rates = 100.0 * logs["ach"].sum(1) / np.maximum(n_eps[:, None], 1)
    ev_score = crafter_score(evs["rates"])
    auc = ev_score.mean(1)
    last = lambda k: logs[k][:, -20:].mean(1).tolist()
    return dict(
        train_score_per_seed=crafter_score(rates).tolist(), train_reward_pct_per_seed=reward_percent(rates).tolist(),
        episodes_per_seed=n_eps.tolist(), mean_lifespan=float(logs["length"].sum() / max(n_eps.sum(), 1)),
        eval_conds=parse_conds(cfg.eval_conds), eval_score=ev_score.tolist(), eval_life=evs["life"].tolist(),
        eval_still_alive=evs["still_alive"].tolist(), auc_per_seed_condition=auc.tolist(), auc_mean_condition=auc.mean(0).tolist(),
        auc_sd_condition=auc.std(0, ddof=1).tolist() if auc.shape[0] > 1 else None,
        train_causes=logs["causes"].sum((0, 1)).tolist(),
        privileged_simulator_queries=int(logs["simulator_queries"].sum() + evs["simulator_queries"].sum()),
        model_transition_queries=int(logs["model_queries"].sum()), world_exposure_recorded=True,
        world_exposure_layout="seed, update, step, environment, uint32_pair; current visited reset-world root",
        requested_total_steps=cfg.total_steps, requested_complete_updates=cfg.total_steps // (cfg.n_envs * cfg.n_steps),
        executed_updates=int(logs["n_eps"].shape[1]), executed_steps=int(logs["n_eps"].shape[1] * cfg.n_envs * cfg.n_steps),
        evaluation_steps=(np.arange(1, cfg.n_evals + 1) * (logs["n_eps"].shape[1] // cfg.n_evals) * cfg.n_envs * cfg.n_steps).tolist(),
        world_model_objective="legacy_oracle_nce" if cfg.legacy_mode else "logged_code_ce_and_latent_regression",
        learned_price_interpretation="direct_input_sensitivity_with_encoded_summary_fixed",
        planning_semantics="legacy_uncertified" if cfg.legacy_mode else ("planted_test_fixture" if cfg.planning_test_fixture else PLANNING_SCHEMA),
        repaired_computational_energy_charge=0.0, computational_cost_readout="model transition queries and wall time; no invented physical energy cost",
        world_model_error_split="training_rollouts", prediction_count_unit="minibatch_fit_exposures",
        sleep_frac=float(logs["sleep"].mean()), asleep_deaths=int(logs["asleep_death"].sum()), deaths=int(logs["died"].sum()),
        last={k: last(k) for k in ("S", "u", "lam", "L", "writes", "allocs", "slots", "I", "acc1", "att_ent", "pi_err",
                                   "safety", "nce", "lc", "lc_frac", "zeta", "vl_loss", "planned", "L_pl", "acc1_ema",
                                   "ent", "clipfrac", "approx_kl", "tau", "sleep", "g_total", "g_perception", "g_trunk",
                                   "g_heads", "g_pfc", "g_wm", "g_priority", "g_pos", "kappa", "cur_frac", "code_acc",
                                   "snr", "snr_ema", "I_var", "I_cv", "wm_latent", "changed_code_acc", "changed_code_n", "body_mse",
                                   "event_positive_n", "event_false_negative_n", "death_positive_n", "death_false_negative_n",
                                   "death_negative_n", "death_false_positive_n", "death_brier", "event_false_positive_n", "death_head_available",
                                   "context_loss", "actual_move_acc", "reward_scale_local", "reward_scale_achievement") if k in logs},
        planning_on_first_update=[int(np.argmax(x > 0)) if (x > 0).any() else -1 for x in logs["planned"]])


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", default="", choices=[""] + list(PRESETS))   # explicit flags override the preset
    base = AgentConfig()
    if (name := pre.parse_known_args()[0].preset):
        base = replace(base, **PRESETS[name])
    ap_ = argparse.ArgumentParser(parents=[pre])
    ap_.add_argument("--seeds", type=int, default=5)
    ap_.add_argument("--seed0", type=int, default=0)
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--save_params", type=lambda s: s.lower() == "true", default=True)
    ap_.add_argument("--validate_checkpoint", default="", help="checkpoint directory; run held-out planner validation instead of training")
    ap_.add_argument("--validation_spec", default="", help="frozen JSON candidate/key/threshold specification")
    ap_.add_argument("--validation_seed", type=int, default=0, help="index within checkpoint's saved training seeds")
    for f, v in asdict(base).items():
        ap_.add_argument(f"--{f}", type=(lambda s: s.lower() == "true") if isinstance(v, bool) else type(v), default=v)
    args = ap_.parse_args()
    source_sha = code_sha()
    cfg = AgentConfig(**{k: getattr(args, k) for k in asdict(AgentConfig())})
    if args.planning_test_fixture or args.force_plan_depth:
        ap_.error("planted planner fixtures are test-only and cannot run through the production CLI")
    if args.validate_checkpoint:
        from flax import serialization
        if not args.validation_spec:
            ap_.error("--validate_checkpoint requires a frozen --validation_spec")
        checkpoint = json.load(open(os.path.join(args.validate_checkpoint, "summary.json")))
        saved_cfg = AgentConfig(**checkpoint["config"])
        saved_cfg = replace(saved_cfg, use_planning=False, planning_validation="", planning_test_fixture=False, force_plan_depth=0)
        _, _, fns = make_train(saved_cfg)
        stacked = serialization.msgpack_restore(open(os.path.join(args.validate_checkpoint, "params.msgpack"), "rb").read())
        if not 0 <= args.validation_seed < checkpoint["n_seeds"]:
            ap_.error("validation_seed lies outside the saved seed array")
        params = jax.tree.map(lambda x: jnp.asarray(x[args.validation_seed]), stacked)
        spec_bytes = open(args.validation_spec, "rb").read()
        spec = json.loads(spec_bytes)
        if "training_checkpoint" in spec or "training_seed_index" in spec:
            ap_.error("training exposure source comes from --validate_checkpoint and --validation_seed")
        record = fns["validate_model_planning"](params, training_checkpoint=args.validate_checkpoint,
                                                training_seed_index=args.validation_seed, **spec)
        record.update(validation_spec_sha=hashlib.sha256(spec_bytes).hexdigest(), checkpoint=args.validate_checkpoint,
                      checkpoint_seed_index=args.validation_seed, training_source_sha=checkpoint.get("code_sha"))
        if record.get("training_exposure"):
            record["training_exposure"]["checkpoint"] = os.path.relpath(args.validate_checkpoint, args.out)
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "planning_validation.json"), "x") as handle:
            json.dump(record, handle, indent=1)
        print(json.dumps(dict(metrics=record["metrics"], gate=record["gate"])), flush=True)
        return
    if args.seeds < 1:
        ap_.error("seeds must be positive")
    if any(os.path.exists(os.path.join(args.out, name)) for name in ("summary.json", "params.msgpack", "logs.npz", "evals.npz")):
        ap_.error("output contains existing run artifacts; choose a new --out path")
    train, n_updates, _ = make_train(cfg)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    logs, evs, params = jax.block_until_ready(jax.jit(jax.vmap(train))(jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)))
    if args.save_params:
        from flax import serialization
        open(f"{args.out}/params.msgpack", "wb").write(serialization.to_bytes(jax.device_get(params)))
    wall = time.time() - t0
    logs, evs = jax.tree.map(np.asarray, (logs, evs))
    np.savez_compressed(f"{args.out}/logs.npz", **logs)
    np.savez_compressed(f"{args.out}/evals.npz", **evs)
    s = summarize(logs, evs, cfg)
    s.update(config=asdict(cfg), preset=args.preset, seed0=args.seed0, n_seeds=args.seeds, n_updates=n_updates, wall_s=wall, code_sha=source_sha,
             ending_code_sha=code_sha(), source_changed_during_run=code_sha() != source_sha,
             param_count=param_counts(params, args.seeds))
    json.dump(s, open(f"{args.out}/summary.json", "w"), indent=1)
    print(json.dumps(dict(auc=s["auc_mean_condition"], train=float(np.mean(s["train_score_per_seed"])),
                          life=s["mean_lifespan"], wall_s=wall, last=s["last"])), flush=True)


if __name__ == "__main__":
    main()

"""ITC policy adapter with explicit causal event-bank inputs.

The upstream pixel encoder, recurrent module and actor/critic are reused. The
world model is not replaced here. Event descriptors are fixed observed-pixel
patch means plus observed actions/outcomes; learned keys are recomputed under
current parameters, so no stale embedding cache is consumed.

Default event descriptor: 5*9*9*3 + 4*(17+3) + 4 = 1299 float32 values.
Unique-table cap: 4096*1299*4 = 21,282,816 bytes. A bank-index tensor for a
48*96 rollout and 256 slots costs 4,718,592 bytes, plus the same boolean mask.
Encoded tables use 4096*(128+128+4)*4 = 4,259,840 bytes. These are input bounds,
not a full GPU training peak; profile the upstream CNN/heads and AD separately.
"""
import importlib
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from organism.models.mantle_branch import MantleBranch, forecast_loss

ITC_PIN = "4dfa22a770bfca8871ca77144c98adf8d372b79e"


def descriptor_dim(num_actions=17):
    return 5 * 9 * 9 * 3 + 4 * (num_actions + 3) + 4


def event_descriptor(record, num_actions=17):
    """Encode an immutable, already observed clip without IDs or simulator labels."""
    arrays = record.arrays()
    n = record.end_step - record.start_step
    frames = arrays["observations"]
    if frames.shape != (n + 1, 63, 63, 3) or not 1 <= n <= 4:
        raise ValueError("ITC descriptors require 1..4 transitions with 63x63 RGB frames")
    action = arrays["actions"]
    if not 1 <= num_actions <= 64 or np.any(action >= num_actions):
        raise ValueError("event action exceeds the declared action space")
    pooled = frames.reshape(n + 1, 9, 7, 9, 7, 3).mean((2, 4), dtype=np.float32) / 255.
    # Left padding retains chronological alignment: the last frame is always now.
    pixels = np.zeros((5, 9, 9, 3), np.float32)
    pixels[-n-1:] = pooled
    transitions = np.zeros((4, num_actions + 3), np.float32)
    transitions[-n:, :num_actions] = np.eye(num_actions, dtype=np.float32)[action]
    transitions[-n:, num_actions:] = np.stack(
        [arrays["rewards"], arrays["terminated"], arrays["truncated"]], -1)
    valid = np.zeros(4, np.float32)
    valid[-n:] = 1.
    return np.concatenate([pixels.reshape(-1), transitions.reshape(-1), valid])


def coarse_observables(observations):
    """Fixed 2x2 RGB means from permitted normalized pixels, for forecast labels."""
    x = jnp.asarray(observations)
    if x.shape[-3:] != (63, 63, 3):
        raise ValueError("coarse observation targets require 63x63 RGB")
    if jnp.issubdtype(x.dtype, jnp.integer):
        x = x.astype(jnp.float32) / 255.
    parts = [x[..., rows, cols, :].mean((-3, -2))
             for rows in (slice(0, 31), slice(31, 63))
             for cols in (slice(0, 31), slice(31, 63))]
    return jnp.concatenate(parts, -1)


def pack_memory(journal, episode_ids, steps, capacity=256, num_actions=17, max_unique=4096):
    """Build a shared descriptor table and causal per-decision ID selections.

    Episode IDs and steps are host provenance only. The model sees descriptors,
    local table indices, and validity. The same event is encoded once per call.
    Future selected events fail in journal.view rather than being masked later.
    """
    episodes, steps = np.asarray(episode_ids), np.asarray(steps)
    if episodes.ndim != 2 or steps.shape != episodes.shape or not np.issubdtype(steps.dtype, np.integer):
        raise ValueError("episode and integer step arrays must share (batch,time) shape")
    if not 1 <= capacity <= 256 or not 1 <= max_unique <= 4096:
        raise ValueError("capacity or unique event cap exceeds the bounded adapter")
    indices = np.zeros(episodes.shape + (capacity,), np.int32)
    valid = np.zeros_like(indices, bool)
    unique, table = {}, []
    for index in np.ndindex(episodes.shape):
        records = journal.view(str(episodes[index]), int(steps[index]))
        if len(records) > capacity:
            raise ValueError("journal bank exceeds the declared reader capacity")
        for slot, record in enumerate(records):
            if record.episode_id != str(episodes[index]) or record.end_step > int(steps[index]):
                raise ValueError("a replay read includes another life or a future event")
            if record.event_id not in unique:
                if len(table) >= max_unique:
                    raise MemoryError("unique event descriptor table exceeds its fixed cap; chunk the learner")
                unique[record.event_id] = len(table)
                table.append(event_descriptor(record, num_actions))
            indices[index + (slot,)] = unique[record.event_id]
            valid[index + (slot,)] = True
    features = np.stack(table) if table else np.zeros((1, descriptor_dim(num_actions)), np.float32)
    return dict(features=features, indices=indices, valid=valid)


def load_backbone(source, *, num_actions=17, rngs):
    """Load the official policy; the caller must use a clean worker process."""
    root = Path(source).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != ITC_PIN:
        raise ValueError("ITC source revision differs from the inspected pin")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "crafter_and_craftax"]).returncode:
        raise ValueError("the pinned ITC source has local modifications")
    project = root / "crafter_and_craftax"
    for name in ("configs", "nets", "nets.agent", "nets.rnn", "nets.actor_critic"):
        module = sys.modules.get(name)
        origin = getattr(module, "__file__", None)
        if origin is not None and not Path(origin).resolve().is_relative_to(project):
            raise RuntimeError(f"module {name} was already loaded from a different source")
        if module is not None and any(not Path(path).resolve().is_relative_to(project)
                                      for path in getattr(module, "__path__", ())):
            raise RuntimeError(f"package {name} was already loaded from a different source")
    sys.dont_write_bytecode = True
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    agent_class = importlib.import_module("nets.agent").Agent
    return agent_class(num_actions=num_actions, rngs=rngs)


class ITCMantleAgent(nnx.Module):
    """B1/B2/B3 policy adapter; a None bank is an explicit empty read.

    Both collection and PPO replay call forward. Memory never modifies GRU carry
    in this first residual design. Imagination must explicitly bind its factual
    starting bank; a missing bank is not claimed as episodic imagination.
    """
    def __init__(self, backbone, event_input_dim=None, mode="attention", context_dim=256,
                 num_actions=17, dim=128, *, rngs):
        self.backbone = backbone
        self.context_dim, self.num_actions = context_dim, num_actions
        self.event_input_dim = descriptor_dim(num_actions) if event_input_dim is None else event_input_dim
        self.branch = MantleBranch(context_dim, self.event_input_dim, num_actions, mode, dim, rngs=rngs)

    @property
    def rnn(self):
        return self.backbone.rnn

    def _features(self, obs, reset, prev_state):
        batch, time = obs.shape[:2]
        if obs.shape[-3:] != (63, 63, 3) or reset.shape != (batch, time):
            raise ValueError("ITC adapter requires RGB sequences and matching reset masks")
        z = nnx.relu(self.backbone.encoder(obs.reshape(batch * time, 63, 63, 3)))
        z = z.reshape(batch, time, -1)
        recurrent_input = nnx.relu(self.backbone.linear(self.backbone.norm(z)))
        next_state, y = self.backbone.rnn(prev_state, recurrent_input, reset)
        y = nnx.relu(y)
        return jnp.concatenate([z, y], -1), y, next_state

    def forward(self, obs, reset, prev_state, memory=None):
        state, contexts, next_state = self._features(obs, reset, prev_state)
        base_pi, base_value = self.backbone.actor_critic(state)
        batch, time = reset.shape
        if memory is None:
            memory = dict(features=jnp.zeros((1, self.event_input_dim)),
                          indices=jnp.zeros((batch, time, 1), jnp.int32),
                          valid=jnp.zeros((batch, time, 1), bool))
        indices, valid = memory["indices"], memory["valid"]
        if (indices.shape != valid.shape or indices.shape[:2] != (batch, time)
                or not 1 <= indices.shape[-1] <= 256 or valid.dtype != jnp.bool_):
            raise ValueError("causal bank indices and validity must match batch/time")
        keys, values, p = self.branch.encode_events(memory["features"])
        if not jnp.issubdtype(indices.dtype, jnp.integer):
            raise ValueError("memory indices must be integers")
        in_range = (indices >= 0) & (indices < memory["features"].shape[0])
        if not isinstance(indices, jax.core.Tracer) and not bool(np.asarray(in_range).all()):
            raise ValueError("memory index lies outside the unique event table")
        invalid = (~in_range).any(-1)
        # Transformed callers cannot raise a Python data-dependent exception.
        # Do not let gather silently wrap or clamp a corrupt replay index.
        indices = jnp.clip(indices, 0, memory["features"].shape[0] - 1)
        valid = valid & in_range
        bank_size = indices.shape[-1]
        flat_indices = indices.reshape(-1, bank_size)
        flat_valid = valid.reshape(-1, bank_size)

        def read_one(branch, context, row, mask):
            return branch.read_encoded(context, keys[row], values[row], p[row], mask)

        output = nnx.vmap(read_one, in_axes=(None, 0, 0, 0))(
            self.branch, contexts.reshape(-1, self.context_dim), flat_indices, flat_valid)
        auxiliary = jax.tree.map(lambda x: x.reshape((batch, time) + x.shape[1:]), output)
        logits = base_pi.logits + auxiliary["delta_logits"]
        value = base_value + auxiliary["delta_value"]
        auxiliary["invalid_memory_index"] = invalid
        logits = jnp.where(invalid[..., None], jnp.nan, logits)
        value = jnp.where(invalid, jnp.nan, value)
        return logits, value, next_state, auxiliary

    def __call__(self, obs, reset, prev_state, memory=None):
        import distrax
        logits, value, next_state, _ = self.forward(obs, reset, prev_state, memory)
        return distrax.Categorical(logits=logits), value, next_state

    def loss(self, obs, reset, prev_state, action, old_pi_log_prob, adv, tgt,
             memory=None, forecast_targets=None, forecast_mask=None, forecast_coef=0.1):
        logits, value, _, auxiliary = self.forward(obs, reset, prev_state, memory)
        log_probs = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(log_probs, action[..., None], -1)[..., 0]
        ratio = jnp.exp(logp - old_pi_log_prob)
        config = self.backbone.actor_critic
        policy = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - config.eps, 1 + config.eps) * adv).mean()
        value_loss = jnp.square(value - tgt).mean()
        entropy_loss = (jnp.exp(log_probs) * log_probs).sum(-1).mean()
        predictive = jnp.float32(0.)
        if (forecast_targets is None) != (forecast_mask is None):
            raise ValueError("forecast targets and masks must be supplied together")
        if forecast_targets is not None:
            predictive = (forecast_loss(auxiliary["prior_forecast"], forecast_targets, forecast_mask)
                          + forecast_loss(auxiliary["memory_forecast"], forecast_targets, forecast_mask))
        total = policy + config.td_loss_coef * value_loss + config.ent_loss_coef * entropy_loss + forecast_coef * predictive
        return total, dict(policy_loss=policy, value_loss=value_loss, ent_loss=entropy_loss,
                           predictive_loss=predictive, advantage=adv, target=tgt)

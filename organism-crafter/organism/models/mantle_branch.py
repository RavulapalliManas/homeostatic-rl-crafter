"""Shared NNX event, prediction, and policy branches for the Mantle comparison.

This module consumes permitted event descriptors; it never reads simulator state
or writes an archive. Encode unique events once, then gather causal banks by ID.
Versions and cache invalidation belong to the integrating collector and learner.

Maximum encoded bank: 256 * (128 + 128 + 4) * 4 = 266240 bytes.
Forecast targets use at most 4096 * 3 * 130 * 5 = 7987200 bytes
for float32 targets and boolean masks, before temporary horizon indices and AD.
All calls describe one decision; batching belongs to the external NNX transform.
Ordinary attention has additional parameters; no parameter-parity claim is made.
"""
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from organism.models import mantle_reader as mr

HORIZONS = (4, 16, 64)


class MLP(nnx.Module):
    def __init__(self, n_input, n_output, *, width=128, rngs):
        self.hidden = nnx.Linear(n_input, width, rngs=rngs)
        self.output = nnx.Linear(width, n_output, rngs=rngs)

    def __call__(self, x):
        return self.output(jnp.tanh(self.hidden(x)))


class EventEncoder(nnx.Module):
    """Shared learned features from observed descriptors, with padding masked first."""
    def __init__(self, n_input, dim=128, *, rngs):
        self.n_input, self.dim = n_input, dim
        self.hidden = nnx.Linear(n_input, 128, rngs=rngs)
        self.keys = nnx.Linear(128, dim, rngs=rngs)
        self.values = nnx.Linear(128, dim, rngs=rngs)
        self.couplings = nnx.Linear(128, 4, rngs=rngs)

    def __call__(self, features, valid=None):
        if features.ndim != 2 or features.shape[-1] != self.n_input or not 1 <= features.shape[0] <= 4096:
            raise ValueError("event descriptors must have shape (1..4096, event_input_dim); chunk larger tables")
        if valid is None:
            valid = jnp.ones(features.shape[0], bool)
        if valid.shape != (features.shape[0],) or valid.dtype != jnp.bool_:
            raise ValueError("event validity must be a matching boolean vector")
        safe = jnp.where(valid[:, None], features, 0.)
        hidden = jnp.tanh(self.hidden(safe))
        outputs = (self.keys(hidden), self.values(hidden), self.couplings(hidden))
        return tuple(mr.normalize(jnp.where(valid[:, None], x, 0.)) for x in outputs)


class IterativeAttention(nnx.Module):
    """Three content reads with learned additive scores and shared feedback.

    The same state, forecast, keys, event couplings and values are available to
    this reader and to the controlled readers. Only weighted values leave it.
    """
    def __init__(self, n_context, n_forecast, dim=128, *, rngs):
        self.dim = dim
        self.key_score = nnx.Linear(dim, dim, rngs=rngs)
        self.query_score = nnx.Linear(dim, dim, rngs=rngs)
        self.event_score = nnx.Linear(4, dim, rngs=rngs)
        self.score = nnx.Linear(dim, 1, use_bias=False, rngs=rngs)
        self.refine = MLP(n_context + n_forecast + 2 * dim, dim, rngs=rngs)

    def __call__(self, query, keys, values, couplings, valid, context, forecast):
        query, keys, values, couplings, valid = mr._prepare(query, keys, values, couplings, valid)
        projected = self.key_score(keys) + self.event_score(couplings)
        z, previous = query, jnp.zeros(self.dim, dtype=values.dtype)
        states, reads, weights = [z], [], []
        for _ in range(mr.READS):
            scores = self.score(jnp.tanh(projected + self.query_score(z)))[..., 0]
            logits = jnp.where(valid, scores, -jnp.inf)
            logits = jnp.where(valid.any(), logits, jnp.zeros_like(logits))
            a = jnp.where(valid, jax.nn.softmax(logits), 0.)
            previous = a @ jnp.where(valid[:, None], values, 0.)
            z = mr.normalize(z + self.refine(jnp.concatenate([context, forecast, z, previous])))
            states.append(z)
            reads.append(previous)
            weights.append(a)
        return previous, dict(states=jnp.stack(states), reads=jnp.stack(reads), weights=jnp.stack(weights))


class MantleBranch(nnx.Module):
    """B1/B2/B3 package with common prediction heads and initially zero residuals.

    target_dim includes observed features, a reward sum, and continuation last.
    Actor/value output projections start at zero; their sigmoid gate starts at
    one half. Initial policy gradients reach projections, not gate or reader.
    The nonzero memory-forecast head supplies an auxiliary path to the reader.
    """
    def __init__(self, context_dim=256, event_input_dim=64, num_actions=17, mode="dynamic", dim=128,
                 target_dim=14, *, rngs):
        if mode not in ("attention", "static", "dynamic"):
            raise ValueError("mode must be attention, static, or dynamic")
        if not (1 <= context_dim <= 1024 and 1 <= event_input_dim <= 4096 and 4 <= dim <= 128
                and 3 <= target_dim <= 130 and 1 <= num_actions <= 64):
            raise ValueError("invalid bounded branch dimensions")
        self.context_dim, self.event_input_dim, self.num_actions = context_dim, event_input_dim, num_actions
        self.dim, self.target_dim, self.mode = dim, target_dim, mode
        self.event_encoder = EventEncoder(event_input_dim, dim, rngs=rngs)
        self.prior = MLP(context_dim, len(HORIZONS) * target_dim, rngs=rngs)
        self.query = MLP(context_dim + len(HORIZONS) * target_dim, dim, rngs=rngs)
        self.memory_prediction = MLP(context_dim + dim, len(HORIZONS) * target_dim, rngs=rngs)
        zeros = jax.nn.initializers.zeros
        self.gate = nnx.Linear(context_dim, 1, kernel_init=zeros, bias_init=zeros, rngs=rngs)
        self.actor_projection = nnx.Linear(dim, num_actions, use_bias=False, kernel_init=zeros, rngs=rngs)
        self.value_projection = nnx.Linear(dim, 1, use_bias=False, kernel_init=zeros, rngs=rngs)
        # Draw common parameters before mode-specific parameters for matched starts.
        if mode == "attention":
            self.reader = IterativeAttention(context_dim, len(HORIZONS) * target_dim, dim, rngs=rngs)
        else:
            self.reader = mr.MantleReader(context_dim, len(HORIZONS) * target_dim, dim, dim, mode=mode, rngs=rngs)

    def encode_events(self, event_features, valid=None):
        """Encode unique observed events before gathering a decision's bank."""
        return self.event_encoder(event_features, valid)

    def read_encoded(self, context, keys, values, couplings, valid):
        if context.shape != (self.context_dim,):
            raise ValueError("context must be one recurrent-state vector")
        if keys.shape[-1] != self.dim or values.shape[-1] != self.dim:
            raise ValueError("encoded keys and values must match branch dimensions")
        prior = self.prior(context).reshape(len(HORIZONS), self.target_dim)
        forecast = prior.reshape(-1)
        query = mr.normalize(self.query(jnp.concatenate([context, forecast])))
        read, diagnostics = self.reader(query, keys, values, couplings, valid, context, forecast)
        memory = self.memory_prediction(jnp.concatenate([context, read])).reshape(len(HORIZONS), self.target_dim)
        gate = jax.nn.sigmoid(self.gate(context)[0])
        return dict(delta_logits=gate * self.actor_projection(read),
                    delta_value=gate * self.value_projection(read)[0], prior_forecast=prior,
                    memory_forecast=memory, read=read, diagnostics=dict(diagnostics, gate=gate))

    def __call__(self, context, event_features, valid):
        keys, values, couplings = self.encode_events(event_features, valid)
        return self.read_encoded(context, keys, values, couplings, valid)


def make_forecast_targets(observables, rewards, done, horizons=HORIZONS):
    """Make offline targets; none of these future arrays are online reader inputs.

    At index t, reward[t] and done[t] describe transition t -> t+1. Targets
    contain frame features at t+H, undiscounted reward through H transitions,
    and continuation at t+H. A boundary makes continuation known zero; include
    its reward and absorb subsequent reward as zero. Never target reset frames.
    Unknown tails stay masked. Actual terminal versus truncation distinctions
    remain the collector's responsibility; done marks either life boundary.
    """
    if observables.ndim != 2 or not 1 <= observables.shape[0] <= 4096 or not 1 <= observables.shape[1] <= 128:
        raise ValueError("observables must have shape (1..4096, 1..128)")
    time, features = observables.shape
    if rewards.shape != (time,) or done.shape != (time,) or done.dtype != jnp.bool_:
        raise ValueError("rewards and boolean done must match observation times")
    if len(horizons) != 3 or any(type(h) is not int or not 1 <= h <= 64 for h in horizons):
        raise ValueError("three integer horizons within 1..64 are required")
    starts = jnp.arange(time)
    targets, masks = [], []
    for horizon in horizons:
        indices = starts[:, None] + jnp.arange(horizon)[None]
        available = indices < time
        indices = jnp.minimum(indices, time - 1)
        boundaries = available & done[indices]
        earlier_boundaries = jnp.cumsum(boundaries, axis=-1) - boundaries
        reward_mask = available & (earlier_boundaries == 0)
        reward_sum = jnp.where(reward_mask, rewards[indices], 0.).sum(-1)
        dead = boundaries.any(-1)
        known = (starts + horizon <= time) | dead
        observable_mask = (starts + horizon < time) & ~dead
        future = observables[jnp.minimum(starts + horizon, time - 1)]
        future = jnp.where(observable_mask[:, None], future, 0.)
        target = jnp.concatenate([future, jnp.where(known, reward_sum, 0.)[:, None],
                                  jnp.where(known, ~dead, False)[:, None]], -1)
        mask = jnp.concatenate([jnp.broadcast_to(observable_mask[:, None], (time, features)),
                                jnp.stack([known, known], -1)], -1)
        targets.append(target)
        masks.append(mask)
    return jnp.stack(targets, 1), jnp.stack(masks, 1)


def forecast_loss(predictions, targets, mask):
    """Per-valid-channel mean: squared error plus continuation BCE from logits."""
    if predictions.shape != targets.shape or mask.shape != targets.shape or predictions.shape[-1] < 3:
        raise ValueError("forecast arrays must share shapes with at least three channels")
    if mask.dtype != jnp.bool_:
        raise ValueError("forecast mask must be boolean")
    safe_prediction = jnp.where(mask, predictions, 0.)
    safe_target = jax.lax.stop_gradient(jnp.where(mask, targets, 0.))
    regression = jnp.square(safe_prediction[..., :-1] - safe_target[..., :-1])
    continuation = optax.sigmoid_binary_cross_entropy(safe_prediction[..., -1], safe_target[..., -1])
    loss = jnp.concatenate([regression, continuation[..., None]], -1)
    return jnp.where(mask, loss, 0.).sum() / jnp.maximum(mask.sum(), 1)

"""Mantle's bounded metric-and-event-bias reader, independent of old readers.

This module implements the specified partial-energy update. It does not supply
an event writer, forecast predictor, actor/critic adapter, or training pipeline.
Pure energy functions assume bounded q, keys and p; the public reader projects
them into the unit ball. Controls are four numbers in [-1,1]. The NNX controller
enforces this bound with tanh. Values are payloads, not energy coupling vectors.

Maximum bank arrays: 256 x (128 + 128 + 4) x 4 = 266240 bytes.
Sixteen reads retain at most 16 x (256 + 128 + 128 + 4) x 4 = 33024
trace bytes, plus 128 x 4 bytes for the initial state and scalar diagnostics.
No dimension-by-dimension metric matrix is materialized in the reader.
Controller parameters use 4 x ((context + forecast + dim + value_dim + 1)
x 128 + 129 x 4) bytes. These bounds exclude caller banks and training AD state.

NNX API: https://flax.readthedocs.io/en/latest/nnx_basics.html.
The blueprint supplies the energy family; this implementation claims no novelty.
"""
import jax
import jax.numpy as jnp
from flax import nnx

ALPHA, BETA, ETA, READS, N_CONTROLS = 0.5, 4.0, 0.25, 3, 4


def normalize(x):
    """Project the last axis into the unit ball; zero has finite derivatives."""
    return x / jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1.0))


def metric_apply(x, control, basis=None, alpha=ALPHA):
    """Apply I + alpha U diag(control) U.T without forming a dense metric.

    The optional basis must have four orthonormal columns. By default U is
    the first four coordinate columns; learned input encoders can orient keys.
    """
    basis = jnp.eye(x.shape[-1], N_CONTROLS, dtype=x.dtype) if basis is None else basis
    return x + alpha * (((x @ basis) * control) @ basis.T)


def _logits(z, keys, event_features, valid, control, basis, beta, alpha):
    keys = jnp.where(valid[:, None], keys, 0.0)
    events = jnp.where(valid[:, None], event_features, 0.0)
    scores = keys @ metric_apply(z, control, basis, alpha) + events @ control
    masked = jnp.where(valid, beta * scores, -jnp.inf)
    return jnp.where(valid.any(), masked, jnp.zeros_like(masked))


def weights(z, keys, event_features, valid, control, *, basis=None, beta=BETA, alpha=ALPHA):
    logits = _logits(z, keys, event_features, valid, control, basis, beta, alpha)
    return jnp.where(valid, jax.nn.softmax(logits), 0.0)


def energy(z, query, keys, event_features, valid, control, *, basis=None, beta=BETA, alpha=ALPHA):
    logits = _logits(z, keys, event_features, valid, control, basis, beta, alpha)
    memory = jnp.where(valid.any(), jax.nn.logsumexp(logits) / beta, 0.0)
    return 0.5 * jnp.sum((z - query) ** 2) - memory


def gradient(z, query, keys, event_features, valid, control, *, basis=None, beta=BETA, alpha=ALPHA):
    """Partial z gradient at frozen control, never the total derivative via u(z)."""
    a = weights(z, keys, event_features, valid, control, basis=basis, beta=beta, alpha=alpha)
    mean_key = a @ jnp.where(valid[:, None], keys, 0.0)
    return z - query - metric_apply(mean_key, control, basis, alpha)


def step(z, query, keys, values, event_features, valid, control, *, basis=None, eta=ETA,
         beta=BETA, alpha=ALPHA):
    """Read at z_s, then take the analytic frozen-control Euler update."""
    a = weights(z, keys, event_features, valid, control, basis=basis, beta=beta, alpha=alpha)
    mean_key = a @ jnp.where(valid[:, None], keys, 0.0)
    read = a @ jnp.where(valid[:, None], values, 0.0)
    # Keep control differentiable for learning while excluding du/dz from the
    # physical partial derivative used to DEFINE this update.
    next_z = (1.0 - eta) * z + eta * (query + metric_apply(mean_key, control, basis, alpha))
    args = (query, keys, event_features, valid, control)
    before = energy(z, *args, basis=basis, beta=beta, alpha=alpha)
    after = energy(next_z, *args, basis=basis, beta=beta, alpha=alpha)
    return next_z, read, dict(weights=a, control=control, energy_before=before, energy_after=after,
                              state_norm=jnp.linalg.norm(next_z), read_norm=jnp.linalg.norm(read))


def _prepare(query, keys, values, event_features, valid):
    if query.ndim != 1 or not 4 <= query.shape[0] <= 128:
        raise ValueError("query must have 4..128 dimensions")
    if keys.ndim != 2 or not 1 <= keys.shape[0] <= 256 or keys.shape[1] != query.shape[0]:
        raise ValueError("keys must have 1..256 slots and match query dimensions")
    if values.ndim != 2 or values.shape[0] != keys.shape[0] or not 1 <= values.shape[1] <= 128:
        raise ValueError("values must match slots and have 1..128 payload dimensions")
    if event_features.shape != (keys.shape[0], 4) or valid.shape != (keys.shape[0],):
        raise ValueError("event features need four channels and valid must match slots")
    if valid.dtype != jnp.bool_:
        raise ValueError("valid must be a boolean mask")
    # Padding is not an observation. Mask it before normalization so unused
    # nonfinite slots cannot poison backward derivatives through a masked read.
    keys = jnp.where(valid[:, None], keys, 0.0)
    event_features = jnp.where(valid[:, None], event_features, 0.0)
    return normalize(query), normalize(keys), values, normalize(event_features), valid


def read_schedule(query, keys, values, event_features, valid, controls, *, eta=ETA):
    """Evaluate 1..16 supplied bounded controls with a fixed bank.

    Return the last pre-update weighted payload and traces. states contains z_0
    through z_L. weights, reads and controls contain L rows. Pure callers must
    supply finite arrays and controls in [-1,1]; the NNX wrapper enforces bounds.
    """
    query, keys, values, event_features, valid = _prepare(query, keys, values, event_features, valid)
    if controls.ndim != 2 or controls.shape[1] != 4 or not 1 <= controls.shape[0] <= 16:
        raise ValueError("controls must have shape (1..16,4)")
    if not 0 < eta <= 1:
        raise ValueError("eta must be in (0,1]")
    def one(z, u):
        next_z, read, diagnostic = step(z, query, keys, values, event_features, valid, u, eta=eta)
        return next_z, dict(diagnostic, state=next_z, read=read)
    _, trace = jax.lax.scan(one, query, controls)
    trace["states"] = jnp.concatenate([query[None], trace.pop("state")], axis=0)
    trace["controls"] = trace.pop("control")
    trace["reads"] = trace.pop("read")
    return trace["reads"][-1], trace


class MantleReader(nnx.Module):
    """Shared controller with three static or feedback-controlled reads.

    Input encoders supply the query, keys, values and observed event features.
    This wrapper learns only the bounded controller. It creates no bank writes.
    """
    def __init__(self, n_context, n_forecast, dim=128, value_dim=128, controls=4,
                 mode="dynamic", *, rngs):
        if not (4 <= dim <= 128 and 1 <= value_dim <= 128 and controls == 4):
            raise ValueError("dim must be 4..128, value_dim 1..128, controls exactly four")
        if mode not in ("static", "dynamic") or min(n_context, n_forecast) < 0:
            raise ValueError("mode must be static/dynamic; context dimensions nonnegative")
        self.n_context, self.n_forecast, self.dim, self.value_dim = n_context, n_forecast, dim, value_dim
        self.mode = mode
        self.control_hidden = nnx.Linear(n_context + n_forecast + dim + value_dim, 128, rngs=rngs)
        self.control_out = nnx.Linear(128, 4, kernel_init=jax.nn.initializers.zeros,
                                      bias_init=jax.nn.initializers.zeros, rngs=rngs)

    def control(self, context, forecast, z, previous_read):
        features = jnp.concatenate([context, forecast, z, previous_read])
        return jnp.tanh(self.control_out(jnp.tanh(self.control_hidden(features))))

    def __call__(self, query, keys, values, event_features, valid, context, forecast):
        if (query.shape != (self.dim,) or values.shape[-1] != self.value_dim
                or context.shape != (self.n_context,) or forecast.shape != (self.n_forecast,)):
            raise ValueError("reader input dimensions do not match its constructor")
        query, keys, values, event_features, valid = _prepare(query, keys, values, event_features, valid)
        z, previous_read = query, jnp.zeros(self.value_dim, dtype=values.dtype)
        initial = self.control(context, forecast, z, previous_read)
        states, reads, diagnostics = [z], [], []
        for _ in range(READS):
            u = self.control(context, forecast, z, previous_read) if self.mode == "dynamic" else initial
            z, previous_read, diag = step(z, query, keys, values, event_features, valid, u)
            states.append(z)
            reads.append(previous_read)
            diagnostics.append(diag)
        trace = jax.tree.map(lambda *xs: jnp.stack(xs), *diagnostics)
        trace.update(states=jnp.stack(states), reads=jnp.stack(reads), controls=trace.pop("control"))
        return previous_read, trace

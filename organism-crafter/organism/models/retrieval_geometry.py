"""Local control sensitivity for frozen-bank, finite-step retrieval.

This instrument measures a target-versus-competitor overlap margin. It does not
prove basin membership, global controllability, or a successful finite control.
Controls may be constant or scheduled; the linear approximation is local to
zero controls. Inputs are validated outside jit, then evaluated in float32.

Peak arrays scale as N x steps x (slots + dimension) x 4 bytes, plus the bank;
control batches are capped at 4096, slots and dimensions at 64, steps at 16.
The derivative uses https://docs.jax.dev/en/latest/_autosummary/jax.value_and_grad.html.
"""
import jax
import jax.numpy as jnp
import numpy as np

from organism.models import attractor_memory as am


def _validate(bank, valid, query, target_index, steps, eta, tether):
    bank, valid, query = np.asarray(bank), np.asarray(valid), np.asarray(query)
    if bank.ndim != 2 or not (1 <= bank.shape[0] <= 64 and 2 <= bank.shape[1] <= 64):
        raise ValueError("bank requires 1..64 slots and 2..64 dimensions")
    if valid.shape != (len(bank),) or valid.dtype != np.dtype(bool) or query.shape != bank.shape[1:]:
        raise ValueError("valid must be a boolean slot mask; query must match bank dimensions")
    if not np.isfinite(bank).all() or not np.isfinite(query).all():
        raise ValueError("bank and query must be finite")
    if not isinstance(target_index, (int, np.integer)) or not 0 <= target_index < len(bank) or not valid[target_index]:
        raise ValueError("target_index must name a valid memory")
    if valid.sum() < 2:
        raise ValueError("a valid competing memory is required")
    if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= 16:
        raise ValueError("steps must be an integer in [1,16]")
    if not (np.isfinite(eta) and 0 < eta <= 0.25 and np.isfinite(tether) and 0 <= tether <= 1):
        raise ValueError("eta must be in (0,.25] and tether in [0,1]")
    return jnp.asarray(bank, jnp.float32), jnp.asarray(valid), jnp.asarray(query, jnp.float32)


def _state(bank, valid, query, control, steps, eta, tether):
    beta = 8.0 + 6.0 * jnp.tanh(control[0])
    field = jnp.zeros_like(query).at[:2].set(0.25 * jnp.tanh(control[1:]))
    return am.retrieve(bank, valid, query, beta, field, steps=steps, eta=eta, tether=tether)


def _competitor(bank, valid, neutral_state, target_index):
    mask = valid.at[target_index].set(False)
    return int(jnp.argmax(jnp.where(mask, bank @ neutral_state, -jnp.inf)))


def linearized_control_distance(margin, gradient):
    """Minimum Euclidean control norm to reach zero in the local affine model.

    An already nonnegative margin needs zero control. A negative margin with
    zero gradient returns infinity; higher-order effects remain unassessed.
    """
    norm = jnp.linalg.norm(gradient)
    distance = -margin / jnp.where(norm > 0, norm, 1.0)
    return jnp.where(margin >= 0, 0.0, jnp.where(norm > 0, distance, jnp.inf))


def local_accessibility(bank, valid, query, target_index, *, steps=4, eta=0.25, tether=0.25):
    """Measure a frozen pair's neutral margin and derivative in three controls."""
    bank, valid, query = _validate(bank, valid, query, target_index, steps, eta, tether)
    zero = jnp.zeros(3)
    neutral, diagnostics = _state(bank, valid, query, zero, steps, eta, tether)
    competitor = _competitor(bank, valid, neutral, target_index)
    direction = bank[target_index] - bank[competitor]

    def margin(control):
        x, _ = _state(bank, valid, query, control, steps, eta, tether)
        return direction @ x

    value, gradient = jax.value_and_grad(margin)(zero)
    scores = bank @ neutral
    target_score = scores[target_index]
    ahead = (scores > target_score) | ((scores == target_score) & (jnp.arange(len(bank)) < target_index))
    return dict(neutral_margin=value, control_gradient=gradient, gradient_norm=jnp.linalg.norm(gradient),
                field_gradient_norm=jnp.linalg.norm(gradient[1:]),
                linearized_control_norm=linearized_control_distance(value, gradient),
                competitor_index=competitor, target_rank=1 + jnp.sum(valid & ahead),
                neutral_state=neutral, candidate_address=diagnostics["candidate_address"],
                n_valid=jnp.sum(valid), target_norm=jnp.linalg.norm(bank[target_index]),
                competitor_norm=jnp.linalg.norm(bank[competitor]), query_norm=jnp.linalg.norm(query))


def evaluate_controls(bank, valid, query, target_index, controls, *, competitor_index=None,
                      steps=4, eta=0.25, tether=0.25):
    """Evaluate controls against one fixed pair; never reselect the competitor.

    If omitted, competitor_index is selected at neutral control exactly as in
    local_accessibility. Controls must have shape (N,3), with 1 <= N <= 4096.
    """
    bank, valid, query = _validate(bank, valid, query, target_index, steps, eta, tether)
    controls = np.asarray(controls)
    if controls.ndim != 2 or controls.shape[1] != 3 or not 1 <= len(controls) <= 4096 or not np.isfinite(controls).all():
        raise ValueError("controls must be a finite (N,3) array with 1..4096 rows")
    if competitor_index is None:
        neutral, _ = _state(bank, valid, query, jnp.zeros(3), steps, eta, tether)
        competitor_index = _competitor(bank, valid, neutral, target_index)
    if (not isinstance(competitor_index, (int, np.integer)) or not 0 <= competitor_index < len(bank)
            or not bool(valid[competitor_index]) or competitor_index == target_index):
        raise ValueError("competitor_index must name a different valid memory")
    states, diagnostics = jax.vmap(lambda u: _state(bank, valid, query, u, steps, eta, tether))(
        jnp.asarray(controls, jnp.float32))
    margins = states @ (bank[target_index] - bank[competitor_index])
    return dict(margins=margins, states=states, competitor_index=competitor_index,
                candidate_addresses=diagnostics["candidate_address"],
                gradient_residuals=diagnostics["final_gradient_residual"])


def schedule_gains(jacobian):
    """Local margin gains under equal TOTAL squared raw-control budgets."""
    scheduled = jnp.linalg.norm(jacobian)
    constant = jnp.linalg.norm(jnp.sum(jacobian, axis=0)) / jnp.sqrt(jacobian.shape[0])
    return dict(scheduled_gain_per_unit_control_norm=scheduled, constant_gain_per_unit_control_norm=constant,
                gain_difference=scheduled - constant)


def schedule_sensitivity(bank, valid, query, target_index, *, steps=4, eta=0.25, tether=0.25):
    """Local scheduled-control sensitivity, not a global control certificate."""
    bank, valid, query = _validate(bank, valid, query, target_index, steps, eta, tether)
    neutral, _ = _state(bank, valid, query, jnp.zeros(3), steps, eta, tether)
    competitor = _competitor(bank, valid, neutral, target_index)

    def margin(controls):
        betas = 8.0 + 6.0 * jnp.tanh(controls[:, 0])
        fields = jnp.zeros((steps, query.shape[0])).at[:, :2].set(0.25 * jnp.tanh(controls[:, 1:]))
        state, _ = am.retrieve(bank, valid, query, betas, fields, steps=steps, eta=eta, tether=tether)
        return (bank[target_index] - bank[competitor]) @ state

    value, gradient = jax.value_and_grad(margin)(jnp.zeros((steps, 3)))
    return dict(neutral_margin=value, control_gradient=gradient, competitor_index=competitor,
                **schedule_gains(gradient))

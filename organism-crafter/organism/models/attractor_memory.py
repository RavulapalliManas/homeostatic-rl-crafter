"""Finite-step modern Hopfield retrieval with externally controlled fields.

The stored bank stays fixed during retrieval. A field and inverse separation
scale can change between steps. Each diagnostic energy pair uses one frozen
control; energies from different controls are not a Lyapunov sequence.
No equilibrium, basin-convergence, or biological interpretation is assumed.

Working memory for an unbatched call is steps x (slots + dimension) x 4 bytes,
plus the supplied slots x dimension x 4 byte bank. There is no pairwise bank
matrix. The caller must supply positive beta, nonnegative tether and bounded
fields; eta <= 1/(1+tether) gives descent for each frozen-control step.
Source: Ramsauer et al., https://arxiv.org/abs/2008.02217v3, section 2.
"""
import jax
import jax.numpy as jnp


def _safe_logits(x, bank, valid, beta):
    bank = jnp.where(valid[:, None], bank, 0.0)
    logits = jnp.where(valid, beta * (bank @ x), -jnp.inf)
    # An all-masked softmax has undefined derivatives. Use a finite dummy
    # distribution internally, then mask its output to exact zero.
    return jnp.where(valid.any(), logits, jnp.zeros_like(logits))


def masked_weights(x, bank, valid, beta):
    """Weights on valid memories; an empty bank returns exact zeros."""
    return jnp.where(valid, jax.nn.softmax(_safe_logits(x, bank, valid, beta)), 0.0)


def energy(x, bank, valid, query, beta, field, tether=0.25):
    """Controlled energy; define an empty memory's energy as zero."""
    separation = jax.nn.logsumexp(_safe_logits(x, bank, valid, beta)) / beta
    value = (0.5 * jnp.sum(x * x) - separation
             + 0.5 * tether * jnp.sum((x - query) ** 2) - jnp.sum(field * x))
    return jnp.where(valid.any(), value, 0.0)


def energy_gradient(x, bank, valid, query, beta, field, tether=0.25):
    """Analytic state gradient, holding query, bank and controls fixed."""
    weights = masked_weights(x, bank, valid, beta)
    safe_bank = jnp.where(valid[:, None], bank, 0.0)
    grad = (1.0 + tether) * x - weights @ safe_bank - tether * query - field
    return jnp.where(valid.any(), grad, jnp.zeros_like(x))


def step(x, bank, valid, query, beta, field, *, eta=0.25, tether=0.25):
    """One Euler gradient step, with energies evaluated at identical controls."""
    grad = energy_gradient(x, bank, valid, query, beta, field, tether)
    next_x = jnp.where(valid.any(), x - eta * grad, jnp.zeros_like(x))
    residual = energy_gradient(next_x, bank, valid, query, beta, field, tether)
    diagnostics = dict(energy_before=energy(x, bank, valid, query, beta, field, tether),
                       energy_after=energy(next_x, bank, valid, query, beta, field, tether),
                       gradient_residual=jnp.linalg.norm(residual),
                       displacement=jnp.linalg.norm(next_x - x))
    return next_x, diagnostics


def retrieve(bank, valid, query, beta, field, *, steps=4, eta=0.25, tether=0.25):
    """Return continuous state and traces; controls may vary across steps.

    beta is scalar or (steps,); field is (dimension,) or (steps, dimension).
    candidate_address names the maximum-overlap supplied memory, not a proven
    attractor basin. It is -1 for an empty bank. First-maximum resolves ties.
    This core is unbatched; use jax.vmap for environments or training seeds.
    """
    if steps < 1:
        raise ValueError("retrieval requires at least one step")
    betas = jnp.broadcast_to(jnp.asarray(beta), (steps,))
    fields = jnp.broadcast_to(jnp.asarray(field), (steps, query.shape[-1]))

    def one(x, controls):
        b, f = controls
        return step(x, bank, valid, query, b, f, eta=eta, tether=tether)

    x, traces = jax.lax.scan(one, query, (betas, fields))
    weights = masked_weights(x, bank, valid, betas[-1])
    address = jnp.where(valid.any(), jnp.argmax(weights), -1)
    return x, dict(traces, weights=weights, candidate_address=address,
                   final_gradient_residual=traces["gradient_residual"][-1])


def two_state_probability(rate_ab, rate_ba, time, initial_b=0.0):
    """Exact finite-time B occupancy for a homogeneous two-state Markov chain.

    Inputs are nonnegative rates and time; initial_b is in [0,1]. Zero total
    rate leaves the initial probability unchanged. This is an analytical
    instrument, not an assertion that neural retrieval follows a Markov chain.
    """
    total = jnp.asarray(rate_ab) + jnp.asarray(rate_ba)
    stationary_b = rate_ab / jnp.where(total > 0, total, 1.0)
    return initial_b + (stationary_b - initial_b) * (-jnp.expm1(-total * time))

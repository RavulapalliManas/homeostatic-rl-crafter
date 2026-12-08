"""Drive, price, habituated achievement pay (SPEC_v3.md sections 4.1, 4.2, 4.4)."""
import jax
import jax.numpy as jnp

UNIT = 1.0 / 9.0  # one Crafter body unit, normalized


def drive(b, w, p=2.0, b_star=1.0):
    """D(b) = sum_k w_k (b*_k - b_k)^p. Body b = (health, food, drink, energy) in [0, 1]."""
    return jnp.sum(w * (b_star - b) ** p)


def price(value_fn, b, w, p, gamma_loc, zeta):
    """Value of one body unit per variable (section 4.2).

    value_fn: b -> V_loc (the caller closes over params, h, pos).
    Backward difference (value lost when one unit is spent); forward difference at zero.
    Blended with the myopic prior pi0 by zeta; clipped at 0; gradients stopped.
    """
    down = b >= UNIT - 1e-6
    E = jnp.diag(jnp.where(down, -UNIT, UNIT))
    V0 = value_fn(b)
    V1 = jax.vmap(lambda e: value_fn(b + e))(E)
    dV = jnp.where(down, V0 - V1, V1 - V0)
    D0 = drive(b, w, p)
    D1 = jax.vmap(lambda e: drive(b + e, w, p))(E)
    pi0 = jnp.where(down, D1 - D0, D0 - D1) / (1.0 - gamma_loc)
    pi = (1.0 - zeta) * pi0 + zeta * jax.lax.stop_gradient(dV)
    return jnp.maximum(pi, 0.0)


def zeta_update(zeta, snr, lo=1.0, hi=3.0):
    """Price warmup weight; ramps with price signal-to-noise and never decreases."""
    return jnp.maximum(zeta, jnp.clip((snr - lo) / (hi - lo), 0.0, 1.0))


def achievement_pay(n, F0=1.0, eps=0.2, rho=0.7):
    """Pay for an achievement whose previous occurrences this life number n (n = 0 is the first)."""
    return jnp.where(n == 0, F0, F0 * eps * (1.0 - rho) * rho ** jnp.maximum(n - 1, 0))

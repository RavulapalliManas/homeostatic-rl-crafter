"""Valence, arousal, discount (SPEC_v3.md section 6)."""
import jax
import jax.numpy as jnp


def modulation(D_prev, D_now, lam, surprise, spike, c):
    valence = D_prev - D_now
    arousal = jax.nn.sigmoid(c[0] * lam + c[1] * surprise + c[2] * spike)
    return valence, arousal


def discount(gamma0, valence, g_H=0.5):
    """The horizon 1/(1-gamma) shrinks by (1 + g_H * relu(-valence)), whatever gamma0 is."""
    return 1.0 - (1.0 - gamma0) * (1.0 + g_H * jax.nn.relu(-valence))

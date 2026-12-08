"""Leaky integrate-and-fire failure unit (SPEC_v3.md section 4.7)."""
import jax.numpy as jnp


def failure_step(u, f, refr, tau, thresh, refractory):
    """u decays with time constant tau and adds failure events f.
    A spike needs u >= thresh outside the refractory period; a spike resets u and starts the refractory count."""
    u = u * jnp.exp(-1.0 / tau) + f
    spike = (u >= thresh) & (refr == 0)
    u = jnp.where(spike, 0.0, u)
    refr = jnp.where(spike, refractory, jnp.maximum(refr - 1, 0))
    return u, spike, refr

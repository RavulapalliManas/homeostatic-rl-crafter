"""Stage 2 unit tests: yoked-lifespan machinery (SPEC_v3.md section 9.1 item 4)."""
import jax
import jax.numpy as jnp
import numpy as np

from organism.envs.craftax_wrappers import OrganismConfig, OrganismEnv
from organism.train.ppo_organism import LIFE_EDGES, sample_lifespans


def test_force_done_is_truncation_without_death_value():
    env = OrganismEnv(OrganismConfig())
    _, st = env.reset(jax.random.PRNGKey(0))
    _, st2, info = env.step(jax.random.PRNGKey(1), st, jnp.int32(0), 0.0, True)
    assert bool(info["done"]) and bool(info["timeout"]) and not bool(info["died"])
    assert float(info["death_term"]) == 0.0
    assert int(st2.env.timestep) == 0            # auto-reset to a new life


def test_sample_lifespans_matches_planted_distribution():
    edges = jnp.asarray(LIFE_EDGES)
    b = int(np.searchsorted(LIFE_EDGES, 150, side="right") - 1)   # bin holding 150 steps
    hist = np.zeros(64); hist[b] = 3; hist[b + 5] = 1
    cdf = jnp.asarray(np.cumsum(hist) / hist.sum())
    x = np.asarray(sample_lifespans(jax.random.PRNGKey(0), cdf, edges, 20000))
    # lifespans are integers: floor of a uniform draw inside the bin
    in_b = (x >= np.floor(LIFE_EDGES[b])) & (x <= LIFE_EDGES[b + 1])
    in_b5 = (x >= np.floor(LIFE_EDGES[b + 5])) & (x <= LIFE_EDGES[b + 6])
    assert abs(in_b.mean() - 0.75) < 0.02 and abs(in_b5.mean() - 0.25) < 0.02
    assert np.all(in_b | in_b5)

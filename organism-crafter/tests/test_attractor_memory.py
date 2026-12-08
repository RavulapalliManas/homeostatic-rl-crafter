"""Known-answer checks for the retrieval instrument; no optimizer updates."""
import jax
import jax.numpy as jnp
import numpy as np

from organism.models import attractor_memory as am


def test_analytic_gradient_matches_autodiff():
    bank = jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    valid = jnp.array([True, False, True])
    query, x, field = jnp.array([0.2, 0.1]), jnp.array([-0.3, 0.4]), jnp.array([0.1, -0.2])
    automatic = jax.grad(am.energy)(x, bank, valid, query, 3.0, field)
    analytic = am.energy_gradient(x, bank, valid, query, 3.0, field)
    np.testing.assert_allclose(analytic, automatic, rtol=2e-6, atol=2e-6)


def test_each_step_dissipates_its_frozen_control_energy():
    bank = jnp.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    valid = jnp.ones(3, bool)
    query = jnp.array([0.12, -0.4])
    # Controls vary: comparing energies across steps would be invalid.
    betas = jnp.linspace(1.0, 12.0, 32)
    fields = jnp.stack([jnp.linspace(-0.3, 0.3, 32), jnp.zeros(32)], -1)
    _, trace = am.retrieve(bank, valid, query, betas, fields, steps=32)
    assert np.all(np.asarray(trace["energy_after"] - trace["energy_before"]) <= 2e-6)


def test_symmetric_bank_and_signed_fields():
    bank = jnp.array([[-1.0], [1.0]])
    valid, query = jnp.ones(2, bool), jnp.zeros(1)
    symmetric, neutral = am.retrieve(bank, valid, query, 6.0, jnp.zeros(1), steps=64)
    positive, pos = am.retrieve(bank, valid, query, 6.0, jnp.array([0.2]), steps=64)
    negative, neg = am.retrieve(bank, valid, query, 6.0, jnp.array([-0.2]), steps=64)
    np.testing.assert_allclose(symmetric, 0.0, atol=1e-7)
    np.testing.assert_allclose(neutral["weights"], [0.5, 0.5], atol=1e-7)
    assert positive[0] > 0.9 and negative[0] < -0.9
    np.testing.assert_allclose(positive, -negative, atol=1e-6)
    assert int(pos["candidate_address"]) == 1
    assert int(neg["candidate_address"]) == 0
    assert float(pos["final_gradient_residual"]) < 1e-5


def test_invalid_slots_cannot_change_retrieval():
    query, field = jnp.array([0.2, 0.1]), jnp.zeros(2)
    bank = jnp.array([[1.0, 0.0], [1234.0, -4567.0]])
    valid = jnp.array([True, False])
    actual, trace = am.retrieve(bank, valid, query, 6.0, field)
    expected, _ = am.retrieve(bank[:1], valid[:1], query, 6.0, field)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_array_equal(trace["weights"], [1.0, 0.0])


def test_empty_bank_is_zero_with_finite_derivatives():
    bank = jnp.zeros((3, 2))
    valid = jnp.zeros(3, bool)
    query, field = jnp.array([0.3, -0.8]), jnp.array([0.4, 0.2])
    x, trace = am.retrieve(bank, valid, query, 4.0, field)
    np.testing.assert_array_equal(x, jnp.zeros(2))
    np.testing.assert_array_equal(trace["weights"], jnp.zeros(3))
    assert int(trace["candidate_address"]) == -1
    for value in jax.tree.leaves(trace):
        assert np.isfinite(np.asarray(value)).all()
    derivative = jax.grad(lambda q: am.retrieve(bank, valid, q, 4.0, field)[0].sum())(query)
    np.testing.assert_array_equal(derivative, jnp.zeros(2))


def test_bounded_state_for_unit_memories_queries_and_fields():
    bank = jnp.array([[1.0, 0.0], [0.0, -1.0]])
    query, field = jnp.array([0.6, 0.8]), jnp.array([0.3, 0.4])
    x, _ = am.retrieve(bank, jnp.ones(2, bool), query, 12.0, field, steps=128)
    # Euler step is a convex combination when eta*(1+tether) <= 1.
    bound = max(1.0, (1.0 + 0.25 + 0.5) / 1.25)
    assert np.linalg.norm(np.asarray(x)) <= bound + 1e-6


def test_controller_field_receives_finite_nonzero_gradient():
    bank, valid, query = jnp.array([[-1.0], [1.0]]), jnp.ones(2, bool), jnp.array([0.1])
    derivative = jax.grad(lambda f: am.retrieve(bank, valid, query, 6.0, f)[0].sum())(jnp.array([0.1]))
    assert np.isfinite(np.asarray(derivative)).all()
    assert abs(float(derivative[0])) > 1e-4


def test_two_state_finite_horizon_known_answers():
    np.testing.assert_allclose(am.two_state_probability(0.0, 0.0, 9.0, 0.3), 0.3, atol=1e-7)
    np.testing.assert_allclose(am.two_state_probability(2.0, 1.0, 0.0, 0.3), 0.3, atol=1e-7)
    np.testing.assert_allclose(am.two_state_probability(2.0, 1.0, 100.0), 2.0 / 3.0, atol=1e-7)
    np.testing.assert_allclose(am.two_state_probability(1.0, 1.0, 0.5), (1.0 - np.exp(-1.0)) / 2.0, atol=1e-7)
    # Faster symmetric switching improves access from A without changing pi_B.
    slow = am.two_state_probability(0.1, 0.1, 1.0)
    fast = am.two_state_probability(1.0, 1.0, 1.0)
    assert float(fast) > float(slow)

"""Known-answer physical-reader and NNX graph checks; no optimizer updates."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from organism.models import mantle_reader as mr


def bank():
    q = jnp.array([.2, .1, 0., 0.])
    keys = jnp.array([[1., 0., 0., 0.], [-1., 0., 0., 0.], [0., 1., 0., 0.]])
    values = jnp.array([[1., 0.], [0., 1.], [-1., -.5]])
    p = jnp.array([[.2, 0., .1, 0.], [-.1, .3, 0., 0.], [0., -.1, .2, 0.]])
    return q, keys, values, p, jnp.ones(3, bool)


def test_partial_gradient_matches_frozen_control_autodiff():
    q, keys, _, p, valid = bank()
    z, u = jnp.array([-.1, .3, .2, 0.]), jnp.array([.3, -.2, .1, .4])
    actual = mr.gradient(z, q, keys, p, valid, u)
    expected = jax.grad(mr.energy)(z, q, keys, p, valid, u)
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_frozen_energy_decreases_at_each_step_and_sources_stay_fixed():
    args = bank()
    original = [np.asarray(x).copy() for x in args]
    controls = jnp.array([[.2, -.3, .1, .2], [-.1, .2, .4, 0.], [.1, 0., -.4, .3]])
    _, trace = mr.read_schedule(*args, controls)
    assert np.all(np.asarray(trace["energy_after"] - trace["energy_before"]) <= 2e-6)
    assert trace["states"].shape == (4, 4)
    for actual, expected in zip(args, original):
        np.testing.assert_array_equal(actual, expected)


def test_metric_has_orthonormal_basis_and_bounded_spd_spectrum():
    # Include dimensions outside the four controlled coordinates.
    basis, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(4), (8, 4)))
    np.testing.assert_allclose(basis.T @ basis, jnp.eye(4), atol=2e-6)
    metric = jax.vmap(lambda x: mr.metric_apply(x, jnp.array([-1., -.3, .7, 1.]), basis))(jnp.eye(8))
    eigenvalues = np.linalg.eigvalsh(np.asarray(metric))
    assert eigenvalues.min() >= .5 - 1e-6
    assert eigenvalues.max() <= 1.5 + 1e-6


def test_empty_read_and_zero_query_have_finite_backward():
    q, keys, values, p, _ = bank()
    valid, controls = jnp.zeros(3, bool), jnp.zeros((3, 4))
    read, trace = mr.read_schedule(jnp.zeros_like(q), keys, values, p, valid, controls)
    np.testing.assert_array_equal(read, jnp.zeros(2))
    for x in jax.tree.leaves(trace):
        assert np.isfinite(np.asarray(x)).all()
    derivative = jax.grad(lambda qq: mr.read_schedule(qq, keys, values, p, valid, controls)[0].sum())(jnp.zeros_like(q))
    assert np.isfinite(np.asarray(derivative)).all()
    nonempty = jax.grad(lambda qq: mr.read_schedule(qq, keys, values, p, ~valid, controls)[0].sum())(jnp.zeros_like(q))
    assert np.isfinite(np.asarray(nonempty)).all()


def test_gradient_through_control_is_preserved_without_total_energy_update():
    q, keys, values, p, valid = bank()
    derivative = jax.grad(lambda u: mr.step(q, q, keys, values, p, valid, jnp.tanh(u))[1][0])(jnp.zeros(4))
    assert np.linalg.norm(np.asarray(derivative)) > 1e-4
    assert np.isfinite(np.asarray(derivative)).all()
    raw = jnp.array([.1, -.2, .3, .1])
    u = jnp.tanh(raw + q)
    next_z, _, _ = mr.step(q, q, keys, values, p, valid, u)
    expected = q - mr.ETA * mr.gradient(q, q, keys, p, valid, u)
    np.testing.assert_allclose(next_z, expected, atol=1e-6)


def test_nnx_static_dynamic_initial_equivalence_and_feedback_changes_schedule():
    args, context, forecast = bank(), jnp.array([.4, -.1]), jnp.array([.2])
    static = mr.MantleReader(2, 1, dim=4, value_dim=2, mode="static", rngs=nnx.Rngs(7))
    dynamic = mr.MantleReader(2, 1, dim=4, value_dim=2, mode="dynamic", rngs=nnx.Rngs(7))
    a, at = static(*args, context, forecast)
    b, bt = dynamic(*args, context, forecast)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(at["controls"], bt["controls"])
    dynamic.control_out.kernel.value = jnp.full_like(dynamic.control_out.kernel.value, .1)
    nnx.update(static, nnx.state(dynamic))
    _, fixed_schedule = static(*args, context, forecast)
    _, changed = dynamic(*args, context, forecast)
    np.testing.assert_allclose(fixed_schedule["controls"],
                               jnp.broadcast_to(fixed_schedule["controls"][0], (3, 4)))
    np.testing.assert_allclose(fixed_schedule["controls"][0], changed["controls"][0])
    assert not np.allclose(changed["controls"][0], changed["controls"][-1])
    assert np.abs(np.asarray(changed["controls"])).max() <= 1.


def test_nnx_controller_receives_nonzero_finite_content_gradient():
    reader = mr.MantleReader(2, 1, dim=4, value_dim=2, rngs=nnx.Rngs(8))
    def objective(model):
        return model(*bank(), jnp.array([.4, -.1]), jnp.array([.2]))[0][0]
    gradients = nnx.grad(objective)(reader)
    leaves = jax.tree.leaves(gradients)
    assert all(np.isfinite(np.asarray(x)).all() for x in leaves)
    assert np.linalg.norm(np.asarray(gradients.control_out.kernel.value)) > 1e-6
    np.testing.assert_array_equal(gradients.control_hidden.kernel.value, 0.)


def test_bounds_invalid_dimensions_and_reader_do_not_train_or_write():
    vector = jnp.array([0., 0., 0., 0.])
    assert np.isfinite(np.asarray(jax.jacrev(mr.normalize)(vector))).all()
    np.testing.assert_allclose(np.linalg.norm(np.asarray(mr.normalize(jnp.ones(4) * 10))), 1., atol=1e-6)
    with pytest.raises(ValueError, match="controls"):
        mr.read_schedule(*bank(), jnp.zeros((17, 4)))
    with pytest.raises(ValueError, match="controls exactly four"):
        mr.MantleReader(2, 1, dim=4, value_dim=2, controls=3, rngs=nnx.Rngs(0))


def test_nonfinite_masked_padding_cannot_poison_backward():
    q, keys, values, p, valid = bank()
    valid = valid.at[-1].set(False)
    keys = keys.at[-1].set(jnp.nan)
    p = p.at[-1].set(jnp.nan)
    values = values.at[-1].set(jnp.nan)
    controls = jnp.zeros((3, 4))
    def objective(k, features):
        return mr.read_schedule(q, k, values, features, valid, controls)[0].sum()
    assert jnp.isfinite(objective(keys, p))
    gradients = jax.grad(objective, argnums=(0, 1))(keys, p)
    assert all(np.isfinite(np.asarray(x)).all() for x in gradients)
    for gradient in gradients:
        np.testing.assert_array_equal(gradient[-1], 0.)

"""Known-answer local geometry checks without learning or a parameter update."""
import jax.numpy as jnp
import numpy as np
import pytest

from organism.models import retrieval_geometry as rg


def fixture():
    return np.array([[-1., 0.], [1., 0.], [0., 1.]]), np.ones(3, bool), np.array([-0.15, 0.1])


def test_local_gradient_matches_frozen_pair_central_difference():
    bank, valid, query = fixture()
    measured = rg.local_accessibility(bank, valid, query, 1)
    epsilon = 1e-3
    controls = np.concatenate([epsilon * np.eye(3), -epsilon * np.eye(3)])
    actual = rg.evaluate_controls(bank, valid, query, 1, controls,
                                  competitor_index=measured["competitor_index"])
    numerical = (np.asarray(actual["margins"][:3]) - np.asarray(actual["margins"][3:])) / (2 * epsilon)
    np.testing.assert_allclose(measured["control_gradient"], numerical, atol=2e-4, rtol=2e-3)


def test_antipodal_first_axis_has_signed_field_access():
    bank, valid, query = np.array([[-1., 0.], [1., 0.]]), np.ones(2, bool), np.zeros(2)
    result = rg.local_accessibility(bank, valid, query, 1)
    assert result["competitor_index"] == 0
    np.testing.assert_allclose(result["neutral_margin"], 0., atol=1e-7)
    assert result["control_gradient"][1] > 0
    np.testing.assert_allclose(result["control_gradient"][jnp.array([0, 2])], 0., atol=1e-7)
    actual = rg.evaluate_controls(bank, valid, query, 1, [[0., .1, 0.], [0., -.1, 0.]])
    assert actual["margins"][0] > 0 and actual["margins"][1] < 0
    assert int(result["target_rank"]) == 2  # first-index rule at exact ties


def test_field_cannot_access_orthogonal_symmetric_memory_direction():
    bank = np.array([[0., 0., -1.], [0., 0., 1.]])
    result = rg.local_accessibility(bank, np.ones(2, bool), np.zeros(3), 1)
    np.testing.assert_array_equal(result["control_gradient"], np.zeros(3))
    actual = rg.evaluate_controls(bank, np.ones(2, bool), np.zeros(3), 1, [[0., 2., -2.], [1., -1., 1.]])
    np.testing.assert_array_equal(actual["margins"], np.zeros(2))


def test_linearized_distance_handles_zero_gradient_and_existing_margin():
    assert np.isinf(float(rg.linearized_control_distance(-1., jnp.zeros(3))))
    assert float(rg.linearized_control_distance(1., jnp.zeros(3))) == 0.
    np.testing.assert_allclose(rg.linearized_control_distance(-2., jnp.array([3., 4., 0.])), .4)


def test_default_competitor_stays_frozen_and_outputs_are_finite():
    bank, valid, query = fixture()
    measured = rg.local_accessibility(bank, valid, query, 1)
    result = rg.evaluate_controls(bank, valid, query, 1, [[0., 0., 0.], [0., .5, 0.]])
    assert result["competitor_index"] == measured["competitor_index"]
    np.testing.assert_allclose(result["margins"][0], measured["neutral_margin"], atol=1e-6)
    for name in ("margins", "states", "gradient_residuals"):
        assert np.isfinite(np.asarray(result[name])).all()
    assert result["states"].shape == (2, 2)


@pytest.mark.parametrize("valid,target", [(np.zeros(3, bool), 1), (np.array([True, False, False]), 0),
                                          (np.ones(3, bool), -1), (np.ones(3, bool), 3)])
def test_invalid_target_or_missing_competitor_rejected(valid, target):
    bank, _, query = fixture()
    with pytest.raises(ValueError):
        rg.local_accessibility(bank, valid, query, target)


def test_bad_shapes_and_unbounded_control_batch_rejected():
    bank, valid, query = fixture()
    for controls in (np.zeros((0, 3)), np.zeros((4097, 3)), np.zeros((2, 4)), [[0., np.nan, 0.]]):
        with pytest.raises(ValueError, match="controls"):
            rg.evaluate_controls(bank, valid, query, 1, controls)
    with pytest.raises(ValueError, match="different valid"):
        rg.evaluate_controls(bank, valid, query, 1, [[0., 0., 0.]], competitor_index=1)
    with pytest.raises(ValueError, match="dimensions"):
        rg.local_accessibility(np.zeros((3, 1)), valid, np.zeros(1), 1)


def test_schedule_gain_respects_equal_total_control_energy():
    aligned = rg.schedule_gains(jnp.array([[1., 2., 0.], [1., 2., 0.]]))
    np.testing.assert_allclose(aligned["gain_difference"], 0., atol=1e-6)
    cancelling = rg.schedule_gains(jnp.array([[1., 0., 0.], [-1., 0., 0.]]))
    assert float(cancelling["constant_gain_per_unit_control_norm"]) == 0.
    np.testing.assert_allclose(cancelling["scheduled_gain_per_unit_control_norm"], np.sqrt(2.))


def test_scheduled_neural_gradient_matches_central_difference():
    from organism.models import attractor_memory as am

    bank, valid, query = fixture()
    result = rg.schedule_sensitivity(bank, valid, query, 1, steps=3)
    direction = jnp.asarray(bank[1] - bank[result["competitor_index"]])
    perturbation = np.array([[.3, -.1, .2], [-.2, .1, .2], [.1, .2, -.1]])
    def margin(u):
        fields = jnp.zeros((3, 2)).at[:, :2].set(.25 * jnp.tanh(u[:, 1:]))
        x, _ = am.retrieve(jnp.asarray(bank), jnp.asarray(valid), jnp.asarray(query),
                            8. + 6. * jnp.tanh(u[:, 0]), fields, steps=3)
        return direction @ x
    epsilon = 1e-3
    difference = (margin(epsilon * perturbation) - margin(-epsilon * perturbation)) / (2 * epsilon)
    predicted = jnp.sum(result["control_gradient"] * perturbation)
    np.testing.assert_allclose(predicted, difference, atol=2e-4, rtol=2e-3)

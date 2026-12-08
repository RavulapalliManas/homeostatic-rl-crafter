"""NNX branch and causal-label checks without optimizer updates."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from organism.models.mantle_branch import MantleBranch, forecast_loss, make_forecast_targets


def fixture(mode="dynamic"):
    model = MantleBranch(context_dim=8, event_input_dim=6, num_actions=17, dim=8,
                         target_dim=5, mode=mode, rngs=nnx.Rngs(13))
    context = jnp.array([.1, .3, -.2, .4, .1, -.1, .2, .3])
    features = jax.random.normal(jax.random.PRNGKey(14), (5, 6))
    valid = jnp.array([True, True, True, True, False])
    return model, context, features, valid


def norm(tree):
    return sum(float(jnp.abs(x).sum()) for x in jax.tree.leaves(tree))


@pytest.mark.parametrize("mode", ["attention", "static", "dynamic"])
def test_zero_residual_preserves_outputs_and_initial_gradient_contract(mode):
    model, context, features, valid = fixture(mode)
    output = model(context, features, valid)
    np.testing.assert_array_equal(output["delta_logits"], jnp.zeros(17))
    assert float(output["delta_value"]) == 0.
    assert float(output["diagnostics"]["gate"]) == .5
    baseline_logits, baseline_value = jnp.arange(17.), jnp.float32(2.)
    np.testing.assert_array_equal(baseline_logits + output["delta_logits"], baseline_logits)
    assert float(baseline_value + output["delta_value"]) == 2.
    def policy_objective(branch):
        prediction = branch(context, features, valid)
        return (prediction["delta_logits"] * jnp.arange(17.)).sum() + prediction["delta_value"]
    gradients = nnx.grad(policy_objective)(model)
    assert norm(gradients.actor_projection) > 1e-6
    assert norm(gradients.value_projection) > 1e-6
    assert norm(gradients.gate) == 0.
    assert norm(gradients.reader) == 0.
    assert norm(gradients.event_encoder) == 0.


@pytest.mark.parametrize("mode", ["attention", "static", "dynamic"])
def test_predictive_loss_opens_reader_and_event_gradients(mode):
    model, context, features, valid = fixture(mode)
    targets = jnp.zeros((3, 5))
    mask = jnp.ones((3, 5), bool)
    def objective(branch):
        output = branch(context, features, valid)
        return forecast_loss(output["memory_forecast"], targets, mask)
    gradients = nnx.grad(objective)(model)
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(gradients))
    assert norm(gradients.event_encoder) > 1e-7
    assert norm(gradients.reader) > 1e-7
    if mode != "attention":
        assert norm(gradients.reader.control_out) > 1e-7


@pytest.mark.parametrize("mode", ["attention", "static", "dynamic"])
def test_encoded_api_shapes_empty_reads_and_padding_independence(mode):
    model, context, features, valid = fixture(mode)
    original = np.asarray(features).copy()
    encoded = model.encode_events(features, valid)
    direct = model(context, features, valid)
    restored = model.read_encoded(context, *encoded, valid)
    for first, second in zip(jax.tree.leaves(direct), jax.tree.leaves(restored)):
        np.testing.assert_array_equal(first, second)
    assert direct["prior_forecast"].shape == direct["memory_forecast"].shape == (3, 5)
    assert direct["read"].shape == (8,)
    assert direct["diagnostics"]["weights"].shape == (3, 5)
    assert direct["diagnostics"]["states"].shape == (4, 8)
    corrupted = features.at[-1].set(jnp.nan)
    repeated = model(context, corrupted, valid)
    np.testing.assert_array_equal(repeated["read"], direct["read"])
    empty = model(context, corrupted, jnp.zeros_like(valid))
    np.testing.assert_array_equal(empty["read"], jnp.zeros(8))
    np.testing.assert_array_equal(features, original)
    derivative = jax.grad(lambda x: model(context, x, valid)["memory_forecast"].sum())(corrupted)
    assert bool(jnp.isfinite(derivative).all())
    np.testing.assert_array_equal(derivative[-1], jnp.zeros(6))


def test_shared_starts_static_dynamic_and_attention_forecast_access():
    dynamic, context, features, valid = fixture("dynamic")
    static, *_ = fixture("static")
    attention, *_ = fixture("attention")
    for name in ("event_encoder", "prior", "query", "memory_prediction", "gate"):
        a, b, c = [nnx.state(getattr(model, name), nnx.Param) for model in (dynamic, static, attention)]
        for x, y, z in zip(jax.tree.leaves(a), jax.tree.leaves(b), jax.tree.leaves(c)):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(x, z)
    a, b = dynamic(context, features, valid), static(context, features, valid)
    np.testing.assert_array_equal(a["read"], b["read"])
    encoded = attention.encode_events(features, valid)
    query, keys, values, couplings = jnp.ones(8) * .1, *encoded
    reader = attention.reader
    first, trace = reader(query, keys, values, couplings, valid, context, jnp.zeros(15))
    changed_forecast, _ = reader(query, keys, values, couplings, valid, context, jnp.ones(15))
    changed_p, _ = reader(query, keys, values, -couplings, valid, context, jnp.zeros(15))
    assert not np.allclose(first, changed_forecast)
    assert not np.allclose(first, changed_p)
    assert not np.allclose(trace["weights"][0], trace["weights"][-1])


def test_future_targets_known_values_death_tail_and_no_reset_leakage():
    observations = jnp.arange(70, dtype=jnp.float32)[:, None] / 100
    rewards = jnp.ones(70)
    done = jnp.zeros(70, bool).at[2].set(True)
    targets, masks = make_forecast_targets(observations, rewards, done)
    assert targets.shape == masks.shape == (70, 3, 3)
    np.testing.assert_allclose(targets[0, 0], [0., 3., 0.])
    np.testing.assert_array_equal(masks[0, 0], [False, True, True])
    np.testing.assert_allclose(targets[3, 0], [.07, 4., 1.])
    np.testing.assert_array_equal(masks[3, 0], [True, True, True])
    np.testing.assert_array_equal(masks[-1], jnp.zeros((3, 3), bool))
    np.testing.assert_array_equal(masks[66, 0], [False, True, True])
    corrupted = observations.at[3:].set(999.)
    changed_rewards = rewards.at[3:].set(1000.)
    changed, changed_mask = make_forecast_targets(corrupted, changed_rewards, done)
    np.testing.assert_array_equal(targets[0], changed[0])
    np.testing.assert_array_equal(masks[0], changed_mask[0])


def test_masked_forecast_loss_known_answer_empty_mask_and_detached_labels():
    predictions = jnp.zeros((1, 3))
    targets = jnp.array([[2., 3., 1.]])
    mask = jnp.array([[True, False, True]])
    np.testing.assert_allclose(forecast_loss(predictions, targets, mask), (4 + np.log(2)) / 2, rtol=1e-6)
    empty = jnp.zeros_like(mask)
    assert float(forecast_loss(predictions, targets, empty)) == 0.
    gradient = jax.grad(forecast_loss)(predictions, targets, empty)
    np.testing.assert_array_equal(gradient, jnp.zeros_like(predictions))
    label_gradient = jax.grad(lambda y: forecast_loss(predictions, y, mask))(targets)
    np.testing.assert_array_equal(label_gradient, jnp.zeros_like(targets))
    nan_targets = targets.at[0, 1].set(jnp.nan)
    assert bool(jnp.isfinite(forecast_loss(predictions, nan_targets, mask)))
    with pytest.raises(ValueError, match="boolean"):
        forecast_loss(predictions, targets, mask.astype(float))

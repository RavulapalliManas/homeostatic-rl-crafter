"""Causal adapter checks with a small backbone; never update parameters."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from organism.models.event_memory import EventMemory
from organism.models.event_replay import EventReplayJournal
from organism.models.itc_mantle import ITCMantleAgent, coarse_observables, descriptor_dim, event_descriptor, pack_memory


class TinyRNN(nnx.Module):
    hidden_features = 8

    def __call__(self, h, z, reset):
        outputs = []
        for i in range(z.shape[1]):
            h = jnp.where(reset[:, i, None], 0., h)
            h = jnp.tanh(h + z[:, i])
            outputs.append(h)
        return h, jnp.stack(outputs, 1)

    def initialize_carry(self, batch_size):
        return jnp.zeros((batch_size, 8))


class TinyEncoder(nnx.Module):
    def __init__(self, *, rngs):
        self.projection = nnx.Linear(27, 16, rngs=rngs)

    def __call__(self, images):
        return self.projection(images[:, ::21, ::21].reshape(images.shape[0], 27))


class TinyHeads(nnx.Module):
    eps, td_loss_coef, ent_loss_coef = .2, 2., .01

    def __init__(self, *, rngs):
        self.actor = nnx.Linear(24, 3, rngs=rngs)
        self.critic = nnx.Linear(24, 1, rngs=rngs)

    def __call__(self, state):
        import distrax
        return distrax.Categorical(logits=self.actor(state)), self.critic(state)[..., 0]


class TinyBackbone(nnx.Module):
    def __init__(self, *, rngs):
        self.encoder = TinyEncoder(rngs=rngs)
        self.norm = nnx.LayerNorm(16, rngs=rngs)
        self.linear = nnx.Linear(16, 8, rngs=rngs)
        self.rnn, self.actor_critic = TinyRNN(), TinyHeads(rngs=rngs)


def fixture(mode):
    model = ITCMantleAgent(TinyBackbone(rngs=nnx.Rngs(1)), event_input_dim=12, mode=mode,
                          context_dim=8, num_actions=3, dim=8, rngs=nnx.Rngs(2))
    obs = jax.random.uniform(jax.random.PRNGKey(4), (2, 3, 63, 63, 3))
    reset = jnp.zeros((2, 3), bool).at[0, 1].set(True)
    memory = dict(features=jax.random.normal(jax.random.PRNGKey(5), (4, 12)),
                  indices=jnp.broadcast_to(jnp.array([0, 1, 2]), (2, 3, 3)),
                  valid=jnp.ones((2, 3, 3), bool))
    return model, obs, reset, jnp.zeros((2, 8)), memory


@pytest.mark.parametrize("mode", ["attention", "static", "dynamic"])
def test_adapter_baseline_initialization_sequence_replay_and_finite_gradients(mode):
    model, obs, reset, h, memory = fixture(mode)
    logits, values, final, aux = model.forward(obs, reset, h, memory)
    state, _, baseline_final = model._features(obs, reset, h)
    pi, baseline_values = model.backbone.actor_critic(state)
    np.testing.assert_allclose(logits, pi.logits, atol=1e-7)
    np.testing.assert_array_equal(values, baseline_values)
    np.testing.assert_array_equal(final, baseline_final)
    # Move only the residual output projection so this is a nontrivial memory read.
    model.branch.actor_projection.kernel.value = jnp.ones_like(model.branch.actor_projection.kernel.value) * .05
    model.branch.value_projection.kernel.value = jnp.ones_like(model.branch.value_projection.kernel.value) * .03
    sequence = model.forward(obs, reset, h, memory)
    step_h, step_logits, step_values = h, [], []
    for t in range(obs.shape[1]):
        m = dict(memory, indices=memory["indices"][:, t:t+1], valid=memory["valid"][:, t:t+1])
        lp, v, step_h, _ = model.forward(obs[:, t:t+1], reset[:, t:t+1], step_h, m)
        step_logits.append(lp)
        step_values.append(v)
    np.testing.assert_allclose(jnp.concatenate(step_logits, 1), sequence[0], atol=1e-6)
    np.testing.assert_allclose(jnp.concatenate(step_values, 1), sequence[1], atol=1e-6)
    np.testing.assert_allclose(step_h, sequence[2], atol=1e-6)
    action = jnp.zeros((2, 3), jnp.int32)
    old = jax.nn.log_softmax(sequence[0])[..., 0]
    targets = jnp.zeros_like(aux["prior_forecast"])
    mask = jnp.ones_like(targets, bool)
    def loss(m):
        return m.loss(obs, reset, h, action, old, jnp.ones((2, 3)), jnp.zeros((2, 3)),
                      memory=memory, forecast_targets=targets, forecast_mask=mask)[0]
    result = loss(model)
    grads = nnx.grad(loss)(model)
    assert np.isfinite(float(result))
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(grads))
    assert float(jnp.abs(grads.branch.event_encoder.hidden.kernel.value).sum()) > 0


def test_unused_future_event_cannot_change_earlier_output():
    model, obs, reset, h, memory = fixture("dynamic")
    model.branch.actor_projection.kernel.value = jnp.ones_like(model.branch.actor_projection.kernel.value) * .05
    expected = model.forward(obs, reset, h, memory)[0]
    changed = dict(memory, features=memory["features"].at[3].set(999.))
    np.testing.assert_array_equal(expected, model.forward(obs, reset, h, changed)[0])


def test_invalid_replay_indices_fail_instead_of_wrapping():
    model, obs, reset, h, memory = fixture("dynamic")
    invalid = dict(memory, indices=memory["indices"].at[0, 0, 0].set(-1))
    with pytest.raises(ValueError, match="outside"):
        model.forward(obs, reset, h, invalid)


def test_pixel_descriptor_and_pack_preserve_causal_event_selection():
    memory = EventMemory("life", capacity=4, recent_capacity=2, write_period=1)
    journal = EventReplayJournal()
    def record_state(step):
        snap = memory.snapshot(step)
        try:
            records = memory.read(snap)
            journal.record_state("life", step, snap.recent_ids, snap.reservoir_ids, records,
                                 snap.older_seen, snap.rng_state)
        finally:
            memory.release(snap)
    record_state(0)
    pixels = np.stack([np.full((63, 63, 3), i, np.uint8) for i in range(5)])
    memory.record_clip("life", 0, pixels, np.arange(4), np.zeros(4), np.zeros(4, bool), np.zeros(4, bool))
    record_state(4)
    packed = pack_memory(journal, [["life", "life"]], np.array([[0, 4]]), capacity=4)
    assert packed["features"].shape == (1, descriptor_dim())
    assert not packed["valid"][0, 0].any() and packed["valid"][0, 1].sum() == 1
    desc = event_descriptor(journal.view("life", 4)[0])
    assert np.isfinite(desc).all() and len(desc) == 1299
    np.testing.assert_allclose(coarse_observables(pixels[-1]), np.full(12, 4 / 255.), atol=1e-7)
    with pytest.raises(ValueError):
        pack_memory(journal, [["life"]], np.array([[5]]), capacity=4)


class TinyFactualPolicy(nnx.Module):
    """Known-answer content reader with one shared parameter and no optimizer."""
    def __init__(self):
        self.gain = nnx.Param(jnp.float32(1.))

    def __call__(self, obs, reset, hidden, memory):
        import distrax
        payload = memory["features"][memory["indices"], 0]
        score = (jnp.where(memory["valid"], payload, 0.).sum(-1)) * self.gain.value
        for t in range(obs.shape[1]):
            hidden = jnp.where((reset[:, t] != 0)[:, None], 0., hidden)
            hidden = hidden + obs[:, t] + score[:, t, None]
        logits = jnp.stack([score, -score, jnp.zeros_like(score)], -1)
        return distrax.Categorical(logits=logits), score, hidden


def factual_fixture():
    from organism.models.imagined_memory import FactualBankPolicy
    agent = TinyFactualPolicy()
    groups = [dict(features=np.array([[1.], [2.]], np.float32),
                   indices=np.array([[[0]], [[1]]], np.int32), valid=np.ones((2, 1, 1), bool)),
              dict(features=np.array([[9.]], np.float32), indices=np.zeros((1, 1, 1), np.int32),
                   valid=np.ones((1, 1, 1), bool))]
    return FactualBankPolicy(agent, groups), agent, groups


def test_factual_view_keeps_group_order_and_never_revives_old_bank():
    view, agent, groups = factual_fixture()
    obs = jnp.zeros((3, 4, 1))
    resets = jnp.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]], jnp.int32)
    before = jax.tree.map(lambda x: np.array(x, copy=True), nnx.state(view, nnx.Cache).to_pure_dict())
    carry = view.initial_carry(jnp.zeros((3, 1)))
    _, values, next_carry = view(obs, resets, carry)
    np.testing.assert_array_equal(values, [[1., 0., 0., 0.], [2., 2., 2., 2.], [9., 9., 0., 0.]])
    np.testing.assert_array_equal(next_carry[1], [False, True, False])
    _, later, _ = view(obs[:, :1], jnp.zeros((3, 1), bool), next_carry)
    np.testing.assert_array_equal(later[:, 0], [0., 2., 0.])
    after = nnx.state(view, nnx.Cache).to_pure_dict()
    for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
        np.testing.assert_array_equal(a, b)
    assert view.agent is agent
    assert sum(x.size for x in jax.tree.leaves(nnx.state(view, nnx.Param))) == 1
    agent.gain.value = jnp.float32(2.)
    _, changed, _ = view(obs[:, :1], jnp.zeros((3, 1), bool), carry)
    np.testing.assert_array_equal(changed[:, 0], [2., 4., 18.])
    assert groups[0]["features"][0, 0] == 1.


def test_factual_view_sequence_step_and_jitted_scan_agree():
    view, _, _ = factual_fixture()
    obs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4, 1) / 10.
    resets = jnp.array([[False, True, False, False], [False, False, False, False],
                        [False, False, True, False]])
    carry = view.initial_carry(jnp.zeros((3, 1)))
    seq_pi, seq_values, seq_carry = nnx.jit(lambda m, x, r, c: m(x, r, c))(view, obs, resets, carry)
    @nnx.jit
    def scan_rollout(policy, frames, flags, initial):
        def step(current, item):
            frame, flag = item
            pi, value, updated = policy(frame[:, None], flag[:, None], current)
            return updated, (pi.logits[:, 0], value[:, 0])
        return jax.lax.scan(step, initial, (frames.swapaxes(0, 1), flags.swapaxes(0, 1)))
    scan_carry, (logits, values) = scan_rollout(view, obs, resets, carry)
    np.testing.assert_allclose(logits.swapaxes(0, 1), seq_pi.logits, atol=1e-6)
    np.testing.assert_array_equal(values.swapaxes(0, 1), seq_values)
    for a, b in zip(scan_carry, seq_carry):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_factual_masks_reproduce_direct_policy_and_copy_caller_arrays():
    from organism.models.imagined_memory import mask_factual_banks
    view, agent, groups = factual_fixture()
    groups[0]["features"][:] = 999.
    groups[1]["indices"][:] = 55
    groups[0]["valid"][:] = False
    resets = jnp.zeros((3, 2), bool).at[0, 1].set(True)
    incoming = jnp.array([True, False, True])
    banks, final_alive = mask_factual_banks(view.bank_groups, resets, incoming)
    np.testing.assert_array_equal(final_alive, [False, False, True])
    obs, hidden = jnp.zeros((3, 2, 1)), jnp.zeros((3, 1))
    _, values, _ = view(obs, resets, (hidden, incoming))
    first = agent(obs[:2], resets[:2], hidden[:2], memory=banks[0])[1]
    second = agent(obs[2:], resets[2:], hidden[2:], memory=banks[1])[1]
    np.testing.assert_array_equal(values, jnp.concatenate([first, second], 0))
    np.testing.assert_array_equal(values, [[1., 0.], [0., 0.], [9., 9.]])
    with pytest.raises(ValueError, match="cover"):
        mask_factual_banks(view.bank_groups[:1], resets, incoming)


def test_factual_view_rejects_invalid_or_excessive_banks_before_copy():
    from organism.models.imagined_memory import FactualBankPolicy
    _, agent, groups = factual_fixture()
    with pytest.raises(MemoryError, match="cap"):
        FactualBankPolicy(agent, groups, max_bank_bytes=1)
    invalid = dict(groups[0], indices=np.full_like(groups[0]["indices"], -1))
    with pytest.raises(ValueError, match="indices"):
        FactualBankPolicy(agent, [invalid])


def test_factual_view_jit_uses_shared_tiny_itc_adapter():
    from organism.models.imagined_memory import FactualBankPolicy, mask_factual_banks
    model, obs, resets, hidden, memory = fixture("dynamic")
    model.branch.value_projection.kernel.value = jnp.full_like(model.branch.value_projection.kernel.value, .03)
    groups = [dict(memory, indices=memory["indices"][:, :1], valid=memory["valid"][:, :1])]
    view = FactualBankPolicy(model, groups)
    initial = view.initial_carry(hidden)
    banks, expected_alive = mask_factual_banks(view.bank_groups, resets, initial[1])
    expected_pi, expected_values, expected_hidden = model(obs, resets, hidden, memory=banks[0])
    pi, values, (updated_hidden, alive) = nnx.jit(lambda m, x, r, c: m(x, r, c))(view, obs, resets, initial)
    np.testing.assert_allclose(pi.logits, expected_pi.logits, atol=1e-6)
    np.testing.assert_allclose(values, expected_values, atol=1e-6)
    np.testing.assert_allclose(updated_hidden, expected_hidden, atol=1e-6)
    np.testing.assert_array_equal(alive, expected_alive)


@pytest.mark.parametrize("value", [1e300, -1e300])
def test_factual_view_rejects_unrepresentable_finite_values_before_cache(value, monkeypatch):
    from organism.models import imagined_memory as im
    _, agent, groups = factual_fixture()
    invalid = dict(features=np.array([[value]], np.float64), indices=np.zeros((1, 1, 1), np.int32),
                   valid=np.ones((1, 1, 1), bool))
    assert np.isfinite(invalid["features"]).all()
    def unexpected_cache(*args, **kwargs):
        raise AssertionError("no raw-bank cache may be created before all groups validate")
    monkeypatch.setattr(im._RawBank, "__init__", unexpected_cache)
    with pytest.raises(ValueError, match="finite float32 range"):
        im.FactualBankPolicy(agent, [groups[0], invalid])


def test_factual_view_accepts_finite_float64_conversion():
    from organism.models.imagined_memory import FactualBankPolicy
    agent = TinyFactualPolicy()
    features = np.array([[-3.5], [.125]], np.float64)
    group = dict(features=features, indices=np.array([[[0]], [[1]]], np.int32),
                 valid=np.ones((2, 1, 1), bool))
    view = FactualBankPolicy(agent, [group])
    stored = view.bank_groups[0]["features"]
    assert stored.dtype == jnp.float32 and bool(jnp.isfinite(stored).all())
    np.testing.assert_array_equal(stored, features.astype(np.float32))
    _, value, _ = view(jnp.zeros((2, 1, 1)), jnp.zeros((2, 1), bool), view.initial_carry(jnp.zeros((2, 1))))
    np.testing.assert_array_equal(value[:, 0], [-3.5, .125])

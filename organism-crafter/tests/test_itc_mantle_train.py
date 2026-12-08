"""Factual collection and replay checks, without policy optimization."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import distrax
from flax import struct

from organism.envs.itc import ITCEnv
from organism.models.event_replay import EventReplayJournal
from organism.train.itc_mantle import advantages, collect_real, forecast_batch, gpu_memory_preflight, init_collector, main, replay_memory


@struct.dataclass
class Native:
    timestep: object
    achievements: object


class FakeEnv:
    default_params = 1000

    def reset(self, key, params):
        return jnp.zeros((63, 63, 3)), Native(jnp.int32(0), jnp.zeros(2, bool))

    def step(self, key, state, action, params):
        t = state.timestep + 1
        native = Native(t, state.achievements | (jnp.arange(2) == action))
        return jnp.full((63, 63, 3), t / 255.), native, jnp.float32(.25), t >= params, {
            "truncated": t >= params}


class FakeRNN:
    def initialize_carry(self, batch):
        return jnp.zeros((batch, 2))


class FakeAgent:
    rnn = FakeRNN()

    def __call__(self, obs, reset, h, memory=None):
        pixels = obs.mean((-3, -2, -1))
        signal = jnp.zeros_like(pixels) if memory is None else memory["valid"].sum(-1) * .01
        def step(h, x):
            pixel, boundary = x
            h = jnp.where(boundary[:, None], 0., h) + pixel[:, None]
            return h, h[:, 0]
        h, value = jax.lax.scan(step, h, (pixels.T, reset.T))
        value = value.T
        logits = (value + signal)[..., None] * jnp.arange(17) / 17
        return distrax.Categorical(logits=logits), value, h


def collect(steps=7, batch=2, limit=3, memory=True):
    agent, env = FakeAgent(), ITCEnv(FakeEnv())
    journal = EventReplayJournal(max_archive_bytes=32 * 1024 ** 2)
    state = init_collector(agent, env, limit, num_envs=batch, seed=71, capacity=4)
    data = collect_real(agent, env, limit, journal, state, steps=steps, memory_enabled=memory)
    return agent, journal, state, data


def test_replay_matches_collected_policy_and_causal_life_anchors():
    agent, journal, state, data = collect()
    memory = replay_memory(data, journal, 4)
    pi, values, _ = agent(jnp.asarray(data["obs"]), jnp.asarray(data["resets"]),
                          jnp.asarray(data["h0"]), memory=memory)
    np.testing.assert_allclose(pi.log_prob(data["actions"]), data["log_probs"], atol=1e-6)
    np.testing.assert_allclose(values, data["values"], atol=1e-6)
    assert data["resets"][:, 0].all()
    for index in np.ndindex(data["steps"].shape):
        episode, t = str(data["episode_ids"][index]), int(data["steps"][index])
        assert all(r.end_step <= t and r.episode_id == episode for r in journal.view(episode, t))
        if t == 0:
            assert not np.asarray(memory["valid"])[index].any()
    np.testing.assert_array_equal(data["h0"], np.zeros((2, 2)))
    # This rollout ends at a reset frame whose fake recurrent output is zero.
    # Advance another observed transition to test that saved h0 stays unchanged.
    collect_real(agent, ITCEnv(FakeEnv()), 3, journal, state, steps=1)
    assert not np.array_equal(data["h0"], state["h"])


def test_true_terminal_frames_and_events_survive_reset():
    _, journal, _, data = collect(steps=3, batch=1)
    assert data["done"][0, -1]
    np.testing.assert_allclose(data["final_obs"][0, -1], 3 / 255.)
    np.testing.assert_array_equal(data["next_obs"], 0.)
    records = journal.view("stream0/life0", 3)
    final_record = max(records, key=lambda record: record.end_step)
    np.testing.assert_array_equal(final_record.arrays()["observations"][-1], 3)
    assert final_record.arrays()["truncated"][-1]
    assert data["episode_lengths"][0, -1] == 3
    assert data["episode_returns"][0, -1] == .75


def test_fresh_rollout_supplies_long_forecast_and_masks_unknown_tail():
    _, _, _, data = collect(steps=65, batch=1, limit=1000)
    targets, mask = forecast_batch(data)
    assert targets.shape == mask.shape == (1, 65, 3, 14)
    assert np.asarray(mask)[0, 0, 2, :12].all()
    np.testing.assert_allclose(np.asarray(targets)[0, 0, 2, :12], 64 / 255., atol=1e-6)
    assert not np.asarray(mask)[0, -1].any()


def test_b0_uses_same_factual_writer_without_policy_memory():
    agent, journal, _, data = collect(memory=False)
    pi, values, _ = agent(data["obs"], data["resets"], data["h0"])
    np.testing.assert_allclose(pi.log_prob(data["actions"]), data["log_probs"], atol=1e-6)
    assert journal.view("stream0/life0", 2)
    np.testing.assert_allclose(values, data["values"], atol=1e-6)


def test_gae_stops_at_reset_and_uses_true_final_cap_value():
    data = dict(rewards=np.array([[1., 20.]]), values=np.array([[2., 3.]]),
                done=np.array([[True, False]]), truncated=np.array([[True, False]]),
                terminal_values=np.array([[10., 0.]]), last_value=np.array([4.]))
    adv, target = advantages(data, gamma=.5, lam=1.)
    np.testing.assert_allclose(adv, [[4., 19.]])
    np.testing.assert_allclose(target, [[6., 22.]])


def test_cli_dry_run_and_caps_do_not_initialize_policy(tmp_path, capsys, monkeypatch):
    main(["--source", str(tmp_path), "--out", str(tmp_path / "run")])
    assert '"purpose": "integration_smoke"' in capsys.readouterr().out
    assert not (tmp_path / "run").exists()
    with pytest.raises(SystemExit):
        main(["--source", str(tmp_path), "--out", str(tmp_path / "run"), "--steps", "257"])
    from types import SimpleNamespace
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="cpu")])
    with pytest.raises(RuntimeError, match="approved GPU"):
        main(["--source", str(tmp_path), "--out", str(tmp_path / "run"), "--execute"])
    assert not (tmp_path / "run").exists()


def test_gpu_preflight_distinguishes_allocator_quota_from_physical_free_memory(monkeypatch):
    from types import SimpleNamespace
    import organism.train.itc_mantle as trainer
    gpu = SimpleNamespace(memory_stats=lambda: dict(bytes_limit=20 * 1024 ** 3, bytes_in_use=0))
    def query(text):
        monkeypatch.setattr(trainer.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    query("GPU-test, 23500, 24576\n")
    assert gpu_memory_preflight(gpu)["physical"]["free_bytes"] == 23500 * 1024 ** 2
    query("GPU-test, 17000, 24576\n")
    with pytest.raises(RuntimeError, match="physical GPU memory"):
        gpu_memory_preflight(gpu)
    query("GPU-test, 23500, 24576\nGPU-other, 23500, 24576\n")
    with pytest.raises(RuntimeError, match="exactly one visible GPU"):
        gpu_memory_preflight(gpu)
    low_quota = SimpleNamespace(memory_stats=lambda: dict(bytes_limit=15 * 1024 ** 3))
    with pytest.raises(RuntimeError, match="allocator allowance"):
        gpu_memory_preflight(low_quota)

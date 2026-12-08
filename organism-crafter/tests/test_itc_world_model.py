"""Tiny scheduler and serialization checks. No real model or optimizer updates."""
from types import SimpleNamespace as NS
import json

import distrax
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organism.envs.itc import ITCEnv
from organism.train.itc_world_model import (finite_tree, main, make_cycle_trainer,
                                           replay_resets, run_cycle, save_parameters,
                                           correct_terminal_copy, TERMINAL_COPY_OLD, TERMINAL_COPY_NEW)
from test_itc_mantle_train import FakeAgent, FakeEnv


class Policy(FakeAgent):
    def loss(self, obs, reset, h, action, old_logp, adv, target, **kwargs):
        self.last_loss_kwargs = kwargs
        pi, value, _ = self(obs, reset, h, memory=kwargs.get("memory"))
        return jnp.square(value-target).mean(), dict(logp_error=jnp.abs(pi.log_prob(action)-old_logp).mean())


class Buffer:
    def add(self, state, rows):
        return {k: np.asarray(v) for k, v in rows.items()}

    def sample(self, state, rng):
        return NS(experience={k: v[:, :7] for k, v in state.items()})


def fake_imagination(agent, carry, obs, reset, wm, params, tokenizer, codebook, size,
                     horizon, max_tokens, tokens_per_block, rng):
    outputs = [[] for _ in range(6)]
    for t in range(horizon):
        pi, value, carry = agent(obs[:, None], reset[:, None], carry)
        action, logp = pi.sample_and_log_prob(seed=jax.random.fold_in(rng, t))
        done = jnp.full(obs.shape[0], t == 1, bool)
        for column, x in zip(outputs, (obs, action[:, 0], logp[:, 0], value[:, 0], jnp.ones(obs.shape[0])*.1, done)):
            column.append(x)
        obs, reset = obs + .001, done
    _, final_value, _ = agent(obs[:, None], reset[:, None], carry)
    rows = [jnp.stack(x, 1) for x in outputs]
    rows[3] = jnp.concatenate([rows[3], final_value], 1)
    return tuple(rows)


class Base:
    def __init__(self, cfg):
        self.cfg = cfg
        self.env, self.env_params, self.num_actions, _, _ = self.build_environment(cfg.batch_size)
        self.build_rollout(self.env, self.env_params)
        self.agent, self.policy_train_state = self.build_agent()
        self.buffer, self.buffer_state, self.buffer_add = self.build_buffer()
        self.tokenizer = NS(init_codebook=lambda: jnp.zeros((2, 1)))
        self.world_model_train_state = NS(step=jnp.int32(0), params={"tiny": jnp.ones(1)})
        self.world_model, self.world_model_config = object(), NS(max_tokens=100, tokens_per_block=82)
        self.wm_rollout = fake_imagination

    def learn_world_model(self, rng, step):
        self.calls.append("world_model")
        if getattr(self, "skip_world_model", False):
            return
        self.world_model_train_state.step += 1
        self.codebook_size = jnp.int32(1)
        if getattr(self, "nonfinite_world_model", False):
            self.world_model_train_state.params = {"tiny": jnp.array([jnp.nan])}


def config():
    return NS(seed=11, batch_size=1, rollout_horizon=65, replay_buffer_size=128, burn_in_horizon=2,
              wm_rollout_horizon=4, max_grad_norm=.5,
              ac_config=NS(gamma=.925, ld=.625, tgt_discount=.95, learning_rate=.00045,
                           num_real_epochs=1, num_real_minibatches=1,
                           num_imagination_updates=1, num_imagination_epochs=1),
              wm_config=NS(num_updates=1, num_minibatches=1), token_config=NS(num_updates=1))


def make(mode="attention", output=None):
    def optimize(owner, loss_fn):
        # This fake counts stage invocations without computing gradients or changing weights.
        assert output is None or ((output / "real_rollout.npz").exists() and (output / "event_journal.json").exists())
        owner.calls.append("policy")
        result = loss_fn(owner.agent)
        owner.policy_train_state.step.value += 1
        owner.supervision.append(owner.agent.last_loss_kwargs)
        return result
    def buffer_builder(cfg):
        buffer = Buffer()
        return buffer, None, buffer.add
    cls = make_cycle_trainer(Base,
        policy_builder=lambda cfg, actions, mode: Policy(),
        optimizer_builder=lambda agent, cfg: NS(model=agent, step=NS(value=0)),
        buffer_builder=buffer_builder,
        environment_builder=lambda cfg: (ITCEnv(FakeEnv()), 3, 17, None, None),
        policy_update=optimize, wm_validation=lambda owner, rng: (jnp.float32(.5), {}), allow_fake_cpu=True)
    trainer = cls(config(), mode=mode, capacity=4)
    trainer.calls, trainer.supervision = [], []
    return trainer


@pytest.mark.parametrize("mode", ["b0", "attention"])
def test_complete_fake_component_order_and_optimizer_ownership(tmp_path, mode):
    trainer = make(mode, tmp_path)
    assert trainer.policy_train_state.model is trainer.agent
    result = run_cycle(trainer, tmp_path)
    assert trainer.calls == ["policy", "world_model", "policy"]
    assert result["test_backend"] and result["stage"] == "complete"
    assert result["counters"] == dict(real_policy=1, world_model=1, imagined_policy=1)
    assert trainer.policy_train_state.step.value == 2
    assert int(trainer.world_model_train_state.step) == 1
    assert (tmp_path / "real_rollout.npz").exists() and (tmp_path / "imagined_rollout.npz").exists()
    registry = json.loads((tmp_path / "episode_registry.json").read_text())
    rows = np.load(tmp_path / "real_replay_rows.npz")
    assert registry[str(int(rows["episode_key"][0, 0]))] == "stream0/life0"
    np.testing.assert_array_equal(rows["reset"], trainer.real_rows["resets"])
    if mode != "b0":
        assert trainer.supervision[0]["forecast_targets"] is not None
        assert trainer.supervision[1]["forecast_targets"] is None
        mask = np.asarray(trainer.supervision[1]["memory"]["valid"])
        assert mask[:, :2].any() and not mask[:, 2:].any()
    else:
        assert trainer.supervision == [{}, {}]
    with pytest.raises(RuntimeError, match="unbounded"):
        trainer.train()


def test_known_reset_before_frame_matches_live_hidden_state():
    # Transition one ends life0; observation two begins life1.
    reset = np.array([[True, False, True, False, False]])
    rows = dict(reset=reset, done=np.array([[False, True, False, False, False]]),
                episode_key=np.array([[0, 0, 1, 1, 1]]), life_step=np.array([[0, 1, 0, 1, 2]]))
    validated = replay_resets(rows)
    agent, obs = Policy(), jnp.arange(5)[None, :, None, None, None] * jnp.ones((1, 5, 63, 63, 3)) / 255.
    h = agent.rnn.initialize_carry(1)
    _, _, live = agent(obs, jnp.asarray(reset), h)
    _, _, prefix = agent(obs[:, :3], validated[:, :3], h)
    _, _, replayed = agent(obs[:, 3:], validated[:, 3:], prefix)
    np.testing.assert_allclose(live, replayed, atol=1e-6)
    wrong = dict(rows, reset=rows["done"])
    with pytest.raises(ValueError, match="preceding|life starts"):
        replay_resets(wrong)
    with pytest.raises(ValueError, match="nonnegative"):
        replay_resets(dict(rows, episode_key=np.full((1, 5), -1)))


def test_future_anchor_fails_before_imagined_policy_call():
    trainer = make()
    trainer.initialize_cycle()
    trainer.collect_from_env(jax.random.PRNGKey(0), 65)
    raw = {k: np.asarray(v[:, :7]).copy() for k, v in trainer.buffer_state.items()}
    raw.update(episode_key=np.zeros((1, 7), int), life_step=np.arange(100, 107)[None],
               reset=np.zeros((1, 7), bool), done=np.zeros((1, 7), bool))
    trainer.buffer.sample = lambda state, rng: NS(experience=raw)
    with pytest.raises(ValueError, match="high-water|prefix"):
        trainer.collect_from_wm(jax.random.PRNGKey(1))


@pytest.mark.parametrize("failure", ["skip_world_model", "nonfinite_world_model"])
def test_failed_world_model_gate_preserves_acquisition_and_stops(tmp_path, failure):
    trainer = make(output=tmp_path)
    setattr(trainer, failure, True)
    with pytest.raises((RuntimeError, FloatingPointError)):
        run_cycle(trainer, tmp_path)
    result = json.loads((tmp_path / "status.json").read_text())
    assert result["stage"] == "failed" and result["failed_stage"] == "world_model"
    assert (tmp_path / "event_journal.json").exists()
    assert trainer.calls == ["policy", "world_model"]


def test_public_parameter_roundtrip_preserves_integer_keys(tmp_path):
    template = {0: np.array([1., 2.], np.float32), "head": {3: np.array(5, np.int32)}}
    path = tmp_path / "tiny.flax"
    metadata = save_parameters(path, template)
    restored = serialization.from_bytes(template, path.read_bytes())
    assert set(restored) == {0, "head"} and set(restored["head"]) == {3}
    np.testing.assert_array_equal(restored[0], template[0])
    assert metadata["bytes"] == path.stat().st_size
    with pytest.raises(ValueError, match="unique string"):
        save_parameters(tmp_path / "ambiguous.flax", {0: np.zeros(1), "0": np.zeros(1)})


def test_finite_cap_guard_and_cpu_cli_do_not_construct_source(tmp_path, monkeypatch, capsys):
    with pytest.raises(FloatingPointError):
        finite_tree({"bad": np.array([np.nan])}, "fixture")
    trainer = make()
    trainer.journal.max_archive_bytes = trainer.journal.retained_bytes
    trainer.initialize_cycle()
    with pytest.raises(MemoryError):
        trainer.collect_from_env(jax.random.PRNGKey(0), 65)
    args = ["--source", str(tmp_path), "--out", str(tmp_path / "run")]
    main(args)
    assert "bounded_scheduler_cycle" in capsys.readouterr().out
    monkeypatch.setattr(jax, "devices", lambda: [NS(platform="cpu")])
    with pytest.raises(RuntimeError, match="approved GPU"):
        main(args + ["--execute"])
    assert not (tmp_path / "run").exists()


def test_pinned_boolean_codebook_mask_known_answer():
    # The inspected JAX expression uses boolean multiplication, not a float mask.
    mask = (jnp.arange(4) >= 2) * (-jnp.inf)
    logits = jnp.array([0., 5., -2., -3.]) + mask
    assert bool(jnp.isfinite(logits[:2]).all()) and int(jnp.argmax(logits)) == 1


@pytest.mark.parametrize("module_name", ["train", "mantle_itc_upstream"])
def test_official_base_cannot_bypass_cpu_guard_with_test_injection(monkeypatch, module_name):
    import sys
    class Trainer(Base):
        pass
    Trainer.__module__ = module_name
    monkeypatch.setitem(sys.modules, module_name, NS(_mantle_requires_gpu=True))
    monkeypatch.setattr(jax, "devices", lambda: [NS(platform="cpu")])
    for fake_seam in (False, True):
        cls = make_cycle_trainer(Trainer, policy_builder=lambda *args: pytest.fail("policy constructed"),
                                  allow_fake_cpu=fake_seam)
        with pytest.raises(RuntimeError, match="approved GPU"):
            cls(config())


def test_native_corrected_environment_factory_without_models():
    cls = make_cycle_trainer(Base, allow_fake_cpu=True)
    owner = object.__new__(cls)
    owner.cfg = config()
    env, params, actions, achievements, _ = owner.build_environment(1)
    assert "NoAutoReset" in env._env.name
    assert actions == env.action_space(params).n == 17
    assert env.observation_space(params).shape == (63, 63, 3)
    assert len(achievements) == 22


def test_expanded_world_model_count_fails_before_any_fitting():
    trainer = make()
    trainer.cfg.wm_config.num_updates = 2
    with pytest.raises(ValueError, match="BEFORE fitting"):
        trainer.learn_world_model(jax.random.PRNGKey(0), 0)
    assert trainer.calls == [] and int(trainer.world_model_train_state.step) == 0


def test_terminal_copy_correction_preserves_generated_tokens_at_a_boundary():
    text = "\n".join(f"def {name}(done):\n    {TERMINAL_COPY_OLD}\n    return should_skip\n"
                     for name in ("rollout", "with_actions"))
    corrected, patch = correct_terminal_copy(text)
    assert corrected.replace(TERMINAL_COPY_NEW, TERMINAL_COPY_OLD) == text
    assert patch.count("+    " + TERMINAL_COPY_NEW) == 2
    original, fixed = {}, {}
    exec(text, original)
    exec(corrected, fixed)
    done = jnp.array([0, 1], jnp.int32)
    past, generated = jnp.array([[17], [17]]), jnp.array([[29], [29]])
    np.testing.assert_array_equal(jnp.where(original["rollout"](done), past, generated), [[17], [17]])
    for name in ("rollout", "with_actions"):
        actual = jnp.where(fixed[name](done), past, generated)
        np.testing.assert_array_equal(actual, [[17], [29]])
    with pytest.raises(ValueError, match="two inspected"):
        correct_terminal_copy(text.replace(TERMINAL_COPY_OLD, TERMINAL_COPY_NEW, 1))

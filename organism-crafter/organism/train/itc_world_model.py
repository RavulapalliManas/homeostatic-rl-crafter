"""One bounded corrected-environment ITC scheduler cycle, not a benchmark run.

The official tokenizer and world-model architecture/loss remain unchanged. A
recorded source correction gates token copying with a boolean survival flag.
The default integration profile stays within two streams and 256 transitions.
Only itc_training selects the continuing profile. The estimate below applies
to the integration gate and does not establish a continuing-training envelope.
For the quoted one-stream/96-step gate, plan 12 GiB GPU memory, not a measured
peak. The largest explicit temporary allowance is the tokenizer comparison:
2*21*81*4096*147*4 = 8,193,540,096 bytes, plus its reduction, resident policy/WM,
and a 2 GiB workspace reserve. The 1,710,468-parameter WM uses 6,841,872 bytes
per FP32 copy. This estimate does not cover expanded CLI shapes or benchmarks.
At the gate defaults replay pixels use 512*63*63*3*2 = 12,192,768 bytes. Raw live
archives and their journal each have explicit 64 MiB caps. Parameter snapshots
and their public serialization roundtrip add host copies; they are weights-only
artifacts, not a trainer resume format. GPU allocation uses the existing memory
preflight. Full-model initialization and all real optimizer updates require GPU.

Sources: pinned ITC train.py build_agent/build_buffer/learn_world_model and
Flax v0.10.4 serialization.to_bytes/from_bytes (target-template roundtrip).
"""
import argparse
import copy
from dataclasses import asdict, dataclass
import difflib
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np

from organism.models.event_replay import EventReplayJournal
from organism.train.itc_mantle import advantages, collect_real, forecast_batch, init_collector, replay_memory


@dataclass
class PolicyBatch:
    """Project-owned batch; the inherited unbounded train() is deliberately disabled."""
    data: tuple                 # upstream six arrays: obs/reset/action/logp/adv/target
    initial_h: object
    memory: object = None       # already masked (batch,time,slots); host provenance stays separate
    forecasts: object = None
    forecast_mask: object = None
    source: str = "real"
    anchors: object = None      # host-only (episode names, life steps), packed per learner minibatch


def finite_tree(tree, label):
    for value in jax.tree.leaves(tree):
        if not np.isfinite(np.asarray(value)).all():
            raise FloatingPointError(f"nonfinite {label}")


def counter(value):
    return int(np.asarray(getattr(value, "value", value)))


def replay_resets(experience):
    """Validate recorded resets BEFORE frames; never infer the missing first flag."""
    resets = np.asarray(experience["reset"])
    done = np.asarray(experience["done"])
    keys, steps = (np.asarray(experience[k]) for k in ("episode_key", "life_step"))
    if resets.dtype != bool or done.dtype != bool or resets.shape != done.shape or keys.shape != done.shape or steps.shape != done.shape:
        raise ValueError("replay metadata requires matching boolean boundaries and numeric life/step arrays")
    if not np.issubdtype(keys.dtype, np.integer) or not np.issubdtype(steps.dtype, np.integer) or np.any(steps < 0) or np.any(keys < 0):
        raise ValueError("replay life keys and steps must be nonnegative integers")
    if not np.array_equal(resets[:, 1:], done[:, :-1]):
        raise ValueError("reset-before-frame differs from the preceding transition boundary")
    if np.any(resets != (steps == 0)):
        raise ValueError("reset flags and life starts disagree")
    if np.any((keys[:, 1:] != keys[:, :-1]) != resets[:, 1:]):
        raise ValueError("life identity changes without its recorded reset")
    if np.any(~resets[:, 1:] & (steps[:, 1:] != steps[:, :-1] + 1)):
        raise ValueError("replay steps are not consecutive within a life")
    return jnp.asarray(resets)


def save_parameters(path, template):
    """Public Flax target-template serialization preserves mixed integer keys."""
    from flax import serialization
    # Public state conversion stringifies keys before JAX sorts dictionary keys.
    # Restoring against the original template recovers its integer key types.
    state = serialization.to_state_dict(template)
    finite_tree(state, "parameter artifact")
    payload = serialization.to_bytes(template)
    restored = serialization.from_bytes(template, payload)
    jax.tree.map(np.testing.assert_array_equal, state, serialization.to_state_dict(restored))
    with Path(path).open("xb") as stream:
        stream.write(payload)
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                format="flax.serialization.to_bytes/from_bytes with target template")


def _json(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


TERMINAL_COPY_OLD = "should_skip = ~done[:, None]"
TERMINAL_COPY_NEW = "should_skip = (done[:, None] == 0)"


def correct_terminal_copy(text):
    """Correct exactly the two inspected statements in the pinned source.

    Categorical done is integer. Its bitwise inverse stays nonzero for both
    classes, allowing old visual tokens into a predicted new life. Equality
    preserves copying on survival and keeps generated tokens after termination.
    The released source file stays intact; the executed copy and diff are saved.
    """
    if text.count(TERMINAL_COPY_OLD) != 2:
        raise ValueError("terminal-copy source differs from the two inspected statements")
    corrected = text.replace(TERMINAL_COPY_OLD, TERMINAL_COPY_NEW)
    patch = "".join(difflib.unified_diff(text.splitlines(True), corrected.splitlines(True),
                    fromfile="pinned/crafter_and_craftax/train.py", tofile="corrected/train.py"))
    return corrected, patch


def load_upstream(source, *, capture_dir=None):
    """Load a recorded corrected copy of the pinned Trainer without construction."""
    from organism.models.itc_mantle import ITC_PIN
    root = Path(source).resolve()
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != ITC_PIN:
        raise ValueError("ITC revision differs from the inspected pin")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "crafter_and_craftax"]).returncode:
        raise ValueError("ITC source has local modifications")
    project = root / "crafter_and_craftax"
    for name in ("train", "configs", "nets", "env", "utils"):
        module = sys.modules.get(name)
        if module is None:
            continue
        paths = list(getattr(module, "__path__", ()))
        origin = getattr(module, "__file__", None)
        paths += [] if origin is None else [origin]
        if any(not Path(p).resolve().is_relative_to(project) for p in paths):
            raise RuntimeError(f"module {name} already belongs to another source")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project))
    original = (project / "train.py").read_text()
    executed, patch = correct_terminal_copy(original)
    information = dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                       executed_sha256=hashlib.sha256(executed.encode()).hexdigest(),
                       correction="boolean survival mask for copied visual tokens",
                       changed_statements=2, patch=patch)
    name = "mantle_itc_upstream"
    cached = sys.modules.get(name)
    if cached is not None:
        recorded = getattr(cached, "_mantle_source_info", {})
        if any(recorded.get(key) != value for key, value in information.items()):
            raise RuntimeError("corrected Trainer namespace belongs to a different source")
    filename = "<mantle-itc-corrected>"
    if capture_dir is not None:
        destination = Path(capture_dir)
        filename = str(destination / "upstream_train_executed.py")
        with Path(filename).open("x") as stream:
            stream.write(executed)
        with (destination / "upstream_terminal_copy.patch").open("x") as stream:
            stream.write(patch)
        information["executed_source_file"] = "upstream_train_executed.py"
    if cached is not None:
        cached._mantle_source_info = information
        return cached
    module = types.ModuleType(name)
    module.__file__ = filename
    module._mantle_requires_gpu = True
    sys.modules[name] = module
    try:
        exec(compile(executed, filename, "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    module._mantle_source_info = information
    return module


def make_cycle_trainer(base, *, policy_builder=None, optimizer_builder=None,
                       buffer_builder=None, environment_builder=None, policy_update=None,
                       wm_validation=None, allow_fake_cpu=False):
    """Build a source-owning subclass; injected tiny components are test-only.

    CPU tests never instantiate the official Trainer or real optimizers. The
    default path wraps the policy BEFORE nnx.Optimizer, preserving model identity.
    """
    injected = any(x is not None for x in (policy_builder, optimizer_builder, buffer_builder,
                                          environment_builder, policy_update, wm_validation))
    official_base = any((cls.__module__ == "train" and cls.__name__ == "Trainer")
                       or getattr(sys.modules.get(cls.__module__), "_mantle_requires_gpu", False)
                       for cls in base.__mro__)

    class CycleTrainer(base):
        def __init__(self, cfg, *, mode="attention", capacity=256, byte_cap=64 * 1024 ** 2,
                     profile="integration", journal_byte_cap=None, policy_microbatch=1,
                     wm_microbatch=None):
            if not any(d.platform == "gpu" for d in jax.devices()) and (not allow_fake_cpu or official_base):
                raise RuntimeError("full ITC construction requires an approved GPU")
            if official_base and allow_fake_cpu:
                raise ValueError("the explicit fake-CPU seam cannot wrap the official Trainer")
            if injected and not allow_fake_cpu:
                raise ValueError("test injections require an explicit fake-base CPU seam")
            if profile not in ("integration", "continuing"):
                raise ValueError("unknown training profile")
            continuing = profile == "continuing"
            if (mode not in ("b0", "attention", "static", "dynamic") or not 1 <= cfg.batch_size <= (48 if continuing else 2)
                    or not 65 <= cfg.rollout_horizon <= 256 or not 2 <= capacity <= 256
                    or cfg.replay_buffer_size > (128000 if continuing else 512)
                    or cfg.replay_buffer_size < cfg.batch_size * cfg.rollout_horizon):
                raise ValueError("stream count, horizon, slots or replay capacity violate the selected profile")
            counts = (cfg.ac_config.num_real_epochs, cfg.ac_config.num_real_minibatches,
                      cfg.ac_config.num_imagination_updates, cfg.ac_config.num_imagination_epochs,
                      cfg.token_config.num_updates, cfg.wm_config.num_updates, cfg.wm_config.num_minibatches)
            if ((any(type(n) is not int or n < 1 for n in counts) if continuing else any(n != 1 for n in counts))
                    or not 1 <= cfg.wm_rollout_horizon <= 20
                    or not 1 <= cfg.burn_in_horizon <= 5 or type(byte_cap) is not int
                    or not 0 < byte_cap <= 64 * 1024 ** 2):
                raise ValueError("schedule, horizons or live archive violate the selected profile")
            if continuing and (cfg.batch_size % cfg.ac_config.num_real_minibatches
                               or cfg.batch_size % cfg.wm_config.num_minibatches):
                raise ValueError("source optimizer minibatches must divide the stream batch")
            wm_microbatch = cfg.batch_size // cfg.wm_config.num_minibatches if wm_microbatch is None else wm_microbatch
            if type(policy_microbatch) is not int or not 1 <= policy_microbatch <= cfg.batch_size or type(wm_microbatch) is not int or not 1 <= wm_microbatch <= cfg.batch_size:
                raise ValueError("gradient microbatches must lie within the stream batch")
            journal_byte_cap = byte_cap if journal_byte_cap is None else journal_byte_cap
            if type(journal_byte_cap) is not int or not 0 < journal_byte_cap <= (16 * 1024 ** 3 if continuing else 64 * 1024 ** 2):
                raise ValueError("journal cap exceeds its declared profile")
            self.profile, self.policy_microbatch, self.wm_microbatch = profile, policy_microbatch, wm_microbatch
            self.mode, self.capacity, self.byte_cap = mode, capacity, byte_cap
            self.journal = EventReplayJournal(max_archive_bytes=journal_byte_cap)
            self.episode_names, self.episode_keys = {}, {}
            self.next_episode_key, self.pending_views = 0, False
            self.test_backend = allow_fake_cpu
            super().__init__(cfg)
            if self.policy_train_state.model is not self.agent:
                raise RuntimeError("policy optimizer does not own the wrapped agent")

        def train(self):
            raise RuntimeError("unbounded inherited train is disabled; use run_cycle")

        def build_rollout(self, env, params):
            return None  # Real collection uses the existing bounded host collector.

        def build_environment(self, batch_size):
            if environment_builder is not None:
                return environment_builder(self.cfg)
            from organism.envs.itc import make_itc_env
            from craftax.craftax_classic.constants import Achievement, Action
            env = make_itc_env()
            params = env.default_params
            return env, params, env.action_space(params).n, Achievement, Action

        def build_agent(self):
            if policy_builder is not None:
                agent = policy_builder(self.cfg, self.num_actions, self.mode)
            else:
                from flax import nnx
                from organism.models.itc_mantle import ITCMantleAgent
                agent_class = sys.modules[base.__module__].Agent
                backbone = agent_class(num_actions=self.num_actions, resize=False,
                    ac_params=self.cfg.ac_config.params, rngs=nnx.Rngs(self.cfg.seed))
                agent = backbone if self.mode == "b0" else ITCMantleAgent(
                    backbone, mode=self.mode, rngs=nnx.Rngs(self.cfg.seed + 1))
            if optimizer_builder is not None:
                optimizer = optimizer_builder(agent, self.cfg)
            else:
                from flax import nnx
                import optax
                optimizer = nnx.Optimizer(agent, optax.chain(optax.clip_by_global_norm(self.cfg.max_grad_norm),
                    optax.adam(self.cfg.ac_config.learning_rate, eps=1e-5)))
            return agent, optimizer

        def build_world_model(self, rng):
            if self.profile != "continuing":
                return super().build_world_model(rng)
            # Batch size does not enter a learned parameter shape in the pinned
            # architecture. Keep the original PRNG split and restore the config.
            batch = self.cfg.batch_size
            try:
                self.cfg.batch_size = 1
                result = super().build_world_model(rng)
                if not self.test_backend:
                    from organism.train.itc_training import verify_wm_initialization
                    self.wm_initialization_check = verify_wm_initialization(result[0], result[1],
                        jax.random.split(rng)[1], result[3].max_tokens)
                return result
            finally:
                self.cfg.batch_size = batch

        def build_tokenizer(self):
            tokenizer, state = super().build_tokenizer()
            if self.profile == "continuing":
                from organism.train.itc_training import FrameTokenizer
                tokenizer = FrameTokenizer(tokenizer)
            return tokenizer, state

        def build_buffer(self):
            if buffer_builder is not None:
                return buffer_builder(self.cfg)
            import flashbax as fbx
            length = max(self.cfg.wm_rollout_horizon + 1, self.cfg.burn_in_horizon)
            buffer = fbx.make_trajectory_buffer(add_batch_size=self.cfg.batch_size,
                sample_batch_size=self.cfg.batch_size, sample_sequence_length=length,
                period=1, min_length_time_axis=length, max_size=self.cfg.replay_buffer_size)
            state = buffer.init(dict(obs=jnp.zeros((63, 63, 3), jnp.float16), action=jnp.uint8(0),
                reward=jnp.float16(0), done=jnp.bool_(False), reset=jnp.bool_(False),
                episode_key=jnp.int32(0), life_step=jnp.int32(0)))
            return buffer, state, jax.jit(buffer.add, donate_argnums=(0,))

        def initialize_cycle(self):
            if self.profile == "continuing" and hasattr(self, "collector"):
                raise RuntimeError("continuing state was already initialized")
            self.rng = jax.random.PRNGKey(self.cfg.seed)
            kwargs = dict(max_envs=48) if self.profile == "continuing" else {}
            self.collector = init_collector(self.agent, self.env, self.env_params,
                num_envs=self.cfg.batch_size, seed=self.cfg.seed, capacity=self.capacity,
                max_archive_bytes=self.byte_cap, **kwargs)
            self.codebook, self.codebook_size = self.tokenizer.init_codebook(), jnp.int32(0)
            self.tgt_mean, self.tgt_std, self.debiasing = 0., 0., 0.

        def _denormalize(self, value):
            scale = max(float(self.tgt_std) / max(float(self.debiasing), .1), .1)
            return value * scale + float(self.tgt_mean) / max(float(self.debiasing), .01)

        def collect_from_env(self, rollout_rng, step):
            from flax import nnx
            from organism.train.itc_mantle import _infer
            kwargs = {}
            if self.profile == "continuing":
                from organism.train.itc_batches import grouped_infer, pack_groups
                infer = grouped_infer
                def builder(journal, state):
                    names = [[m.episode_id] for m in state["memories"]]
                    return pack_groups(journal, names, state["life_steps"][:, None],
                                       self.capacity, table_rows=4096)
                kwargs["memory_builder"] = builder
            else:
                infer = _infer
            if not self.test_backend:
                if not hasattr(self, "_collection_infer"):
                    self._collection_infer = nnx.jit(infer)
                infer = self._collection_infer
            self.real_rows = collect_real(self.agent, self.env, self.env_params, self.journal,
                self.collector, steps=self.cfg.rollout_horizon, memory_enabled=self.mode != "b0", policy=infer, **kwargs)
            raw = self.real_rows
            numeric = np.zeros(raw["steps"].shape, np.int32)
            for index in np.ndindex(numeric.shape):
                name = str(raw["episode_ids"][index])
                if name not in self.episode_keys:
                    key = self.next_episode_key
                    self.next_episode_key += 1
                    if key > np.iinfo(np.int32).max:
                        raise OverflowError("life identity exceeded replay's int32 key range")
                    self.episode_keys[name], self.episode_names[key] = key, name
                numeric[index] = self.episode_keys[name]
            rows = dict(obs=jnp.asarray(raw["obs"], jnp.float16), action=jnp.asarray(raw["actions"], jnp.uint8),
                reward=jnp.asarray(raw["rewards"], jnp.float16), done=jnp.asarray(raw["done"]),
                reset=jnp.asarray(raw["resets"]), episode_key=jnp.asarray(numeric), life_step=jnp.asarray(raw["steps"], jnp.int32))
            replay_resets(rows)
            self.real_replay_rows = rows
            self.buffer_state = self.buffer_add(self.buffer_state, rows)
            values = dict(raw, values=self._denormalize(raw["values"]),
                last_value=self._denormalize(raw["last_value"]), terminal_values=self._denormalize(raw["terminal_values"]))
            adv, target = advantages(values, self.cfg.ac_config.gamma, self.cfg.ac_config.ld)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            memory = None if self.mode == "b0" or self.profile == "continuing" else replay_memory(raw, self.journal, self.capacity)
            forecasts, mask = forecast_batch(raw)
            data = tuple(jnp.asarray(x) for x in (raw["obs"], raw["resets"], raw["actions"], raw["log_probs"], adv, target))
            anchors = (raw["episode_ids"], raw["steps"]) if self.profile == "continuing" else None
            return PolicyBatch(data, jnp.asarray(raw["h0"]), memory, forecasts, mask, "real", anchors)

        def learn_policy(self, batch, n_epochs, n_minibatches):
            if self.profile == "continuing":
                from organism.train.itc_training import learn_policy
                return learn_policy(self, batch, n_epochs, n_minibatches, policy_update=policy_update)
            from flax import nnx
            import optax
            if n_epochs != 1 or n_minibatches != 1:
                raise ValueError("this bounded cycle requires one epoch and one minibatch per policy stage")
            if self.policy_train_state.model is not self.agent:
                raise RuntimeError("optimizer model ownership changed")
            obs, reset, action, logp, adv, target = batch.data
            self.tgt_mean = self.cfg.ac_config.tgt_discount * self.tgt_mean + (1-self.cfg.ac_config.tgt_discount)*target.mean()
            self.tgt_std = self.cfg.ac_config.tgt_discount * self.tgt_std + (1-self.cfg.ac_config.tgt_discount)*target.std()
            self.debiasing = self.cfg.ac_config.tgt_discount*self.debiasing + (1-self.cfg.ac_config.tgt_discount)
            target = (target-self.tgt_mean/jnp.maximum(self.debiasing, 1e-2))/jnp.maximum(self.tgt_std/jnp.maximum(self.debiasing, 1e-1), 1e-1)
            kwargs = {} if self.mode == "b0" else dict(memory=batch.memory,
                forecast_targets=batch.forecasts, forecast_mask=batch.forecast_mask)
            def loss_fn(model):
                return model.loss(obs, reset, batch.initial_h, action, logp, adv, target, **kwargs)
            before = counter(self.policy_train_state.step)
            if policy_update is not None:
                loss, metrics = policy_update(self, loss_fn)
            else:
                (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(self.agent)
                finite_tree((loss, metrics, grads), "policy loss/metrics/gradients")
                self.policy_train_state.update(grads=grads)
                metrics = dict(metrics, gradient_norm=optax.global_norm(grads))
                finite_tree(nnx.state(self.agent, nnx.Param), "updated policy parameters")
            finite_tree((loss, metrics), "policy diagnostics")
            after = counter(self.policy_train_state.step)
            if after != before + 1:
                raise RuntimeError("policy optimizer step did not increment exactly once")
            return dict(loss=float(loss), before=before, after=after,
                        metrics={k: float(jnp.mean(v)) for k, v in metrics.items()})

        def learn_world_model(self, rng, step):
            if self.profile == "continuing":
                from organism.train.itc_training import learn_world_model
                return learn_world_model(self, rng, step)
            before = counter(self.world_model_train_state.step)
            expected = self.cfg.wm_config.num_updates * self.cfg.wm_config.num_minibatches
            if expected != 1 or self.cfg.token_config.num_updates != 1:
                raise ValueError("world-model gate rejects expanded update counts BEFORE fitting")
            super().learn_world_model(rng, step)
            after = counter(self.world_model_train_state.step)
            if after != before + expected or counter(self.codebook_size) <= 0:
                raise RuntimeError("world-model update count or learned tokenizer codebook failed its gate")
            finite_tree((self.world_model_train_state.params, self.codebook), "world-model/tokenizer state")
            if wm_validation is not None:
                loss, metrics = wm_validation(self, rng)
            else:
                sample = self.buffer.sample(self.buffer_state, rng).experience
                obs = jnp.asarray(sample["obs"], jnp.float32)
                ids = self.tokenizer(obs, self.codebook)
                tokens = jnp.concatenate([ids, sample["action"][..., None].astype(jnp.int32)], -1).reshape(obs.shape[0], -1)
                loss, metrics = self.wm_loss_fn(self.world_model_train_state.params, self.world_model, rng,
                    tokens, sample["reward"][:, :-1].astype(jnp.float32), sample["done"][:, :-1].astype(jnp.int32))
            finite_tree((loss, metrics), "post-update world-model validation loss")
            return dict(before=before, after=after, codebook_size=counter(self.codebook_size),
                        post_update_validation_loss=float(loss), validation_forward_calls=1)

        def collect_from_wm(self, rng, wm_rollout=None):
            from organism.models.itc_mantle import pack_memory
            from organism.models.imagined_memory import FactualBankPolicy, mask_factual_banks
            from organism.train.itc_batches import grouped_infer, pack_groups
            rng, sample_rng = jax.random.split(rng)
            experience = self.buffer.sample(self.buffer_state, sample_rng).experience
            resets = replay_resets(experience)
            obs = jnp.asarray(experience["obs"], jnp.float32)
            burn = self.cfg.burn_in_horizon
            if not 1 <= burn < obs.shape[1]:
                raise ValueError("burn-in must leave a sampled starting observation")
            names = np.asarray([[self.episode_names[int(k)] for k in row] for row in np.asarray(experience["episode_key"])])
            steps = np.asarray(experience["life_step"])
            h = self.agent.rnn.initialize_carry(self.cfg.batch_size)
            pack = pack_groups if self.profile == "continuing" else pack_memory
            kwargs = dict(group_size=8, table_rows=4096) if self.profile == "continuing" else {}
            memory = None if self.mode == "b0" else pack(self.journal, names[:, :burn], steps[:, :burn], self.capacity, **kwargs)
            if self.profile == "continuing" and not self.test_backend:
                from flax import nnx
                if not hasattr(self, "_burn_infer"):
                    self._burn_infer = nnx.jit(grouped_infer)
                call = self._burn_infer(self.agent, obs[:, :burn], resets[:, :burn], h, memory)
            else:
                call = grouped_infer(self.agent, obs[:, :burn], resets[:, :burn], h, memory)
            initial_h = call[2]
            initial_reset, current_obs = resets[:, burn], obs[:, burn]
            groups = None
            if self.mode == "b0":
                view, carry = self.agent, initial_h
            else:
                kwargs = dict(table_rows=4096) if self.profile == "continuing" else {}
                packed = pack(self.journal, names[:, burn:burn+1], steps[:, burn:burn+1], self.capacity, **kwargs)
                groups = packed if self.profile == "continuing" else (packed,)
                view = FactualBankPolicy(self.agent, groups)
                carry = view.initial_carry(initial_h)
            rollout = self.wm_rollout if wm_rollout is None else wm_rollout
            imagined_obs, action, logp, value, reward, done = rollout(view, carry, current_obs,
                initial_reset.astype(jnp.int32), self.world_model, self.world_model_train_state.params,
                self.tokenizer, self.codebook, self.codebook_size, self.cfg.wm_rollout_horizon,
                self.world_model_config.max_tokens, self.world_model_config.tokens_per_block, rng)
            finite_tree((imagined_obs, action, logp, value, reward, done), "imagined source rows")
            reset = jnp.concatenate([initial_reset[:, None], done[:, :-1]], 1).astype(bool)
            banks = None if groups is None else mask_factual_banks(groups, reset, jnp.ones(self.cfg.batch_size, bool))[0]
            if banks is not None and self.profile == "integration":
                banks = banks[0]
            # There are no observed future labels for trajectories generated here.
            self.imagined_rows = dict(obs=np.asarray(imagined_obs), actions=np.asarray(action), log_probs=np.asarray(logp),
                values=np.asarray(value), rewards=np.asarray(reward), done=np.asarray(done), resets=np.asarray(reset),
                source_episode_key=np.asarray(experience["episode_key"]), source_life_step=steps,
                source_reset=np.asarray(resets),
                forecast_supervision="none; generated trajectory is not observed evidence")
            physical = self._denormalize(np.asarray(value))
            # Model-predicted done has no verified pure-time-cap classification.
            fake = dict(rewards=np.asarray(reward), values=physical[:, :-1], done=np.asarray(done, bool),
                truncated=np.zeros_like(done, bool), terminal_values=np.zeros_like(reward), last_value=physical[:, -1])
            adv, target = advantages(fake, self.cfg.ac_config.gamma, self.cfg.ac_config.ld)
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            return PolicyBatch((imagined_obs, reset, action, logp, jnp.asarray(adv), jnp.asarray(target)),
                               initial_h, banks, source="imagined")

    return CycleTrainer


def run_cycle(trainer, output, *, save_state=None):
    """Execute the actual component schedule; any exception records failure and stops."""
    output = Path(output)
    status = dict(purpose="bounded_scheduler_cycle", test_backend=trainer.test_backend, exact_resume=False,
                  stage="initializing", counters=dict(real_policy=0, world_model=0, imagined_policy=0))
    def record(stage):
        status["stage"] = stage
        _json(output / "status.json", status)
    try:
        trainer.initialize_cycle()
        record("real_collection")
        key = jax.random.PRNGKey(trainer.cfg.seed + 100)
        real = trainer.collect_from_env(key, trainer.cfg.batch_size * trainer.cfg.rollout_horizon)
        np.savez_compressed(output / "real_rollout.npz", **trainer.real_rows,
                            forecast_targets=np.asarray(real.forecasts), forecast_mask=np.asarray(real.forecast_mask))
        np.savez_compressed(output / "real_replay_rows.npz", **jax.device_get(trainer.real_replay_rows))
        _json(output / "episode_registry.json", trainer.episode_names)
        _json(output / "event_journal.json", trainer.journal.to_dict())
        record("acquisition_saved")
        record("real_policy")
        status["real_policy"] = trainer.learn_policy(real, 1, 1)
        status["counters"]["real_policy"] = 1
        if save_state is not None:
            save_state(trainer, output, "after_real")
        record("world_model")
        status["world_model"] = trainer.learn_world_model(jax.random.fold_in(key, 1), 0)
        status["counters"]["world_model"] = 1
        if save_state is not None:
            save_state(trainer, output, "after_world_model")
        record("imagined_collection")
        imagined = trainer.collect_from_wm(jax.random.fold_in(key, 2))
        source = dict(trainer.imagined_rows)
        source.pop("forecast_supervision")
        np.savez_compressed(output / "imagined_rollout.npz", **source)
        if imagined.memory is not None:
            np.savez_compressed(output / "imagined_banks.npz", **jax.device_get(imagined.memory))
        record("imagined_policy")
        status["imagined_policy"] = trainer.learn_policy(imagined, 1, 1)
        status["counters"]["imagined_policy"] = 1
        if save_state is not None:
            save_state(trainer, output, "after_imagined")
        record("complete")
    except BaseException as error:
        status.update(failed_stage=status["stage"], error_type=type(error).__name__, error=str(error),
                      unconfirmed_partial_updates_in_failed_stage=True)
        record("failed")
        raise
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("b0", "attention", "static", "dynamic"), default="attention")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not 65 <= args.steps <= 256 or not 1 <= args.num_envs <= 2 or not 2 <= args.capacity <= 256:
        parser.error("bounded cycle requires65..256 steps,1..2 streams and2..256 slots")
    specification = dict(purpose="bounded_scheduler_cycle", exact_resume=False, mode=args.mode,
        steps=args.steps, streams=args.num_envs, capacity=args.capacity, seed=args.seed,
        schedule_overrides=dict(real_epochs=1, real_minibatches=1, tokenizer_updates=1,
            world_model_updates=1, world_model_minibatches=1, imagination_updates=1,
            imagination_epochs=1, replay_rows=512, warmup_interactions=0),
        world_model_architecture="unchanged pinned ITC",
        token_generation="pinned ITC with recorded terminal-copy mask correction")
    if not args.execute:
        print(json.dumps(specification, indent=2))
        return
    from organism.train.itc_mantle import gpu_memory_preflight
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError("full-cycle construction requires exactly one approved GPU")
    specification["memory_before"] = gpu_memory_preflight(devices[0])
    args.out.mkdir(parents=True, exist_ok=False)
    _json(args.out / "status.json", dict(stage="imports", exact_resume=False))
    try:
        upstream = load_upstream(args.source, capture_dir=args.out)
        specification["upstream_source"] = upstream._mantle_source_info
        import yaml
        cfg = copy.deepcopy(upstream.TrainConfig())
        def apply(obj, values):
            for key, value in values.items():
                apply(getattr(obj, key), value) if isinstance(value, dict) else setattr(obj, key, value)
        apply(cfg, yaml.safe_load((args.source / "crafter_and_craftax/config/itc.yaml").read_text()))
        cfg.seed, cfg.batch_size, cfg.rollout_horizon = args.seed, args.num_envs, args.steps
        cfg.total_env_interactions = args.steps * args.num_envs
        cfg.replay_buffer_size, cfg.warmup_interactions, cfg.ckpt_path, cfg.restore_ckpt_path = 512, 0, None, None
        cfg.ac_config.num_real_epochs = cfg.ac_config.num_real_minibatches = 1
        cfg.ac_config.num_imagination_updates = cfg.ac_config.num_imagination_epochs = 1
        cfg.token_config.num_updates = cfg.wm_config.num_updates = cfg.wm_config.num_minibatches = 1
        cfg.wandb_config.enable = False
        specification.update(resolved_config=asdict(cfg),
            versions={p: importlib.metadata.version(p) for p in ("jax", "flax", "craftax", "flashbax", "transformers", "ott-jax")},
            source_revision=subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip(),
            source_hashes={str(p.relative_to(Path(__file__).parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).parents[2].rglob("*.py")})
        _json(args.out / "config.json", specification)
        _json(args.out / "status.json", dict(stage="constructing", exact_resume=False))
        trainer = make_cycle_trainer(upstream.Trainer)(cfg, mode=args.mode, capacity=args.capacity)
        def snapshots(owner, directory, prefix):
            from flax import nnx
            if prefix == "after_world_model":
                files = {"world_model": owner.world_model_train_state.params,
                         "codebook": dict(codes=owner.codebook, size=owner.codebook_size)}
                references = dict(policy="after_real_policy.flax")
            else:
                files = {"policy": nnx.state(owner.agent, nnx.Param).to_pure_dict()}
                references = (dict(world_model="after_world_model_world_model.flax",
                                   codebook="after_world_model_codebook.flax") if prefix == "after_imagined"
                              else dict(world_model="initialization seed/source; saved after its update"))
            metadata = {name: save_parameters(directory / f"{prefix}_{name}.flax", template)
                        for name, template in files.items()}
            metadata["unchanged_component_references"] = references
            _json(directory / f"{prefix}_parameters.json", metadata)
        started = time.time()
        result = run_cycle(trainer, args.out, save_state=snapshots)
        result.update(seconds=time.time()-started, memory_after=devices[0].memory_stats())
        _json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2))
    except BaseException as error:
        status = json.loads((args.out / "status.json").read_text())
        if status.get("stage") != "failed":
            status.update(failed_stage=status.get("stage"), stage="failed", error_type=type(error).__name__, error=str(error))
            _json(args.out / "status.json", status)
        raise


if __name__ == "__main__":
    main()

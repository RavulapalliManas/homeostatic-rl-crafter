"""Continuing corrected ITC training with causal factual replay.

The integration gate remains in itc_world_model. This entrypoint selects its
continuing profile, initializes run state once, and uses the pinned schedules.
Weights-only snapshots do not implement trainer resume. Dry run is the default.

Production planning envelope: 34 GiB GPU and 24 GiB host, not a measured peak.
Replay pixels need 127968*63*63*3*2 = 3,047,429,952 bytes. A score/probability
tensor needs 16*8*1640*1640*4 = 1,377,075,200 bytes. Allow six such tensors per
layer across three layers, plus replay, policy/optimizer copies and workspace.
Compiled gradient accounting must pass before its first execution. Raw factual
history caps at 4 GiB; each of 48 live archives caps at 64 MiB. Shared immutable
records avoid duplicating those payloads. Tenfold input growth fails the caps.
"""
import argparse
import base64
import copy
from dataclasses import asdict
import functools
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from organism.train.itc_world_model import _json, counter, load_upstream, make_cycle_trainer, save_parameters


class FrameTokenizer:
    """Bound independent argmin calls; retain the source's codebook-update order."""
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    @functools.partial(jax.jit, static_argnums=(0,))
    def __call__(self, observations, codebook):
        leading = observations.shape[:-3]
        frames = observations.reshape((-1,) + observations.shape[-3:])
        tokens = jax.lax.map(lambda frame: self.original(frame[None], codebook)[0], frames)
        return tokens.reshape(leading + tokens.shape[-1:])


@jax.jit
def _finite(tree):
    return jnp.stack([jnp.isfinite(x).all() for x in jax.tree.leaves(tree)]).all()


def check_finite(tree, label):
    if not bool(_finite(tree)):
        raise FloatingPointError("nonfinite " + label)


def check_training_deadline(owner):
    """Cooperative stage/update checks; the caller also needs a hard timeout."""
    deadline = getattr(owner, "training_deadline", None)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("training deadline reached; preserve the completed work")


def budget_plan(requested, batch, horizon):
    if any(type(n) is not int or n < 1 for n in (requested, batch, horizon)):
        raise ValueError("budget, streams and horizon must be positive integers")
    round_size = batch * horizon
    cycles, remainder = divmod(requested, round_size)
    if not cycles:
        raise ValueError("requested budget cannot fill one configured collection round")
    return dict(requested_interactions=requested, resolved_interactions=cycles * round_size,
                unspent_interactions=remainder, round_size=round_size, cycles=cycles,
                budget_policy="explicit floor to complete parallel rounds")


def verify_wm_initialization(model, reference, key, length):
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("actual world-model initialization calibration requires GPU")
    candidate = model.init_weights(key, (2, length))
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(reference), jax.device_get(candidate))
    digest = hashlib.sha256()
    for value in jax.tree.leaves(reference):
        digest.update(np.asarray(value).tobytes())
    return dict(batches=[1, 2], equal_parameters=True, parameter_sha256=digest.hexdigest())


def learn_policy(owner, batch, epochs, minibatches, *, policy_update=None):
    """One normalization update and optimizer application per source minibatch."""
    from flax import nnx
    import optax
    from organism.train.itc_batches import accumulate_policy_gradients, pack_groups, row_memory
    size = batch.data[0].shape[0]
    if type(epochs) is not int or type(minibatches) is not int or epochs < 1 or minibatches < 1 or size % minibatches:
        raise ValueError("policy schedule must divide complete batch rows")
    if owner.policy_train_state.model is not owner.agent:
        raise RuntimeError("optimizer lost the wrapped policy")
    before, logs = counter(owner.policy_train_state.step), []
    width = size // minibatches
    for _ in range(epochs):
        for start in range(0, size, width):
            check_training_deadline(owner)
            end = start + width
            data = [x[start:end] for x in batch.data]
            target = data[-1]
            discount = owner.cfg.ac_config.tgt_discount
            owner.tgt_mean = discount * owner.tgt_mean + (1-discount) * target.mean()
            owner.tgt_std = discount * owner.tgt_std + (1-discount) * target.std()
            owner.debiasing = discount * owner.debiasing + (1-discount)
            data[-1] = (target-owner.tgt_mean/jnp.maximum(owner.debiasing, .01))/jnp.maximum(owner.tgt_std/jnp.maximum(owner.debiasing, .1), .1)
            memory = None
            if owner.mode != "b0":
                if batch.anchors is not None:
                    names, steps = batch.anchors
                    memory = pack_groups(owner.journal, names[start:end], steps[start:end], owner.capacity)
                else:
                    memory = tuple(row_memory(batch.memory, row) for row in range(start, end))
            targets = None if batch.forecasts is None else batch.forecasts[start:end]
            masks = None if batch.forecast_mask is None else batch.forecast_mask[start:end]
            hidden = batch.initial_h[start:end]
            if policy_update is not None:
                kwargs = {} if owner.mode == "b0" else dict(memory=memory, forecast_targets=targets, forecast_mask=masks)
                loss, metrics = policy_update(owner, lambda model: model.loss(*data[:2], hidden, *data[2:], **kwargs))
            else:
                (loss, metrics), grads = accumulate_policy_gradients(owner.agent, tuple(data), hidden,
                    memory=memory, forecast_targets=targets if owner.mode != "b0" else None,
                    forecast_mask=masks if owner.mode != "b0" else None,
                    microbatch=min(width, owner.policy_microbatch))
                check_finite((loss, metrics, grads), "policy loss/metrics/gradients")
                owner.policy_train_state.update(grads=grads)
                check_finite(nnx.state(owner.agent, nnx.Param), "updated policy parameters")
                metrics = dict(metrics, gradient_norm=optax.global_norm(grads))
            check_finite((loss, metrics), "policy diagnostics")
            if hasattr(owner, "record_update"):
                owner.record_update(dict(component="policy", step=counter(owner.policy_train_state.step), loss=float(loss)))
            logs.append(dict(loss=float(loss), **{k: float(jnp.mean(v)) for k, v in metrics.items()}))
    after = counter(owner.policy_train_state.step)
    if after != before + epochs * minibatches:
        raise RuntimeError("policy optimizer count differs from the configured minibatches")
    return dict(before=before, after=after, optimizer_updates=after-before,
                loss=float(np.mean([row["loss"] for row in logs])), minibatches=logs)


@functools.partial(jax.jit, static_argnums=(1, 2))
def _wm_gradient(params, model, loss_fn, key, tokens, rewards, done):
    return jax.value_and_grad(loss_fn, has_aux=True)(params, model, key, tokens, rewards, done)


def compiled_memory_plan(analysis, allocator, reserve=2 * 1024 ** 3):
    if analysis is None or allocator.get("bytes_limit") is None or allocator.get("bytes_in_use") is None:
        raise RuntimeError("compiled memory and allocator accounting are required before world-model gradients")
    workspace = int(analysis.temp_size_in_bytes) + int(analysis.output_size_in_bytes)
    required = int(allocator["bytes_in_use"]) + workspace + reserve
    result = dict(resident_bytes=int(allocator["bytes_in_use"]), workspace_and_outputs=workspace,
                  reserve_bytes=reserve, required_bytes=required, allocator_limit=int(allocator["bytes_limit"]))
    if required > result["allocator_limit"]:
        raise MemoryError("compiled world-model gradient exceeds allocator quota: " + json.dumps(result))
    return result


def wm_gradients(params, model, loss_fn, key, tokens, rewards, done, microbatch, memory_guard=None):
    """Row-weighted source mean loss; dropout draws are explicitly partitioned."""
    batch = tokens.shape[0]
    if type(microbatch) is not int or not 1 <= microbatch <= batch:
        raise ValueError("invalid world-model gradient microbatch")
    gradients, losses, metrics_sum = None, jnp.float32(0), None
    for start in range(0, batch, microbatch):
        end = min(start + microbatch, batch)
        draw = key if microbatch >= batch else jax.random.fold_in(key, start)
        if memory_guard is not None:
            memory_guard(params, model, loss_fn, draw, tokens[start:end], rewards[start:end], done[start:end])
        (loss, metrics), grad = _wm_gradient(params, model, loss_fn, draw,
            tokens[start:end], rewards[start:end], done[start:end])
        check_finite((loss, metrics, grad), "world-model loss/metrics/gradients")
        weight = (end-start)/batch
        weighted = jax.tree.map(lambda x: x * weight, grad)
        gradients = weighted if gradients is None else jax.tree.map(jnp.add, gradients, weighted)
        jax.block_until_ready(gradients)
        del grad, weighted
        weighted_metrics = jax.tree.map(lambda x: x * weight, metrics)
        metrics_sum = weighted_metrics if metrics_sum is None else jax.tree.map(jnp.add, metrics_sum, weighted_metrics)
        losses = losses + weight * loss
    return (losses, metrics_sum), gradients


def learn_world_model(owner, rng, step):
    """The pinned sampling/minibatch schedule, with bounded tokenizer inference."""
    cfg = owner.cfg
    before = counter(owner.world_model_train_state.step)
    for iteration in range(cfg.token_config.num_updates):
        check_training_deadline(owner)
        rng, key = jax.random.split(rng)
        sample = owner.buffer.sample(owner.buffer_state, key).experience
        owner.codebook, owner.codebook_size = owner.tokenizer.update(
            sample["obs"].astype(jnp.float32), owner.codebook, owner.codebook_size)
        check_finite(owner.codebook, "tokenizer codebook")
        if hasattr(owner, "record_update"):
            owner.record_update(dict(component="tokenizer", update=iteration+1, codebook_size=counter(owner.codebook_size)))
    if counter(owner.codebook_size) <= 0:
        raise RuntimeError("tokenizer produced no codes")
    width = cfg.batch_size // cfg.wm_config.num_minibatches
    losses = []
    checked_shapes = set()
    def memory_guard(*args):
        check_training_deadline(owner)
        shape = args[4].shape
        if shape not in checked_shapes:
            analysis = _wm_gradient.lower(*args).compile().memory_analysis()
            owner.last_wm_memory_plan = compiled_memory_plan(analysis, jax.devices()[0].memory_stats() or {})
            if hasattr(owner, "record_memory_plan"):
                owner.record_memory_plan(owner.last_wm_memory_plan)
            check_training_deadline(owner)
            checked_shapes.add(shape)
    for _ in range(cfg.wm_config.num_updates):
        check_training_deadline(owner)
        rng, key = jax.random.split(rng)
        sample = owner.buffer.sample(owner.buffer_state, key).experience
        for start in range(0, cfg.batch_size, width):
            check_training_deadline(owner)
            end = start + width
            ids = owner.tokenizer(sample["obs"][start:end].astype(jnp.float32), owner.codebook)
            tokens = jnp.concatenate([ids, sample["action"][start:end, ..., None].astype(jnp.int32)], -1).reshape(width, -1)
            rng, key = jax.random.split(rng)
            (loss, _), grads = wm_gradients(owner.world_model_train_state.params, owner.world_model,
                owner.wm_loss_fn, key, tokens, sample["reward"][start:end, :-1].astype(jnp.float32),
                sample["done"][start:end, :-1].astype(jnp.int32), min(width, owner.wm_microbatch),
                memory_guard=memory_guard)
            owner.world_model_train_state = owner.world_model_train_state.apply_gradients(grads=grads)
            check_finite(owner.world_model_train_state.params, "updated world-model parameters")
            losses.append(float(loss))
            if hasattr(owner, "record_update"):
                owner.record_update(dict(component="world_model", step=counter(owner.world_model_train_state.step), loss=float(loss)))
    after = counter(owner.world_model_train_state.step)
    expected = cfg.wm_config.num_updates * cfg.wm_config.num_minibatches
    if after != before + expected:
        raise RuntimeError("world-model optimizer count differs from the configured minibatches")
    # Validate the first original minibatch, not the complete 48-row sample.
    check_training_deadline(owner)
    rng, key = jax.random.split(rng)
    sample = owner.buffer.sample(owner.buffer_state, key).experience
    ids = owner.tokenizer(sample["obs"][:width].astype(jnp.float32), owner.codebook)
    tokens = jnp.concatenate([ids, sample["action"][:width, ..., None].astype(jnp.int32)], -1).reshape(width, -1)
    validation, diagnostics = owner.wm_loss_fn(owner.world_model_train_state.params, owner.world_model, key,
        tokens, sample["reward"][:width, :-1].astype(jnp.float32), sample["done"][:width, :-1].astype(jnp.int32))
    check_finite((validation, diagnostics), "post-update world-model validation")
    return dict(before=before, after=after, optimizer_updates=after-before,
                tokenizer_updates=cfg.token_config.num_updates, codebook_size=counter(owner.codebook_size),
                loss=float(np.mean(losses)), post_update_validation_loss=float(validation),
                dropout_partition="unchanged source draw" if owner.wm_microbatch >= width else "fold source minibatch key by chunk start")


def reclaim_journal(owner):
    """Release only prefixes absent from valid ring rows and current live banks."""
    if owner.pending_views:
        raise RuntimeError("cannot reclaim while learner views are pending")
    journal = owner.journal
    if journal.VERSION != 1:
        raise ValueError("reclamation requires inspected journal version one")
    state = owner.buffer_state
    keys, steps = (np.asarray(state.experience[name]) for name in ("episode_key", "life_step"))
    end = keys.shape[1] if bool(state.is_full) else int(state.current_index)
    needed = {}
    for key, step in zip(keys[:, :end].flat, steps[:, :end].flat):
        name = owner.episode_names[int(key)]
        needed[name] = min(needed.get(name, int(step)), int(step))
    for memory, step in zip(owner.collector["memories"], owner.collector["life_steps"]):
        name = memory.episode_id
        needed[name] = min(needed.get(name, int(step)), int(step))
    for name, step in needed.items():
        journal.selection(name, step)  # Missing or previously released ownership must fail here.
    before, released, verified = journal.retained_bytes, 0, 0
    # This source-owned integration reads v1 bounds without serializing payloads.
    for name, episode in list(journal._episodes.items()):
        cutoff = needed.get(name, episode["highwater"] + 1)
        if cutoff < episode["min_step"] or cutoff > episode["highwater"] + 1:
            raise RuntimeError("replay ownership points outside the retained journal")
        old_min = episode["min_step"]
        checks = (cutoff, episode["highwater"]) if cutoff <= episode["highwater"] else ()
        expected = {step: tuple(r.event_id for r in journal.view(name, step)) for step in checks}
        journal.release_before(name, cutoff)
        for step, ids in expected.items():
            if tuple(r.event_id for r in journal.view(name, step)) != ids:
                raise RuntimeError("retained causal view changed during reclamation")
            verified += 1
        if cutoff > old_min:
            try:
                journal.view(name, old_min)
            except ValueError:
                released += 1
            else:
                raise RuntimeError("released anchor remained accessible")
        if name not in needed:
            key = owner.episode_keys.pop(name, None)
            if key is not None:
                del owner.episode_names[key]
    return dict(before_bytes=before, after_bytes=journal.retained_bytes,
                released_prefixes=released, verified_boundary_views=verified)


class EpisodeMetrics:
    """Completed real episodes only; unfinished life ages are separate censored data."""
    def __init__(self):
        self.rows, self.identities = [], set()

    def add(self, raw, previous_step, directory):
        batch, time_axis = raw["done"].shape
        added = []
        for stream, t in np.argwhere(raw["done"]):
            identity = str(raw["episode_ids"][stream, t])
            if identity in self.identities:
                raise ValueError("completed episode appeared twice")
            achievements = np.asarray(raw["episode_achievements"][stream, t])
            row = dict(episode_id=identity, environment_step=int(previous_step + (t+1)*batch),
                stream=int(stream), length=int(raw["episode_lengths"][stream, t]),
                episode_return=float(raw["episode_returns"][stream, t]), achievements=achievements.astype(int).tolist())
            if row["length"] < 1 or not np.isfinite(row["episode_return"]) or not np.isin(achievements, [0, 1]).all():
                raise ValueError("invalid completed-episode source row")
            self.rows.append(row)
            self.identities.add(identity)
            added.append(row)
        with (Path(directory) / "completed_episodes.jsonl").open("x") as stream:
            for row in added:
                stream.write(json.dumps(row) + "\n")
        return added

    def summary(self, step, live_steps):
        if not self.rows:
            return dict(completed_episodes=0, accumulated_score=None, return_mean=None,
                        episode_length_mean=None, per_achievement=None, live_life_ages=list(map(int, live_steps)))
        success = np.asarray([row["achievements"] for row in self.rows], float).mean(0)
        recent = [row["episode_return"] for row in self.rows if row["environment_step"] > step-50000]
        return dict(completed_episodes=len(self.rows), accumulated_score=float(np.expm1(np.log1p(100*success).mean())),
            return_mean=float(np.mean([row["episode_return"] for row in self.rows])),
            return_last_50000_interactions=float(np.mean(recent)) if recent else None,
            episode_length_mean=float(np.mean([row["length"] for row in self.rows])),
            per_achievement=success.tolist(), live_life_ages=list(map(int, live_steps)))


def save_journal_delta(journal, directory, exported, seen, *, artifacts=None):
    """Persist new immutable payloads once; export sparse causal changes per life."""
    if journal.VERSION != 1:
        raise ValueError("incremental evidence requires inspected journal version one")
    byte_fields = ("observations", "actions", "rewards", "terminated", "truncated")
    new_ids = set(journal._archive) - seen
    path = Path(directory) / "event_records.jsonl.gz"
    if artifacts is not None:
        estimate = sum(sum(len(getattr(journal._archive[identity], field)) for field in byte_fields)*4//3+2048 for identity in new_ids) + 65536
        artifacts.ensure(path, int(estimate*1.01))
    with gzip.open(path, "xt") as stream:
        for identity in sorted(new_ids):
            row = asdict(journal._archive[identity])
            for key in byte_fields:
                row[key] = base64.b64encode(row[key]).decode("ascii")
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    if artifacts is not None:
        artifacts.commit(path)
    episodes = {}
    for name, episode in journal._episodes.items():
        previous = exported.get(name, -1)
        changes = [asdict(change) for change in episode["changes"] if change.step > previous]
        if changes or episode["highwater"] > previous:
            episodes[name] = dict(highwater=episode["highwater"], changes=changes)
        exported[name] = episode["highwater"]
    write = _json if artifacts is None else artifacts.json
    write(Path(directory) / "journal_changes.json", dict(version=1, incremental_evidence=True,
        episodes=episodes, new_event_records=len(new_ids), exact_resume=False))
    seen.update(new_ids)


def lossless_half(value):
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.floating) and np.isfinite(array).all():
        half = array.astype(np.float16)
        if np.array_equal(half.astype(array.dtype), array):
            return half
    return array


class ArtifactBudget:
    """Account actual retained files; reserve space before each bounded write."""
    def __init__(self, root, maximum):
        if type(maximum) is not int or maximum < 2 * 1024 ** 2:
            raise ValueError("artifact cap must reserve at least two MiB")
        self.maximum = maximum
        self.sizes = {str(p): p.stat().st_size for p in Path(root).rglob('*') if p.is_file()}
        self.used = sum(self.sizes.values())
        self.ensure(Path(root)/'status.json', 1024 ** 2, critical=True)

    def ensure(self, path, estimate, *, critical=False):
        limit = self.maximum if critical else self.maximum - 1024 ** 2
        if self.used-self.sizes.get(str(path), 0)+estimate > limit:
            raise MemoryError("artifact byte cap would be exceeded; preserve existing artifacts and stop")

    def commit(self, path):
        size = Path(path).stat().st_size
        self.used += size-self.sizes.get(str(path), 0)
        self.sizes[str(path)] = size
        if self.used > self.maximum:
            raise MemoryError("artifact byte cap exceeded after write")

    def json(self, path, value, *, critical=False):
        size = len(json.dumps(value, indent=2, allow_nan=False).encode())
        self.ensure(path, size, critical=critical)
        _json(path, value)
        self.commit(path)

    def npz(self, path, **arrays):
        arrays = {k: np.asarray(v) for k, v in arrays.items()}
        estimate = int(sum(v.nbytes+2048 for v in arrays.values()) * 1.01) + 65536
        self.ensure(path, estimate)
        np.savez_compressed(path, **arrays)
        self.commit(path)

    def append_json(self, path, row):
        payload = json.dumps(row, allow_nan=False) + '\n'
        self.ensure(path, self.sizes.get(str(path), 0)+len(payload.encode()))
        with Path(path).open('a') as stream:
            stream.write(payload)
        self.commit(path)


def run_training(trainer, output, requested, *, accept_budget_floor=False, snapshot_every=10,
                 save_state=None, deadline=None, max_artifact_bytes=64 * 1024 ** 3,
                 full_imagined_frames=False):
    """Initialize once; save each real acquisition before any update in its round."""
    plan = budget_plan(requested, trainer.cfg.batch_size, trainer.cfg.rollout_horizon)
    if plan["unspent_interactions"] and not accept_budget_floor:
        raise ValueError("explicit acknowledgement required for unspent budget remainder")
    if type(snapshot_every) is not int or snapshot_every < 1:
        raise ValueError("snapshot cadence must be positive")
    output, metrics = Path(output), EpisodeMetrics()
    exported, seen_records = {}, set()
    artifacts = ArtifactBudget(output, max_artifact_bytes)
    trainer.artifacts = artifacts
    trainer.training_deadline = deadline
    started = time.monotonic()
    status = dict(purpose="continuing_corrected_itc_training", test_backend=trainer.test_backend,
        exact_resume=False, stage="initializing", environment_steps=0, completed_cycles=0,
        counters=dict(real_policy=0, world_model=0, tokenizer=0, imagined_policy=0), budget=plan)
    def record(stage):
        status["stage"] = stage
        status["artifact_bytes"] = artifacts.used
        artifacts.json(output / "status.json", status, critical=True)
    try:
        check_training_deadline(trainer)
        trainer.initialize_cycle()
        check_training_deadline(trainer)
        for cycle in range(plan["cycles"]):
            cycle_started = time.monotonic()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("training deadline reached before the next collection round")
            directory = output / f"cycle_{cycle:06d}"
            directory.mkdir(exist_ok=False)
            previous = status["environment_steps"]
            record("real_collection")
            trainer.rng, key = jax.random.split(trainer.rng)
            real = trainer.collect_from_env(key, previous + plan["round_size"])
            actual = int(np.asarray(trainer.real_rows["actions"]).size)
            if actual != plan["round_size"]:
                raise RuntimeError("real acquisition count differs from the configured round")
            status["environment_steps"] += actual
            trainer.training_environment_steps = status["environment_steps"]
            trainer.pending_views = True
            artifacts.npz(directory / "real_rollout.npz", **trainer.real_rows,
                forecast_targets=np.asarray(real.forecasts), forecast_mask=np.asarray(real.forecast_mask))
            artifacts.npz(directory / "real_replay_rows.npz", **jax.device_get(trainer.real_replay_rows))
            artifacts.json(directory / "episode_registry.json", trainer.episode_names)
            save_journal_delta(trainer.journal, directory, exported, seen_records, artifacts=artifacts)
            artifacts.ensure(directory / "completed_episodes.jsonl", actual * 4096)
            metrics.add(trainer.real_rows, previous, directory)
            artifacts.commit(directory / "completed_episodes.jsonl")
            artifacts.json(directory / "acquisition.json", dict(environment_steps=status["environment_steps"],
                cycle=cycle, counters_before_updates=copy.deepcopy(status["counters"])))
            record("acquisition_saved")
            trainer.record_update = lambda row: artifacts.append_json(directory / "updates.jsonl", row)
            record("real_policy")
            result = trainer.learn_policy(real, trainer.cfg.ac_config.num_real_epochs, trainer.cfg.ac_config.num_real_minibatches)
            status["counters"]["real_policy"] += result["after"] - result["before"]
            artifacts.json(directory / "real_policy.json", result)
            del real
            check_training_deadline(trainer)
            record("world_model")
            trainer.record_memory_plan = lambda plan: artifacts.json(directory / "world_model_memory.json", plan)
            trainer.rng, key = jax.random.split(trainer.rng)
            result = trainer.learn_world_model(key, status["environment_steps"])
            status["counters"]["world_model"] += result["after"] - result["before"]
            status["counters"]["tokenizer"] += trainer.cfg.token_config.num_updates
            artifacts.json(directory / "world_model.json", result)
            check_training_deadline(trainer)
            if status["environment_steps"] >= trainer.cfg.warmup_interactions:
                record("imagination")
                for update in range(trainer.cfg.ac_config.num_imagination_updates):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("training deadline reached between imagination updates")
                    trainer.rng, key = jax.random.split(trainer.rng)
                    imagined = trainer.collect_from_wm(key)
                    rows = dict(trainer.imagined_rows)
                    rows.pop("forecast_supervision")
                    frames = np.asarray(rows.pop("obs"))
                    selected = full_imagined_frames or update in (0, 1, trainer.cfg.ac_config.num_imagination_updates-1) or update % 50 == 0
                    rows.update(observation_sha256=np.array(hashlib.sha256(frames.tobytes()).hexdigest()),
                        observation_dtype=np.array(str(frames.dtype)), observation_shape=np.array(frames.shape),
                        full_frames_saved=np.array(selected), collection_rng=np.asarray(key))
                    if selected:
                        rows["obs"] = lossless_half(frames)
                    artifacts.npz(directory / f"imagined_{update:04d}.npz", **rows)
                    if imagined.memory is not None:
                        groups = imagined.memory if isinstance(imagined.memory, tuple) else (imagined.memory,)
                        # The source anchors plus event shards reconstruct every
                        # descriptor. Persist actual masks without repeating the
                        # same raw event descriptors in every imagined update.
                        artifacts.npz(directory / f"imagined_banks_{update:04d}.npz",
                            **{f"group{i}_valid": np.asarray(group["valid"]) for i, group in enumerate(groups)})
                    result = trainer.learn_policy(imagined, trainer.cfg.ac_config.num_imagination_epochs, 1)
                    status["counters"]["imagined_policy"] += result["after"] - result["before"]
                    artifacts.json(directory / f"imagined_policy_{update:04d}.json", result)
                    del imagined
                    artifacts.json(directory / "counters.json", status["counters"])
            trainer.pending_views = False
            check_training_deadline(trainer)
            record("reclamation")
            status["last_reclamation"] = reclaim_journal(trainer)
            status["completed_cycles"] = cycle + 1
            status["last_cycle_seconds"] = time.monotonic()-cycle_started
            status["seconds_since_initialization_started"] = time.monotonic()-started
            status["allocator"] = jax.devices()[0].memory_stats() or {}
            status["metrics"] = metrics.summary(status["environment_steps"], trainer.collector["life_steps"])
            artifacts.json(directory / "metrics.json", status["metrics"])
            artifacts.json(directory / "counters.json", status["counters"])
            if save_state is not None and ((cycle + 1) % snapshot_every == 0 or cycle + 1 == plan["cycles"]):
                save_state(trainer, directory)
            record("cycle_complete")
        check_training_deadline(trainer)
        record("complete")
        artifacts.json(output / "summary.json", status)
    except BaseException as error:
        status.update(failed_stage=status["stage"], error_type=type(error).__name__, error=str(error),
                      unconfirmed_partial_updates_in_failed_stage=True)
        status["observed_optimizer_steps"] = {
            name: counter(state.step) for name, state in
            (("policy", getattr(trainer, "policy_train_state", None)),
             ("world_model", getattr(trainer, "world_model_train_state", None))) if state is not None}
        record("failed")
        raise
    return status


def checkpoint_provenance(owner, directory):
    """Bind same-shaped reader checkpoints to their actual run configuration."""
    path = Path(directory).parent / "config.json"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != owner.run_config_sha256:
        raise ValueError("run configuration changed before checkpoint persistence")
    return dict(run_config_sha256=actual, mode=owner.mode, seed=owner.cfg.seed,
                environment_steps=owner.training_environment_steps)


def snapshots(owner, directory):
    from flax import nnx
    provenance = checkpoint_provenance(owner, directory)
    templates = dict(policy=nnx.state(owner.agent, nnx.Param).to_pure_dict(),
        world_model=owner.world_model_train_state.params,
        codebook=dict(codes=owner.codebook, size=owner.codebook_size))
    metadata = {}
    for name, template in templates.items():
        path = directory / (name + ".flax")
        estimate = sum(np.prod(x.shape)*np.dtype(x.dtype).itemsize for x in jax.tree.leaves(template)) + 1024 ** 2
        owner.artifacts.ensure(path, int(estimate))
        metadata[name] = save_parameters(path, template)
        owner.artifacts.commit(path)
    metadata["provenance"] = provenance
    owner.artifacts.json(directory / "parameters.json", metadata)


def _execute(args, specification, plan, requested):
    from organism.models.itc_mantle import ITC_PIN
    upstream = load_upstream(args.source, capture_dir=args.out)
    import yaml
    cfg = copy.deepcopy(upstream.TrainConfig())
    def apply(obj, values):
        for key, value in values.items():
            apply(getattr(obj, key), value) if isinstance(value, dict) else setattr(obj, key, value)
    apply(cfg, yaml.safe_load((args.source / "crafter_and_craftax/config/itc.yaml").read_text()))
    cfg.seed, cfg.total_env_interactions = args.seed, plan["resolved_interactions"]
    cfg.ckpt_path, cfg.restore_ckpt_path, cfg.wandb_config.enable = None, None, False
    if args.pilot:
        cfg.replay_buffer_size, cfg.warmup_interactions = 4608, 9216
    specification.update(resolved_config=asdict(cfg), source_revision=ITC_PIN,
        upstream_source=upstream._mantle_source_info,
        source_hashes={str(p.relative_to(Path(__file__).parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in Path(__file__).parents[2].rglob("*.py")},
        versions={p: importlib.metadata.version(p) for p in ("jax", "flax", "craftax", "flashbax", "transformers", "ott-jax")})
    _json(args.out / "config.json", specification)
    _json(args.out / "status.json", dict(stage="construction", exact_resume=False))
    trainer = make_cycle_trainer(upstream.Trainer)(cfg, mode=args.mode, profile="continuing",
        journal_byte_cap=args.journal_mib*1024**2, policy_microbatch=args.policy_microbatch,
        wm_microbatch=args.wm_microbatch)
    specification["world_model_initialization_check"] = trainer.wm_initialization_check
    _json(args.out / "config.json", specification)
    trainer.run_config_sha256 = hashlib.sha256((args.out / "config.json").read_bytes()).hexdigest()
    result = run_training(trainer, args.out, requested, accept_budget_floor=args.accept_budget_floor,
        snapshot_every=args.snapshot_every, save_state=snapshots, deadline=time.monotonic()+args.max_seconds,
        max_artifact_bytes=args.artifact_gib*1024**3, full_imagined_frames=args.pilot)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("b0", "attention", "static", "dynamic"), default="attention")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--accept-budget-floor", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--journal-mib", type=int, default=4096)
    parser.add_argument("--policy-microbatch", type=int, default=1)
    parser.add_argument("--wm-microbatch", type=int, default=16)
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--artifact-gib", type=int, default=64)
    parser.add_argument("--max-seconds", type=int, default=172800)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    requested = args.budget if args.budget is not None else (9216 if args.pilot else 1000000)
    plan = budget_plan(requested, 48, 96)
    if not 1 <= args.journal_mib <= 16384 or not 1 <= args.policy_microbatch <= 6 or not 1 <= args.wm_microbatch <= 16 or args.snapshot_every < 1 or args.max_seconds < 1 or args.artifact_gib < 1:
        parser.error("invalid memory, gradient, checkpoint or execution bound")
    specification = dict(purpose="continuing_corrected_itc_training", exact_resume=False, mode=args.mode,
        seed=args.seed, budget=plan, pilot=args.pilot, accept_budget_floor=args.accept_budget_floor,
        schedule=dict(batch=48, horizon=96, real_epochs=4, real_minibatches=8, tokenizer_updates=25,
            world_model_updates=500, world_model_minibatches=3, imagination_updates=300,
            imagination_epochs=1, warmup=9216 if args.pilot else 50000,
            replay_rows=4608 if args.pilot else 128000),
        memory=dict(journal_mib=args.journal_mib, live_archive_mib_per_stream=64, slots=256,
            policy_microbatch=args.policy_microbatch, world_model_microbatch=args.wm_microbatch,
            tokenizer_inference_frames=1, world_model_initialization_batch=1),
        resource_assumptions=dict(world_model_init_batch_invariance="source-based; GPU known-answer check required",
            world_model_dropout="unchanged source draw" if args.wm_microbatch == 16 else "fold source minibatch key by chunk start"),
        snapshots=dict(every_cycles=args.snapshot_every, weights_only=True), artifact_cap_gib=args.artifact_gib,
        imagined_frames=dict(all_updates=args.pilot, selected_updates="0,1,last and every 50th per cycle",
                             other_updates="all compact outputs and frame hashes; no image reconstruction claim"),
        max_seconds=args.max_seconds, efficacy_claim=False)
    if not args.execute:
        print(json.dumps(specification, indent=2))
        return
    if plan["unspent_interactions"] and not args.accept_budget_floor:
        raise ValueError("acknowledge the recorded unspent interaction remainder before execution")
    from organism.train.itc_mantle import gpu_memory_preflight
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError("continuing ITC requires exactly one approved GPU")
    specification["memory_before"] = gpu_memory_preflight(devices[0])
    allocator = specification["memory_before"]["allocator"]
    if allocator["bytes_limit"] - allocator.get("bytes_in_use", 0) < 34 * 1024**3:
        raise MemoryError("continuing training requires the declared 34 GiB allocator planning allowance")
    args.out.mkdir(exist_ok=False, parents=True)
    _json(args.out / "status.json", dict(stage="imports", exact_resume=False))
    try:
        _execute(args, specification, plan, requested)
    except BaseException as error:
        status = json.loads((args.out / "status.json").read_text())
        if status.get("stage") != "failed":
            status.update(failed_stage=status.get("stage"), stage="failed", error_type=type(error).__name__, error=str(error))
            _json(args.out / "status.json", status)
        raise


if __name__ == "__main__":
    main()

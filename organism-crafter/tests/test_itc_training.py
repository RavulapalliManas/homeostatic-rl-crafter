"""Known-answer continuing schedules and pure gradients; no optimizer updates."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organism.models.event_memory import EventMemory
from organism.models.event_replay import EventReplayJournal
from organism.train.itc_mantle import _pin
from organism.train.itc_training import (ArtifactBudget, EpisodeMetrics, FrameTokenizer, budget_plan, compiled_memory_plan,
    learn_policy, lossless_half, main, reclaim_journal, run_training, save_journal_delta, wm_gradients)
from organism.train.itc_world_model import PolicyBatch


def test_budget_remainder_is_explicit_and_requires_acknowledgement(tmp_path):
    plan = budget_plan(1000000, 48, 96)
    assert plan["resolved_interactions"] == 999936 and plan["unspent_interactions"] == 64
    owner = NS(cfg=NS(batch_size=48, rollout_horizon=96))
    with pytest.raises(ValueError, match="acknowledgement"):
        run_training(owner, tmp_path, 1000000)
    with pytest.raises(ValueError, match="one configured"):
        budget_plan(47, 48, 96)


def test_checkpoint_provenance_binds_the_run_before_any_weights_write(tmp_path):
    import hashlib
    from organism.train.itc_training import checkpoint_provenance
    config = tmp_path/'config.json'
    config.write_text('{"mode":"dynamic","seed":3}')
    owner = NS(mode='dynamic', cfg=NS(seed=3), training_environment_steps=9216,
               run_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
    result = checkpoint_provenance(owner, tmp_path/'cycle_000001')
    assert result == dict(run_config_sha256=owner.run_config_sha256, mode='dynamic',
                         seed=3, environment_steps=9216)
    config.write_text('{"mode":"static","seed":3}')
    with pytest.raises(ValueError, match='configuration changed'):
        checkpoint_provenance(owner, tmp_path/'cycle_000001')


def test_actual_source_tokenizer_frame_mapping_and_ties():
    path = Path('/mnt/data/organism-crafter/upstream/itc/crafter_and_craftax/nets/nnt.py')
    assert path.is_file(), "the pinned primary tokenizer source is required for this instrument"
    spec = importlib.util.spec_from_file_location('tiny_primary_nnt', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.NearestNeighborTokenizer(codebook_size=3, patch_size=1, grid_row=1, grid_col=2)
    framed = FrameTokenizer(original)
    codebook = jnp.array([[[[0., 0., 0.]]], [[[0., 0., 0.]]], [[[1., 1., 1.]]]])
    frames = jnp.array([[[[0., 0., 0.], [1., 1., 1.]]], [[[.5, .5, .5], [0., 0., 0.]]]])
    np.testing.assert_array_equal(original(frames, codebook), framed(frames, codebook))
    assert int(framed(frames, codebook)[0, 0]) == 0
    a = original.update(frames, original.init_codebook(), jnp.int32(0))
    b = framed.update(frames, framed.init_codebook(), jnp.int32(0))
    jax.tree.map(np.testing.assert_array_equal, a, b)


def test_frame_tokenizer_reuses_trace_without_caching_codebook_values(monkeypatch):
    path = Path('/mnt/data/organism-crafter/upstream/itc/crafter_and_craftax/nets/nnt.py')
    spec = importlib.util.spec_from_file_location('tiny_primary_nnt_cache', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.NearestNeighborTokenizer(codebook_size=3, patch_size=1, grid_row=1, grid_col=2)
    framed = FrameTokenizer(original)
    codebook = jnp.array([[[[0., 0., 0.]]], [[[.5, .5, .5]]], [[[1., 1., 1.]]]])
    frames = jnp.array([[[[0., 0., 0.], [1., 1., 1.]]], [[[.5, .5, .5], [0., 0., 0.]]]])
    traces, actual_map = [], jax.lax.map
    def observed_map(*args, **kwargs):
        traces.append(True)
        return actual_map(*args, **kwargs)
    monkeypatch.setattr(jax.lax, 'map', observed_map)
    first = framed(frames, codebook).block_until_ready()
    for _ in range(2):
        np.testing.assert_array_equal(framed(frames, codebook).block_until_ready(), first)
    changed = framed(frames, codebook + .5).block_until_ready()
    np.testing.assert_array_equal(changed, original(frames, codebook + .5))
    assert not np.array_equal(changed, first)
    assert len(traces) == 1
    framed(frames[:1], codebook).block_until_ready()
    assert len(traces) == 2


def simple_wm_loss(params, model, key, tokens, rewards, done):
    value = (tokens * params['w'] - rewards).mean(-1)
    loss = jnp.square(value).mean()
    return loss, dict(error=loss)


def test_world_model_streamed_mean_gradient_has_one_full_batch_objective():
    params = dict(w=jnp.array(1.25))
    tokens = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    rewards = tokens * .5
    args = (params, None, simple_wm_loss, jax.random.PRNGKey(2), tokens, rewards, jnp.zeros_like(tokens))
    full = wm_gradients(*args, microbatch=3)
    split = wm_gradients(*args, microbatch=2)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6), full, split)


def test_compiled_memory_guard_rejects_missing_or_excess_capacity():
    analysis = NS(temp_size_in_bytes=10, output_size_in_bytes=5)
    result = compiled_memory_plan(analysis, dict(bytes_in_use=20, bytes_limit=50), reserve=10)
    assert result['required_bytes'] == 45
    with pytest.raises(MemoryError, match="quota"):
        compiled_memory_plan(analysis, dict(bytes_in_use=20, bytes_limit=44), reserve=10)
    with pytest.raises(RuntimeError, match="accounting"):
        compiled_memory_plan(None, {})


def append(memory, journal, step):
    memory.record_clip(memory.episode_id, step, np.zeros((2, 1, 1, 3), np.uint8),
        np.zeros(1, int), np.zeros(1), np.zeros(1, bool), np.zeros(1, bool))
    _pin(journal, memory, step+1)


def life(journal, name, length):
    memory = EventMemory(name, capacity=4, recent_capacity=2, write_period=1, frame_shape=(1, 1, 3))
    _pin(journal, memory, 0)
    for step in range(length):
        append(memory, journal, step)
    return memory


def test_reclamation_uses_real_ring_occupancy_and_preserves_every_fixture_view(tmp_path):
    journal = EventReplayJournal()
    life(journal, 'old', 4)
    active = life(journal, 'active', 3)
    owner = NS(journal=journal, pending_views=False, next_episode_key=2,
        episode_names={0: 'old', 1: 'active'}, episode_keys={'old': 0, 'active': 1},
        collector=dict(memories=[active], life_steps=np.array([3])),
        buffer_state=NS(experience=dict(episode_key=np.array([[0, 0, 1, 1]]),
            life_step=np.array([[3, 4, 0, 1]])), current_index=2, is_full=True))
    views = {(name, step): journal.view(name, step) for name, steps in [('old', [3, 4]), ('active', [0, 1, 2, 3])] for step in steps}
    result = reclaim_journal(owner)
    assert result['released_prefixes'] == 1
    for (name, step), records in views.items():
        assert journal.view(name, step) == records
    with pytest.raises(ValueError, match="released"):
        journal.view('old', 2)
    owner.buffer_state = NS(experience=dict(episode_key=np.array([[1, 1, 999, 999]]),
        life_step=np.array([[1, 2, 999, 999]])), current_index=2, is_full=False)
    reclaim_journal(owner)
    assert owner.episode_names == {1: 'active'} and owner.next_episode_key == 2
    with pytest.raises(ValueError):
        journal.view('old', 4)
    owner.pending_views = True
    with pytest.raises(RuntimeError, match="pending"):
        reclaim_journal(owner)
    owner.pending_views, owner.journal = False, EventReplayJournal()
    with pytest.raises(ValueError, match="unknown|released"):
        reclaim_journal(owner)


def test_cumulative_score_pools_completed_episode_rows(tmp_path):
    metrics = EpisodeMetrics()
    first, second = tmp_path/'first', tmp_path/'second'
    first.mkdir(); second.mkdir()
    def raw(names, achievements):
        return dict(done=np.ones((1, len(names)), bool), episode_ids=np.array([names]),
            episode_lengths=np.full((1, len(names)), 3), episode_returns=np.ones((1, len(names))),
            episode_achievements=np.array([achievements]))
    metrics.add(raw(['a'], [[1, 0]]), 0, first)
    metrics.add(raw(['b', 'c', 'd'], [[0, 1], [0, 1], [0, 1]]), 1, second)
    result = metrics.summary(4, [2])
    np.testing.assert_allclose(result['per_achievement'], [.25, .75])
    np.testing.assert_allclose(result['accumulated_score'], np.sqrt(26*76)-1)
    with pytest.raises(ValueError, match="twice"):
        metrics.add(raw(['a'], [[1, 0]]), 4, tmp_path)


def test_policy_target_normalization_occurs_once_per_original_minibatch():
    cfg = NS(ac_config=NS(tgt_discount=.5))
    state = NS(step=NS(value=0))
    targets = jnp.array([[1., 3.], [5., 9.]])
    agent = NS(loss=lambda obs, reset, h, action, old, adv, tgt: (jnp.square(tgt).mean(), dict(target=tgt)))
    state.model = agent
    owner = NS(cfg=cfg, agent=agent, policy_train_state=state, mode='b0', policy_microbatch=1,
        tgt_mean=0., tgt_std=0., debiasing=0.)
    data = (jnp.zeros((2, 2, 1)), jnp.zeros((2, 2), bool), jnp.zeros((2, 2), int),
            jnp.zeros((2, 2)), jnp.ones((2, 2)), targets)
    seen = []
    def count_only(owner, objective):
        result = objective(owner.agent)
        seen.append(np.asarray(result[1]['target']))
        owner.policy_train_state.step.value += 1
        return result
    result = learn_policy(owner, PolicyBatch(data, jnp.zeros((2, 1))), 2, 2, policy_update=count_only)
    assert result['optimizer_updates'] == len(seen) == 4
    mean = std = debias = 0.
    for iteration, target in enumerate([np.asarray(targets[0:1]), np.asarray(targets[1:2])]*2):
        mean, std, debias = .5*mean+.5*target.mean(), .5*std+.5*target.std(), .5*debias+.5
        np.testing.assert_allclose(seen[iteration], (target-mean/max(debias,.01))/max(std/max(debias,.1),.1))


class SchedulerFixture:
    """Synthetic invocation counters, without a model or optimizer."""
    def __init__(self, output):
        self.cfg = NS(seed=2, batch_size=1, rollout_horizon=65, warmup_interactions=130,
            ac_config=NS(num_real_epochs=2, num_real_minibatches=1, num_imagination_updates=2, num_imagination_epochs=1),
            wm_config=NS(num_updates=2, num_minibatches=1), token_config=NS(num_updates=3))
        self.output, self.test_backend, self.calls, self.initializations = output, True, [], 0
        self.pending_views, self.journal = False, EventReplayJournal()
        self.episode_names, self.episode_keys = {0: 'stream0/life0'}, {'stream0/life0': 0}
        self.policy_steps = self.wm_steps = self.round = 0

    def initialize_cycle(self):
        self.initializations += 1
        assert self.initializations == 1
        self.rng = jax.random.PRNGKey(2)
        memory = life(self.journal, 'stream0/life0', 0)
        self.collector = dict(memories=[memory], life_steps=np.zeros(1, int))
        self.rngs, self.h0s = [], []

    def collect_from_env(self, key, step):
        self.rngs.append(np.asarray(key).copy())
        previous = self.round*65
        self.h0s.append(previous)
        self.round += 1
        memory = self.collector['memories'][0]
        for t in range(previous, previous+65):
            append(memory, self.journal, t)
        self.collector['life_steps'][0] = previous+65
        self.real_replay_rows = dict(episode_key=np.zeros((1,65), int), life_step=np.arange(previous,previous+65)[None])
        self.buffer_state = NS(experience=self.real_replay_rows, is_full=True, current_index=0)
        self.real_rows = dict(actions=np.zeros((1,65), int), done=np.zeros((1,65), bool),
            episode_ids=np.full((1,65), memory.episode_id), episode_lengths=np.zeros((1,65), int),
            episode_returns=np.zeros((1,65)), episode_achievements=np.zeros((1,65,2), bool))
        return NS(forecasts=np.zeros((1,65,3,14)), forecast_mask=np.zeros((1,65,3,14),bool))

    def learn_policy(self, batch, epochs, minibatches):
        directory = self.output/f'cycle_{self.round-1:06d}'
        assert (directory/'real_rollout.npz').exists() and (directory/'journal_changes.json').exists()
        self.calls.append('policy')
        before = self.policy_steps
        self.policy_steps += epochs*minibatches
        return dict(before=before, after=self.policy_steps)

    def learn_world_model(self, key, step):
        self.calls.append('world_model')
        before = self.wm_steps
        self.wm_steps += 2
        return dict(before=before, after=self.wm_steps)

    def collect_from_wm(self, key):
        self.calls.append('imagination')
        self.imagined_rows = dict(obs=np.zeros((1,2,1,1,3)), forecast_supervision='none')
        return NS(memory=None)


@pytest.mark.parametrize('phase', ['initialize_cycle', 'learn_policy', 'learn_world_model'])
def test_deadline_overrun_cannot_report_success(tmp_path, monkeypatch, phase):
    import organism.train.itc_training as training
    clock = [0.]
    monkeypatch.setattr(training.time, 'monotonic', lambda: clock[0])
    owner = SchedulerFixture(tmp_path)
    original = getattr(owner, phase)
    def overrunning(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] = 2.
        return result
    setattr(owner, phase, overrunning)
    with pytest.raises(TimeoutError, match='deadline'):
        run_training(owner, tmp_path, 65, deadline=1.)
    status = json.loads((tmp_path/'status.json').read_text())
    assert status['stage'] == 'failed'
    assert not (tmp_path/'summary.json').exists()
    if phase == 'learn_policy':
        assert status['counters']['real_policy'] == 2
        assert 'world_model' not in owner.calls
    if phase == 'learn_world_model':
        assert status['counters']['world_model'] == 2
        assert 'imagination' not in owner.calls


def test_two_round_scheduler_continues_state_and_warmup_with_saved_acquisition(tmp_path):
    owner = SchedulerFixture(tmp_path)
    result = run_training(owner, tmp_path, 130, snapshot_every=1)
    assert owner.initializations == 1 and owner.h0s == [0, 65]
    assert not np.array_equal(*owner.rngs)
    assert owner.calls == ['policy','world_model','policy','world_model','imagination','policy','imagination','policy']
    assert result['environment_steps'] == 130 and result['stage'] == 'complete'
    assert result['counters'] == dict(real_policy=4, world_model=4, tokenizer=6, imagined_policy=2)
    assert result['last_reclamation']['released_prefixes'] == 1
    assert result['metrics']['accumulated_score'] is None


def test_imagined_frame_selection_is_fixed_and_compact_outputs_always_survive(tmp_path):
    owner = SchedulerFixture(tmp_path)
    owner.cfg.ac_config.num_imagination_updates = 4
    run_training(owner, tmp_path, 130)
    for update, selected in enumerate([True, True, False, True]):
        with np.load(tmp_path/'cycle_000001'/f'imagined_{update:04d}.npz') as rows:
            assert bool(rows['full_frames_saved']) is selected
            assert ('obs' in rows) is selected
            assert len(str(rows['observation_sha256'])) == 64
            assert rows['collection_rng'].shape == (2,)


def test_incremental_evidence_writes_payload_once_and_lossless_half_is_checked(tmp_path):
    journal = EventReplayJournal()
    life(journal, 'a', 2)
    first, second = tmp_path/'first', tmp_path/'second'
    first.mkdir(); second.mkdir()
    exported, seen = {}, set()
    save_journal_delta(journal, first, exported, seen)
    save_journal_delta(journal, second, exported, seen)
    assert json.loads((first/'journal_changes.json').read_text())['new_event_records'] == 2
    assert json.loads((second/'journal_changes.json').read_text())['new_event_records'] == 0
    assert lossless_half(np.array([.5],np.float32)).dtype == np.float16
    assert lossless_half(np.array([.1],np.float32)).dtype == np.float32


def test_artifact_cap_fails_before_oversized_write_and_keeps_earlier_evidence(tmp_path):
    budget = ArtifactBudget(tmp_path, 2 * 1024 ** 2)
    budget.json(tmp_path/'first.json', dict(known=True))
    with pytest.raises(MemoryError, match="byte cap"):
        budget.npz(tmp_path/'oversized.npz', payload=np.zeros(2 * 1024 ** 2, np.uint8))
    assert (tmp_path/'first.json').exists() and not (tmp_path/'oversized.npz').exists()


def test_continuing_imagination_replays_every_group_and_sticky_boundaries():
    from organism.train.itc_world_model import make_cycle_trainer
    from test_itc_world_model import Base, Policy, config, fake_imagination
    cls = make_cycle_trainer(Base, allow_fake_cpu=True)
    owner = object.__new__(cls)  # No Trainer construction, model initialization or optimizer.
    owner.cfg, owner.agent, owner.journal = config(), Policy(), EventReplayJournal()
    owner.cfg.batch_size = 17
    owner.profile, owner.test_backend, owner.mode, owner.capacity = 'continuing', True, 'attention', 4
    owner.episode_names = {row: f'life{row}' for row in range(17)}
    for name in owner.episode_names.values():
        memory = EventMemory(name, capacity=4, recent_capacity=2, write_period=1)
        _pin(owner.journal, memory, 0)
        for step in range(7):
            memory.record_clip(name, step, np.zeros((2,63,63,3),np.uint8), np.zeros(1,int),
                np.zeros(1), np.zeros(1,bool), np.zeros(1,bool))
            _pin(owner.journal, memory, step+1)
    resets = np.zeros((17,7),bool)
    resets[:,0] = True
    experience = dict(obs=jnp.zeros((17,7,63,63,3)), done=np.zeros((17,7),bool), reset=resets,
        episode_key=np.repeat(np.arange(17)[:,None],7,axis=1), life_step=np.tile(np.arange(7),(17,1)))
    owner.buffer, owner.buffer_state = NS(sample=lambda state,key: NS(experience=experience)), None
    owner.world_model, owner.world_model_train_state = object(), NS(params={})
    owner.tokenizer, owner.codebook, owner.codebook_size = object(), jnp.zeros(1), 1
    owner.world_model_config, owner.wm_rollout = NS(max_tokens=100,tokens_per_block=82), fake_imagination
    owner.tgt_mean, owner.tgt_std, owner.debiasing = 0., 0., 0.
    batch = owner.collect_from_wm(jax.random.PRNGKey(8))
    assert isinstance(batch.memory,tuple) and len(batch.memory) == 2
    assert sum(group['valid'].shape[0] for group in batch.memory) == 17
    for group in batch.memory:
        valid = np.asarray(group['valid'])
        assert valid[:,:2].any() and not valid[:,2:].any()
    assert batch.forecasts is None and batch.forecast_mask is None


def test_driver_dry_run_and_cpu_guard_precede_trainer_construction(tmp_path, capsys, monkeypatch):
    args = ['--source',str(tmp_path),'--out',str(tmp_path/'run')]
    main(args)
    specification = json.loads(capsys.readouterr().out)
    assert specification['budget']['unspent_interactions'] == 64
    assert specification['schedule']['imagination_updates'] == 300
    assert specification['memory']['world_model_microbatch'] == 16
    monkeypatch.setattr(jax, 'devices', lambda: [NS(platform='cpu')])
    with pytest.raises(RuntimeError, match='approved GPU'):
        main(args+['--pilot','--execute'])
    assert not (tmp_path/'run').exists()


def test_primary_world_model_initialization_abstract_shapes_ignore_batch():
    from dataclasses import asdict
    from organism.train.itc_world_model import load_upstream
    source = Path('/mnt/data/organism-crafter/upstream/itc')
    upstream = load_upstream(source)
    cfg = upstream.TrainConfig()
    parameters = asdict(cfg.wm_config.params)
    parameters.update(use_absolute_embedding=True, use_spatio_temporal=True)
    config = upstream.GPT2WorldModelConfig(num_actions=17, **parameters)
    model = upstream.FlaxGPT2WorldModelModule(config)
    key = jax.random.PRNGKey(4)
    shapes = [jax.eval_shape(lambda rng: model.init_weights(rng, (batch, config.max_tokens)), key)
              for batch in (1, 48)]
    assert jax.tree.structure(shapes[0]) == jax.tree.structure(shapes[1])
    assert [(v.shape,v.dtype) for v in jax.tree.leaves(shapes[0])] == [(v.shape,v.dtype) for v in jax.tree.leaves(shapes[1])]

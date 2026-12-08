"""Independent raw-row fixtures, with no model imports or optimizer work."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('analyze_itc_mantle',Path(__file__).parents[1]/'scripts/analyze_itc_mantle.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def write(path,value):
    path.write_text(json.dumps(value))


def raw_cycle(first=True, terminal=True):
    if first:
        names,steps,done = [['a','a','a']], [[0,1,2]], [[False,False,terminal]]
        achievements = [[[0,0],[0,0],[1,0] if terminal else [0,0]]]
        returns,lengths = [[0,0,.75 if terminal else 0]], [[0,0,3 if terminal else 0]]
    else:
        names,steps,done = [['b','c','d']], [[0,0,0]], [[True,True,True]]
        achievements,returns,lengths = [[[0,1],[0,1],[0,1]]], [[.25,.25,.25]], [[1,1,1]]
    steps = np.array(steps)
    return dict(actions=np.zeros((1,3),np.int32),rewards=np.full((1,3),.25,np.float32),
        done=np.array(done),resets=steps==0,episode_ids=np.array(names),steps=steps,
        episode_achievements=np.array(achievements,bool),episode_returns=np.array(returns,np.float32),
        episode_lengths=np.array(lengths,np.int32),obs=np.array(['must never load'],dtype=object))


def training_fixture(tmp_path, terminal=True):
    job = tmp_path/'job'; job.mkdir()
    arm = job/'train_attention_s0'; arm.mkdir()
    write(job/'run.json',dict(jobs=[dict(name=arm.name,kind='training',mode='attention',seed=0),
        dict(name='train_dynamic_s0',kind='training',mode='dynamic',seed=0)],
        attempts=[dict(name=arm.name,status='complete')]))
    write(arm/'config.json',dict(seed=0,resolved_config=dict(batch_size=1,rollout_horizon=3)))
    for index in range(2 if terminal else 1):
        cycle = arm/f'cycle_{index:06d}'; cycle.mkdir()
        np.savez_compressed(cycle/'real_rollout.npz',**raw_cycle(index==0,terminal))
        before = dict(real_policy=index,world_model=index,tokenizer=index,imagined_policy=0)
        counts = dict(real_policy=index+1,world_model=index+1,tokenizer=index+1,imagined_policy=index)
        write(cycle/'acquisition.json',dict(environment_steps=(index+1)*3,counters_before_updates=before))
        trace = [dict(component='policy',step=index+1),dict(component='tokenizer',update=1),dict(component='world_model',step=index+1)]
        if index:
            trace.append(dict(component='policy',step=3))
            write(cycle/'imagined_policy_0000.json',dict(before=2,after=3))
        (cycle/'updates.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in trace))
        write(cycle/'real_policy.json',dict(before=index,after=index+1))
        write(cycle/'world_model.json',dict(before=index,after=index+1))
        write(cycle/'counters.json',counts)
    write(arm/'status.json',dict(stage='failed' if not terminal else 'complete'))
    return job,arm


def test_pools_raw_completed_episodes_and_keeps_missing_arm_visible(tmp_path):
    job,arm = training_fixture(tmp_path)
    output = tmp_path/'analysis'
    result = analysis.analyze_job(job,output)
    first,missing = result['arms']
    assert result['comparison_mismatches'] == result['source_errors'] == 0
    assert first['metrics']['completed_episodes'] == 4
    np.testing.assert_allclose(first['metrics']['per_achievement'],[.25,.75])
    np.testing.assert_allclose(first['metrics']['accumulated_score'],np.sqrt(26*76)-1)
    assert first['observed_cumulative_counters'] == dict(real_policy=2,world_model=2,tokenizer=2,imagined_policy=1)
    assert missing['metrics'] is None and missing['execution_stage'] == 'unavailable'
    assert 'unstarted' in missing['runner_attempt']['status']
    assert all(not source['image_members_read'] for source in first['sources'])
    assert (output/'training_prefix.csv').is_file() and (output/'analysis.json').is_file()
    assert result['replication_unit'].startswith('independently trained seed')


def test_no_completed_episodes_stays_unavailable_in_failed_run(tmp_path):
    job,arm = training_fixture(tmp_path,terminal=False)
    result = analysis.analyze_job(job,tmp_path/'analysis')
    observed = result['arms'][0]
    assert observed['execution_stage'] == 'failed'
    assert observed['metrics']['completed_episodes'] == 0
    assert observed['metrics']['accumulated_score'] is None
    assert observed['metrics_unavailable_reason'] == 'no completed episodes'


def test_saved_metric_and_update_counter_disagreements_are_reported(tmp_path):
    job,arm = training_fixture(tmp_path)
    cycle = arm/'cycle_000001'
    write(cycle/'metrics.json',dict(completed_episodes=4,accumulated_score=99))
    write(cycle/'counters.json',dict(real_policy=2,world_model=99,tokenizer=2,imagined_policy=1))
    result = analysis.analyze_job(job,tmp_path/'analysis')
    mismatches = result['arms'][0]['mismatches']
    assert any(row['field']=='accumulated_score' for row in mismatches)
    assert any(row['field']=='world_model' for row in mismatches)
    assert result['comparison_mismatches'] > 0


@pytest.mark.parametrize('bad_source',['return','optimizer','shape'])
def test_invalid_raw_returns_and_skipped_optimizer_steps_fail_visibly(tmp_path,bad_source):
    job,arm = training_fixture(tmp_path)
    cycle = arm/'cycle_000000'
    if bad_source=='return':
        raw = raw_cycle()
        raw['episode_returns'][0,-1] = 20
        np.savez_compressed(cycle/'real_rollout.npz',**raw)
    elif bad_source=='optimizer':
        (cycle/'updates.jsonl').write_text(json.dumps(dict(component='policy',step=50))+'\n')
    else:
        write(arm/'config.json',dict(seed=0,resolved_config=dict(batch_size=2,rollout_horizon=3)))
    result = analysis.analyze_job(job,tmp_path/'analysis')
    assert result['source_errors'] >= 1
    assert result['arms'][0]['metrics'] is None
    assert result['arms'][1]['name'] == 'train_dynamic_s0'


def evaluation_fixture(tmp_path,early=False):
    directory = tmp_path/'eval_train_dynamic_s0_normal'; directory.mkdir()
    write(directory/'config.json',dict(world_seeds=[10,11,12],horizon=3,condition='normal'))
    for seed in (10,11):
        length = 2 if seed==10 or early else 3
        done = np.zeros(length,bool); truncated = np.zeros(length,bool)
        if seed==10 or early:
            done[-1] = True
            truncated[-1] = seed==11
        achievements = np.zeros((length,2),bool)
        achievements[-1,seed-10] = True
        np.savez_compressed(directory/f'episode_{seed}.npz',actions=np.zeros(length,int),
            rewards=np.full(length,.25,np.float32),done=done,truncated=truncated,
            resets=np.arange(length)==0,achievements=achievements,life_steps=np.arange(length),
            obs=np.array(['forbidden'],dtype=object))
    np.savez_compressed(directory/'episode_12_partial.npz',actions=np.zeros(1,int))
    write(directory/'failure.json',dict(stage='failed',completed_episodes=2))
    return directory


def test_evaluation_reconstructs_capped_survival_return_and_missing_episodes(tmp_path):
    directory = evaluation_fixture(tmp_path)
    value,episodes = analysis.reconstruct_evaluation(directory,dict(name=directory.name,mode='dynamic',seed=0))
    metrics = value['observed_episode_metrics']
    assert metrics['episodes'] == 2 and metrics['deaths'] == metrics['censored'] == 1
    assert metrics['mean_capped_life_length'] == 2.5 and metrics['mean_return'] == .625
    np.testing.assert_allclose(metrics['horizon_achievement_score'],50)
    assert metrics['restricted_mean_survival_identified']
    assert value['missing_world_seeds'] == [12] and not value['full_evaluation_available']
    assert len(value['partial_episode_files']) == 1 and len(episodes) == 2
    write(directory/'summary.json',dict(stage='complete',**dict(metrics,mean_return=100)))
    reconstructed,_ = analysis.reconstruct_evaluation(directory,dict(name=directory.name))
    assert any(row['field']=='mean_return' for row in reconstructed['mismatches'])


def test_early_native_censoring_blocks_restricted_survival_interpretation(tmp_path):
    directory = evaluation_fixture(tmp_path,early=True)
    observed,_ = analysis.reconstruct_evaluation(directory,dict(name=directory.name))
    assert observed['observed_episode_metrics']['early_native_censoring']
    assert not observed['observed_episode_metrics']['restricted_mean_survival_identified']


def test_missing_columns_reject_without_loading_images(tmp_path):
    path = tmp_path/'broken.npz'
    np.savez_compressed(path,actions=np.zeros((1,1),int),obs=np.array(['forbidden'],dtype=object))
    with pytest.raises(ValueError,match='missing'):
        analysis.selected_npz(path,analysis.TRAIN_COLUMNS)

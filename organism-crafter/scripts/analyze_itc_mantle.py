"""Reconstruct saved Mantle outcomes on CPU without loading image arrays.

Training prefixes pool completed episodes within each trained seed. Frozen
evaluation uses the saved first-life horizon outcomes and keeps censoring explicit.
Missing or interrupted children remain in the output. No efficacy inference or
across-seed significance calculation is performed.
"""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from organism.eval.crafter_metrics import crafter_score, success_rates

METRIC_SOURCE = "https://github.com/danijar/crafter/blob/main/analysis/common.py"
TRAIN_COLUMNS = ("actions", "rewards", "done", "resets", "episode_ids", "steps",
                 "episode_achievements", "episode_returns", "episode_lengths")
EVAL_COLUMNS = ("actions", "rewards", "done", "truncated", "resets", "achievements", "life_steps")
COUNTERS = ("real_policy", "world_model", "tokenizer", "imagined_policy")


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    if path.stat().st_size > 8 * 1024 ** 2:
        raise ValueError("JSON source exceeds eight MiB: " + str(path))
    return json.loads(path.read_text())


def selected_npz(path, columns):
    """Bound uncompressed selected members before NumPy allocates them."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]
        if len(names) != len(set(names)) or len(names) > 128:
            raise ValueError("duplicate or excessive NPZ members")
        selected = [member for member in members if member.filename in {name+'.npy' for name in columns}]
        if len(selected) != len(columns) or sum(member.file_size for member in selected) > 256 * 1024 ** 2:
            raise ValueError("missing or oversized selected NPZ columns")
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in columns}
    for name, array in arrays.items():
        digest.update(name.encode())
        digest.update(str((array.shape, str(array.dtype))).encode())
        digest.update(array.tobytes())
    return arrays, dict(path=str(path.resolve()), selected_columns=list(columns),
                        selected_arrays_sha256=digest.hexdigest(), image_members_read=False)


def compare(reported, reconstructed):
    if reported is None or reconstructed is None:
        return reported is None and reconstructed is None
    if isinstance(reported, (int, float, list)) and isinstance(reconstructed, (int, float, list)):
        return bool(np.shape(reported) == np.shape(reconstructed) and
                    np.allclose(reported, reconstructed, rtol=1e-5, atol=1e-5, equal_nan=False))
    return reported == reconstructed


def compare_fields(reported, reconstructed, fields, source):
    return [dict(source=str(source), field=field, reported=reported.get(field),
                 reconstructed=reconstructed.get(field)) for field in fields
            if not compare(reported.get(field), reconstructed.get(field))]


class PrefixMetrics:
    def __init__(self):
        self.count = self.return_sum = self.length_sum = 0
        self.successes, self.seen, self.recent, self.live = None, set(), deque(), {}

    def add(self, raw, previous_step):
        actions, done, reset, steps = (raw[k] for k in ("actions", "done", "resets", "steps"))
        if actions.ndim != 2 or not 1 <= actions.shape[0] <= 48 or not 1 <= actions.shape[1] <= 256:
            raise ValueError("real acquisition must have shape (1..48,1..256)")
        shape = actions.shape
        if not np.issubdtype(actions.dtype,np.integer) or np.any(actions < 0) or np.any(actions >= 17):
            raise ValueError('invalid real action column')
        if any(raw[key].shape != shape for key in TRAIN_COLUMNS if key != "episode_achievements"):
            raise ValueError("real outcome columns have different acquisition shapes")
        achievements = raw["episode_achievements"]
        if achievements.ndim != 3 or achievements.shape[:2] != shape or not 1 <= achievements.shape[-1] <= 256:
            raise ValueError("invalid achievement axis")
        if (done.dtype != bool or reset.dtype != bool or not np.issubdtype(steps.dtype, np.integer)
                or np.any(steps < 0) or not np.array_equal(reset[:, 1:], done[:, :-1])
                or not np.array_equal(reset, steps == 0) or not np.isin(achievements, [0, 1]).all()):
            raise ValueError("invalid real boundary, life-step or achievement instrument")
        for name in ("rewards", "episode_returns", "episode_lengths"):
            if not np.isfinite(raw[name]).all():
                raise ValueError("nonfinite real outcome column: " + name)
        if self.successes is None:
            self.successes = np.zeros(achievements.shape[-1], np.int64)
        if len(self.successes) != achievements.shape[-1]:
            raise ValueError("achievement definition changed between cycles")
        batch, time_axis = shape
        for t in range(time_axis):
            for stream in range(batch):
                name, step = str(raw["episode_ids"][stream, t]), int(steps[stream, t])
                old = self.live.get(stream)
                if step == 0:
                    if old is not None and not old[3]:
                        raise ValueError("new life replaced an unfinished observed life")
                    old = (name, 0, np.float32(0), False, True)
                elif old is None:
                    old = (name, step, np.float32(0), False, False)
                if old[0] != name or old[1] != step or old[3]:
                    raise ValueError("life history is duplicated or nonconsecutive")
                reward = np.float32(old[2] + raw["rewards"][stream, t])
                boundary = bool(done[stream, t])
                self.live[stream] = (name, step+1, reward, boundary, old[4])
                if not boundary:
                    continue
                if name in self.seen:
                    raise ValueError("completed episode identity appeared twice")
                length, episode_return = int(raw["episode_lengths"][stream, t]), float(raw["episode_returns"][stream, t])
                if length != step+1 or old[4] and not np.isclose(episode_return, reward, rtol=1e-5, atol=1e-5):
                    raise ValueError("terminal length or return disagrees with transition rows")
                self.seen.add(name)
                self.count += 1
                self.return_sum += episode_return
                self.length_sum += length
                self.successes += achievements[stream, t].astype(np.int64)
                self.recent.append((previous_step+(t+1)*batch, episode_return))
        return actions.size

    def summary(self, step):
        while self.recent and self.recent[0][0] <= step-50000:
            self.recent.popleft()
        if not self.count:
            return dict(completed_episodes=0, accumulated_score=None, return_mean=None,
                        return_last_50000_interactions=None, episode_length_mean=None, per_achievement=None)
        rates = self.successes/self.count
        return dict(completed_episodes=self.count, accumulated_score=float(crafter_score(100*rates)),
            return_mean=self.return_sum/self.count, episode_length_mean=self.length_sum/self.count,
            return_last_50000_interactions=float(np.mean([row[1] for row in self.recent])) if self.recent else None,
            per_achievement=rates.tolist())


def update_trace(path, last):
    if not path.is_file():
        return None
    counts, imagined = dict.fromkeys(COUNTERS, 0), False
    with path.open() as stream:
        for line in stream:
            if len(line) > 65536:
                raise ValueError("update trace line exceeds 64 KiB")
            row = json.loads(line)
            component = row["component"]
            if component == "tokenizer":
                imagined = True
                counts["tokenizer"] += 1
                if row.get("update") != counts["tokenizer"]:
                    raise ValueError("nonconsecutive tokenizer invocation trace")
            elif component in ("policy", "world_model"):
                value = row["step"]
                if type(value) is not int or value < 1 or last[component] is not None and value != last[component]+1:
                    raise ValueError("nonconsecutive optimizer step trace")
                last[component] = value
                if component == "world_model":
                    imagined = True
                    counts["world_model"] += 1
                else:
                    counts["imagined_policy" if imagined else "real_policy"] += 1
            else:
                raise ValueError("unknown update trace component")
    return counts


def reconstruct_training(directory, identity):
    config, status = read_json(directory/'config.json', {}), read_json(directory/'status.json', {})
    summary = read_json(directory/'summary.json')
    cfg = config.get('resolved_config', {})
    aggregate, prefix, total = PrefixMetrics(), True, 0
    counts, last, traces_complete = dict.fromkeys(COUNTERS, 0), dict(policy=0, world_model=0), True
    rows, mismatches, sources, errors = [], [], [], []
    cycles = sorted(directory.glob('cycle_[0-9][0-9][0-9][0-9][0-9][0-9]')) if directory.exists() else []
    for expected_index, cycle in enumerate(cycles):
        index = int(cycle.name.split('_')[1])
        if index != expected_index:
            aggregate.live.clear()
        prefix = prefix and index == expected_index
        try:
            raw, source = selected_npz(cycle/'real_rollout.npz', TRAIN_COLUMNS)
            sources.append(source)
            if cfg.get('batch_size') is not None and cfg.get('rollout_horizon') is not None:
                if raw['actions'].shape != (cfg['batch_size'],cfg['rollout_horizon']):
                    raise ValueError('acquisition shape differs from the saved collection configuration')
            acquisition = aggregate.add(raw, total)
            total += acquisition
            value = aggregate.summary(total)
            record = dict(identity, cycle=index, acquired_interactions=acquisition, available_interactions=total,
                environment_steps=total if prefix else None, prefix_complete=prefix, source=source['path'], **value)
            if not prefix:
                record['observed_episode_score'] = record['accumulated_score']
                record['accumulated_score'] = None
            saved = read_json(cycle/'metrics.json')
            if saved is not None and prefix:
                mismatches += compare_fields(saved, value, value, cycle/'metrics.json')
            acquisition_record = read_json(cycle/'acquisition.json')
            if acquisition_record is not None and prefix:
                mismatches += compare_fields(acquisition_record, dict(environment_steps=total), ['environment_steps'], cycle/'acquisition.json')
                if traces_complete and acquisition_record.get('counters_before_updates') is not None:
                    mismatches += compare_fields(acquisition_record['counters_before_updates'],counts,COUNTERS,cycle/'acquisition.json')
            observed = update_trace(cycle/'updates.jsonl', last)
            if observed is None:
                traces_complete = False
                last = dict(policy=None, world_model=None)
            else:
                for key in COUNTERS:
                    counts[key] += observed[key]
                for file, key in [('real_policy.json','real_policy'), ('world_model.json','world_model')]:
                    stage = read_json(cycle/file)
                    if stage is not None:
                        delta = stage['after']-stage['before']
                        if delta != observed[key]:
                            mismatches.append(dict(source=str(cycle/file), field='optimizer_delta', reported=delta, reconstructed=observed[key]))
                imagined_stages = [read_json(path) for path in sorted(cycle.glob('imagined_policy_*.json'))]
                imagined_delta = sum(stage['after']-stage['before'] for stage in imagined_stages)
                if imagined_delta != observed['imagined_policy']:
                    mismatches.append(dict(source=str(cycle/'imagined_policy_*.json'),field='optimizer_delta',
                        reported=imagined_delta,reconstructed=observed['imagined_policy']))
            saved_counts = read_json(cycle/'counters.json')
            if saved_counts is not None and traces_complete and prefix:
                mismatches += compare_fields(saved_counts, counts, COUNTERS, cycle/'counters.json')
            record.update(counter_prefix_complete=traces_complete and prefix,
                          actual_cycle_counters=observed, observed_cumulative_counters=dict(counts),
                          update_trace_source=str(cycle/'updates.jsonl'))
            rows.append(record)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            prefix = traces_complete = False
            aggregate.live.clear()
            errors.append(dict(source=str(cycle), error_type=type(error).__name__, error=str(error)))
            rows.append(dict(identity, cycle=index, prefix_complete=False, acquired_interactions=None,
                             environment_steps=None, source=str(cycle), error=str(error)))
    value = aggregate.summary(total)
    if summary is not None and prefix:
        mismatches += compare_fields(summary, dict(environment_steps=total), ['environment_steps'], directory/'summary.json')
        if summary.get('metrics') is not None:
            mismatches += compare_fields(summary['metrics'], value, value, directory/'summary.json')
        if traces_complete:
            mismatches += compare_fields(summary.get('counters', {}), counts, COUNTERS, directory/'summary.json')
    return dict(identity, kind='training', execution_stage=(summary or status).get('stage', 'unavailable'),
        available_cycles=len(cycles), available_interactions=total, prefix_complete=prefix and bool(cycles),
        metrics=value if prefix and cycles else None, counter_prefix_complete=traces_complete and bool(cycles),
        observed_cumulative_counters=counts if traces_complete and cycles else None,
        metrics_unavailable_reason='no completed episodes' if cycles and not aggregate.count else ('no valid acquisition prefix' if not cycles or not prefix else None),
        declared_training_seed=config.get('seed', identity.get('seed')), resolved_config=cfg,
        observed_optimizer_steps=status.get('observed_optimizer_steps'),
        sources=sources, mismatches=mismatches, source_errors=errors), rows


def reconstruct_evaluation(directory, identity):
    config = read_json(directory/'config.json', {})
    claimed, failure = read_json(directory/'summary.json'), read_json(directory/'failure.json', {})
    expected = config.get('world_seeds', [])
    horizon = config.get('horizon')
    rows, sources, errors = [], [], []
    for path in sorted(directory.glob('episode_*.npz')) if directory.exists() else []:
        match = re.fullmatch(r'episode_([0-9]+)\.npz', path.name)
        if not match:
            continue  # Explicit *_partial files are counted separately below.
        try:
            raw, source = selected_npz(path, EVAL_COLUMNS)
            sources.append(source)
            length = len(raw['actions'])
            if not 1 <= length <= 10000 or any(raw[k].shape != (length,) for k in EVAL_COLUMNS if k != 'achievements'):
                raise ValueError('evaluation columns have inconsistent horizons')
            done, truncated = raw['done'], raw['truncated']
            if (done.dtype != bool or truncated.dtype != bool or raw['resets'].dtype != bool
                    or not np.array_equal(raw['life_steps'], np.arange(length)) or not raw['resets'][0]
                    or raw['resets'][1:].any() or done[:-1].any() or np.any(truncated & ~done)
                    or not np.isfinite(raw['rewards']).all() or raw['achievements'].ndim != 2
                    or raw['achievements'].shape[0] != length or not 1 <= raw['achievements'].shape[1] <= 256
                    or not np.isin(raw['achievements'], [0,1]).all()
                    or np.any(np.diff(raw['achievements'].astype(int),axis=0) < 0)):
                raise ValueError('invalid first-life evaluation instrument')
            if horizon is None or length > horizon or not done[-1] and length != horizon:
                raise ValueError('saved episode does not reach a boundary or the declared horizon')
            death = bool(done[-1] and not truncated[-1])
            reason = 'death' if death else ('environment_time_limit' if done[-1] else 'administrative_cap')
            rows.append(dict(identity, world_seed=int(match[1]), length=length,
                episode_return=float(raw['rewards'].sum()), death=death, censored=not death,
                end_reason=reason, achievements=raw['achievements'][-1].astype(int).tolist(), source=source['path']))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            errors.append(dict(source=str(path), error_type=type(error).__name__, error=str(error)))
    value = None
    if rows:
        rates = success_rates([row['achievements'] for row in rows])
        early = any(row['end_reason']=='environment_time_limit' and row['length'] < horizon for row in rows)
        value = dict(episodes=len(rows), deaths=sum(row['death'] for row in rows), censored=sum(row['censored'] for row in rows),
            mean_capped_life_length=float(np.mean([row['length'] for row in rows])),
            mean_return=float(np.mean([row['episode_return'] for row in rows])),
            horizon_success_rates_percent=rates.tolist(), horizon_achievement_score=float(crafter_score(rates)),
            early_native_censoring=early, restricted_mean_survival_identified=not early)
    mismatches = []
    if claimed is not None and value is not None:
        mismatches += compare_fields(claimed, value, value, directory/'summary.json')
    episode_summary = read_json(directory/'episodes.json')
    if episode_summary is not None:
        by_seed = {row['world_seed']: row for row in rows}
        for row in episode_summary:
            actual = by_seed.get(row['world_seed'])
            if actual is None:
                mismatches.append(dict(source=str(directory/'episodes.json'), field='missing_episode_file', reported=row['world_seed'], reconstructed=None))
            else:
                mismatches += compare_fields(row, actual, ['length','episode_return','death','censored','end_reason','achievements'], directory/'episodes.json')
    available = {row['world_seed'] for row in rows}
    return dict(identity, kind='evaluation', condition=config.get('condition',identity.get('condition')),
        execution_stage=(claimed or failure).get('stage','unavailable'), observed_episode_metrics=value,
        full_evaluation_available=bool(expected) and available == set(expected) and not errors,
        missing_world_seeds=sorted(set(expected)-available), unexpected_world_seeds=sorted(available-set(expected)),
        partial_episode_files=[str(p) for p in directory.glob('episode_*_partial.npz')],
        metrics_unavailable_reason=None if rows else 'no complete first-life episode files',
        sources=sources, mismatches=mismatches, source_errors=errors), rows


def write_csv(path, rows):
    flat = [{key: json.dumps(value,separators=(',',':')) if isinstance(value,(dict,list)) else value
             for key,value in row.items()} for row in rows]
    fields = sorted({key for row in flat for key in row}) or ['name']
    with path.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader(); writer.writerows(flat)


def analyze_job(job, out):
    job, out = Path(job).resolve(), Path(out).resolve()
    if not job.is_dir():
        raise ValueError('input job directory does not exist')
    manifest = read_json(job/'run.json', {})
    planned = {row['name']: row for row in manifest.get('jobs', [])}
    for path in job.iterdir():
        if path.is_dir() and path.name.startswith(('pilot_','train_','eval_')):
            planned.setdefault(path.name,dict(name=path.name,kind='evaluation' if path.name.startswith('eval_') else 'training'))
    attempts = {row.get('name'): row for row in manifest.get('attempts', [])}
    arms, training, evaluations, episodes = [], [], [], []
    for name, entry in planned.items():
        if Path(name).name != name:
            raise ValueError('manifest child name is not a local directory name')
        identity = dict(name=name,mode=entry.get('mode'),seed=entry.get('seed'),pilot=entry.get('pilot',name.startswith('pilot_')))
        try:
            if entry.get('kind') == 'evaluation':
                arm, rows = reconstruct_evaluation(job/name,identity)
                episodes.extend(rows)
                evaluations.append(dict(identity,condition=arm['condition'],execution_stage=arm['execution_stage'],
                    full_evaluation_available=arm['full_evaluation_available'],**(arm['observed_episode_metrics'] or {})))
            elif entry.get('kind') == 'training':
                arm, rows = reconstruct_training(job/name,identity)
                training.extend(rows)
            else:
                arm = dict(identity,kind=entry.get('kind'),source_errors=[],mismatches=[],analysis_status='unsupported child schema')
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            arm = dict(identity,kind=entry.get('kind'),source_errors=[dict(error_type=type(error).__name__,error=str(error))],mismatches=[])
        arm['runner_attempt'] = attempts.get(name,dict(status='not recorded or unstarted'))
        arms.append(arm)
    result = dict(schema_version=1,purpose='independent_saved_outcome_reconstruction',source_job=str(job),
        replication_unit='independently trained seed; worlds and episodes are within-seed observations',
        official_metric_source=METRIC_SOURCE, scientific_efficacy_claim=False,
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        metric_helper_sha256=hashlib.sha256((ROOT/'organism/eval/crafter_metrics.py').read_bytes()).hexdigest(),
        arms=arms,comparison_mismatches=sum(len(row['mismatches']) for row in arms),
        source_errors=sum(len(row['source_errors']) for row in arms),
        series=dict(training='training_prefix.csv',evaluation='evaluation_summary.csv',episodes='evaluation_episodes.csv'))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'training_prefix.csv',training)
    write_csv(out/'evaluation_summary.csv',evaluations)
    write_csv(out/'evaluation_episodes.csv',episodes)
    with (out/'analysis.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(argv)
    result = analyze_job(args.job,args.out)
    print(json.dumps(dict(analysis=str(args.out/'analysis.json'),arms=len(result['arms']),
        comparison_mismatches=result['comparison_mismatches'],source_errors=result['source_errors'])))
    return int(bool(result['comparison_mismatches'] or result['source_errors']))


if __name__ == '__main__':
    raise SystemExit(main())

"""Crafter score and reward % (SPEC_v3.md section 3.2).

Matches danijar/crafter analysis/common.py: success rate per achievement = percent of episodes that
unlocked it, over all episodes that ended within the step budget; score = geometric mean with a 1% offset,
computed per seed; the reported value is the mean and population std over seeds.
"""
import numpy as np


def success_rates(episode_achievements):
    """episode_achievements: (n_episodes, n_achievements) bool or 0/1 -> (n_achievements,) percent."""
    a = np.asarray(episode_achievements, dtype=float)
    return 100.0 * (a >= 1).mean(0)


def crafter_score(percents):
    percents = np.asarray(percents, dtype=float)
    assert (0 <= percents).all() and (percents <= 100).all()
    return np.exp(np.nanmean(np.log(1 + percents), -1)) - 1


def reward_percent(percents):
    return np.nanmean(np.asarray(percents, dtype=float), -1)


def over_seeds(per_seed_percents):
    """per_seed_percents: (n_seeds, n_achievements). Returns score mean, score std, reward% mean, reward% std."""
    p = np.asarray(per_seed_percents, dtype=float)
    s = crafter_score(p)
    r = reward_percent(p)
    return float(np.nanmean(s)), float(np.nanstd(s)), float(np.nanmean(r)), float(np.nanstd(r))


def decision_metrics(predicted_returns, actual_returns, predicted_death=None, actual_death=None,
                     death_threshold=0.5):
    """Evaluate candidate sequences from matched start states, within one training run.

    Returns have shape (states, candidates); larger is better. Candidate ties use
    NumPy's first-maximum rule. Regret compares the selected sequence with the best
    supplied candidate, not an optimal policy. Cases are not independent training
    replications. Stochastic outcomes must use a declared, matched sampling rule.

    Peak working memory is O(states * candidates), excluding the supplied arrays.
    Pairwise ranking uses at most O(states) extra memory per candidate pair.
    Missing/nonfinite inputs fail rather than silently excluding failed predictions.
    """
    pred, actual = (np.asarray(x, dtype=float) for x in (predicted_returns, actual_returns))
    if pred.ndim != 2 or pred.shape != actual.shape or min(pred.shape) == 0:
        raise ValueError("returns must have matching nonempty (states, candidates) shapes")
    if not np.isfinite(pred).all() or not np.isfinite(actual).all():
        raise ValueError("returns contain nonfinite values; preserve and investigate the failed cases")
    chosen = np.argmax(pred, axis=1)
    selected = actual[np.arange(len(actual)), chosen]
    regret = actual.max(axis=1) - selected
    correct, pairs = 0, 0
    for i in range(pred.shape[1]):
        for j in range(i):
            true_order = np.sign(actual[:, i] - actual[:, j])
            predicted_order = np.sign(pred[:, i] - pred[:, j])
            valid = true_order != 0
            correct += int(np.sum(valid & (predicted_order == true_order)))
            pairs += int(valid.sum())
    error = pred - actual
    result = dict(n_states=len(actual), n_candidates=pred.shape[1],
                  return_bias=float(error.mean()), return_mae=float(np.abs(error).mean()),
                  return_rmse=float(np.sqrt(np.square(error).mean())),
                  mean_candidate_regret=float(regret.mean()), max_candidate_regret=float(regret.max()),
                  best_candidate_fraction=float(np.mean(regret == 0)),
                  ordered_pairs=pairs, correct_ordered_pairs=correct,
                  pairwise_accuracy=None if pairs == 0 else correct / pairs,
                  tie_rule="first maximum", replication_unit="training run")
    if (predicted_death is None) != (actual_death is None):
        raise ValueError("supply both predicted_death and actual_death, or neither")
    if predicted_death is not None:
        prob, dead = (np.asarray(x, dtype=float) for x in (predicted_death, actual_death))
        if prob.shape != pred.shape or dead.shape != pred.shape:
            raise ValueError("death arrays must match return shapes")
        if not np.isfinite(prob).all() or not np.isfinite(dead).all():
            raise ValueError("death arrays contain nonfinite values")
        if not ((0 <= prob) & (prob <= 1)).all() or not np.isin(dead, [0, 1]).all():
            raise ValueError("death predictions must be probabilities and labels must be binary")
        if not np.isfinite(death_threshold) or not 0 <= death_threshold <= 1:
            raise ValueError("death_threshold must be a probability")
        n_death = int(dead.sum())
        misses = int(((prob < death_threshold) & (dead == 1)).sum())
        n_safe = int((dead == 0).sum())
        false_alarms = int(((prob >= death_threshold) & (dead == 0)).sum())
        result.update(death_threshold=float(death_threshold), death_cases=n_death,
                      missed_deaths=misses, death_false_negative_rate=None if not n_death else misses / n_death,
                      safe_cases=n_safe, false_death_alarms=false_alarms,
                      death_false_positive_rate=None if not n_safe else false_alarms / n_safe,
                      death_brier=float(np.square(prob - dead).mean()))
    return result


def decision_gate(metrics, *, max_regret, min_pairwise_accuracy, max_death_false_negative_rate,
                  max_death_false_positive_rate):
    """Apply registered thresholds; missing positive or negative hazard cases fail closed.

    Passing these checks is not certification of a model, an inference of training
    stability, or permission to tune on final evaluation worlds.
    """
    if not np.isfinite(max_regret) or max_regret < 0:
        raise ValueError("max_regret must be finite and nonnegative")
    for threshold in (min_pairwise_accuracy, max_death_false_negative_rate, max_death_false_positive_rate):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("accuracy and hazard thresholds must be probabilities")
    regret = metrics.get("mean_candidate_regret")
    rank = metrics.get("pairwise_accuracy")
    hazard = metrics.get("death_false_negative_rate")
    false_alarm = metrics.get("death_false_positive_rate")
    checks = dict(regret=regret is not None and np.isfinite(regret) and regret <= max_regret,
                  ranking=rank is not None and np.isfinite(rank) and rank >= min_pairwise_accuracy,
                  hazard=metrics.get("death_cases", 0) > 0 and hazard is not None
                  and np.isfinite(hazard) and hazard <= max_death_false_negative_rate,
                  false_alarm=metrics.get("safe_cases", 0) > 0 and false_alarm is not None
                  and np.isfinite(false_alarm) and false_alarm <= max_death_false_positive_rate)
    return dict(passes=bool(all(checks.values())), checks={k: bool(v) for k, v in checks.items()})

"""Non-training CPU cases for the bounded event archive and replay views.

Fixtures use 2x2 RGB frames, four live records, and short deterministic histories.
"""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from organism.models.event_memory import EventMemory


def memory(**kwargs):
    return EventMemory("life-a", capacity=4, recent_capacity=2, frame_shape=(2, 2, 3), **kwargs)


def clip(mem, end, *, reward=None, reward_events=None, terminal=False, episode="life-a",
         sentinel=None, sentinel_after=0, **kwargs):
    n = min(4, end)
    times = np.arange(end - n, end + 1)
    pixels = times % 251
    if sentinel is not None:
        pixels = np.where(times > sentinel_after, sentinel, pixels)
    observations = np.broadcast_to(pixels[:, None, None, None], (n + 1, 2, 2, 3)).astype(np.uint8)
    actions = np.arange(end - n, end, dtype=np.int64) % 17
    events = {} if reward_events is None else reward_events
    rewards = np.array([events.get(t, 0.) for t in range(end - n, end)], dtype=float)
    if reward is not None:
        rewards[-1] = reward
    terminated, truncated = np.zeros(n, bool), np.zeros(n, bool)
    terminated[-1] = terminal
    return mem.record_clip(episode, end - n, observations, actions, rewards, terminated, truncated, **kwargs)


def test_exact_historical_snapshot_survives_future_writes_and_evictions():
    mem = memory(seed=3)
    for end in (4, 8, 12, 16):
        clip(mem, end)
    saved = mem.snapshot(16)
    before = mem.read(saved)
    for end in range(20, 100, 4):
        clip(mem, end, sentinel=199, sentinel_after=16)
    assert mem.read(saved) == before
    assert tuple(record.event_id for record in before) == tuple(x for x in saved.ids if x is not None)
    assert all(record.end_step <= saved.anchor_step for record in before)
    assert saved.mask == (True, True, True, True)
    assert len(set(mem.live_ids)) == len(mem.live_ids) == 4
    assert any(record.event_id not in mem.live_ids for record in before)
    pinned_bytes = mem.payload_bytes
    mem.release(saved)
    assert mem.payload_bytes < pinned_bytes
    with pytest.raises(ValueError, match="released"):
        mem.read(saved)


def test_future_sentinel_does_not_change_past_view():
    left, right = memory(seed=7), memory(seed=7)
    for mem in (left, right):
        clip(mem, 4)
        clip(mem, 8)
    a, b = left.snapshot(8), right.snapshot(8)
    clip(left, 12, sentinel=11, sentinel_after=8)
    clip(right, 12, sentinel=222, sentinel_after=8)
    assert left.read(a) == right.read(b)
    assert a.ids == b.ids and a.rng_state == b.rng_state
    with pytest.raises(ValueError, match="precedes"):
        left.snapshot(8)


def test_recent_and_older_reservoir_are_disjoint_and_deterministic():
    a, b = memory(seed=19), memory(seed=19)
    for end in range(4, 84, 4):
        assert clip(a, end) == clip(b, end)
    first, second = a.snapshot(80), b.snapshot(80)
    assert first == second
    assert first.older_seen == 18
    assert set(first.recent_ids).isdisjoint(first.reservoir_ids)
    recent_end = [a._archive[x].end_step for x in first.recent_ids]
    assert recent_end == [76, 80]
    assert all(a._archive[x].end_step <= 72 for x in first.reservoir_ids)
    assert a.retained_bytes <= a.max_archive_bytes


def test_periodic_reward_write_is_deduplicated_and_conflicts_fail():
    mem = memory()
    assert clip(mem, 1) is None
    assert clip(mem, 1) is None
    with pytest.raises(ValueError, match="conflicting"):
        clip(mem, 1, reward=1.)
    early = clip(mem, 2, reward=1.)
    history = {1: 1.}
    periodic_reward = clip(mem, 4, reward=1., reward_events=history)
    assert clip(mem, 4, reward=1., reward_events=history) == periodic_reward
    assert mem.live_ids == (early, periodic_reward)
    with pytest.raises(ValueError, match="conflicting"):
        clip(mem, 4, reward=2., reward_events=history)
    with pytest.raises(ValueError, match="out of order"):
        clip(mem, 3, reward_events=history)


def test_cap_failure_is_atomic_including_rng_and_snapshot_state():
    mem = memory(seed=91)
    for end in (4, 8, 12, 16):
        clip(mem, end)
    saved = mem.snapshot(16)
    before = (mem.live_ids, mem.payload_bytes, mem._rng.getstate(), mem._older_seen,
              mem._last_anchor, dict(mem._fingerprints), dict(mem._snapshots),
              dict(mem._frame_facts), dict(mem._transition_facts))
    mem.max_archive_bytes = 1
    with pytest.raises(MemoryError, match="cap"):
        clip(mem, 20)
    after = (mem.live_ids, mem.payload_bytes, mem._rng.getstate(), mem._older_seen,
             mem._last_anchor, dict(mem._fingerprints), dict(mem._snapshots),
             dict(mem._frame_facts), dict(mem._transition_facts))
    assert after == before
    assert all(record.end_step <= 16 for record in mem.read(saved))
    with pytest.raises(MemoryError, match="cap"):
        mem.snapshot(20)
    assert mem._last_anchor == 16 and len(mem._snapshots) == 1


def test_records_copy_inputs_and_expose_immutable_views():
    mem = memory()
    obs, actions, rewards = np.ones((2, 2, 2, 3), np.uint8), np.array([5]), np.array([1.])
    boundary = np.zeros(1, bool)
    mem.record_clip("life-a", 0, obs, actions, rewards, boundary, boundary)
    record = mem.read(mem.snapshot(1))[0]
    obs[:] = 201
    actions[:] = 2
    rewards[:] = -3.
    arrays = record.arrays()
    assert np.all(arrays["observations"] == 1)
    assert arrays["actions"].tolist() == [5] and arrays["rewards"].tolist() == [1.]
    with pytest.raises(ValueError):
        arrays["observations"].setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        record.encoder_version = "changed"


def test_episode_timing_reset_and_version_validation():
    mem = memory()
    with pytest.raises(ValueError, match="episode"):
        clip(mem, 4, episode="other")
    with pytest.raises(ValueError, match="exceeds"):
        clip(mem, 4, anchor_step=3)
    obs = np.zeros((5, 2, 2, 3), np.uint8)
    boundaries = np.array([False, True, False, False])
    with pytest.raises(ValueError, match="cross"):
        mem.record_clip("life-a", 0, obs, np.zeros(4, int), np.zeros(4), boundaries, np.zeros(4, bool))
    clip(mem, 4, terminal=True)
    with pytest.raises(ValueError, match="closed"):
        clip(mem, 8)
    fresh = memory()
    clip(fresh, 4, encoder_version="encoder-a")
    with pytest.raises(ValueError, match="provenance"):
        clip(fresh, 4, encoder_version="encoder-b")
    foreign = memory().snapshot(0)
    with pytest.raises(ValueError, match="foreign"):
        fresh.read(foreign)


@pytest.mark.parametrize("changed", ["observations", "actions", "rewards", "terminated", "truncated"])
def test_overlapping_facts_reject_contradictions_without_mutation(changed):
    mem = memory()
    assert clip(mem, 1) is None  # facts from a non-write must still constrain later clips
    obs = np.broadcast_to(np.arange(5)[:, None, None, None], (5, 2, 2, 3)).astype(np.uint8)
    args = dict(observations=obs, actions=np.arange(4), rewards=np.zeros(4),
                terminated=np.zeros(4, bool), truncated=np.zeros(4, bool))
    if changed == "observations":
        args[changed][1] = 99  # shared endpoint of the earlier one-transition clip
    else:
        args[changed][0] = 1 if changed != "actions" else 3
    before = (mem.live_ids, mem._last_anchor, mem._rng.getstate(), dict(mem._archive),
              dict(mem._fingerprints), dict(mem._frame_facts), dict(mem._transition_facts))
    with pytest.raises(ValueError, match="conflicting|cross"):
        mem.record_clip("life-a", 0, **args)
    after = (mem.live_ids, mem._last_anchor, mem._rng.getstate(), dict(mem._archive),
             dict(mem._fingerprints), dict(mem._frame_facts), dict(mem._transition_facts))
    assert before == after
    assert clip(mem, 4) is not None  # the matching overlap remains admissible

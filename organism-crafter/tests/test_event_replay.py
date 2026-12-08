"""Causal prefix reconstruction and bounded persistence without training."""
import json

import numpy as np
import pytest

from organism.models.event_memory import EventMemory
from organism.models.event_replay import EventReplayJournal


def make(episode="a", seed=4):
    return EventMemory(episode, capacity=4, recent_capacity=2, frame_shape=(2, 2, 3), seed=seed)


def offer(memory, end, sentinel=0):
    # Consistent observations at shared boundaries; only new last frames vary.
    frames = np.stack([np.full((2, 2, 3), t % 251, np.uint8) for t in range(end - 4, end + 1)])
    if sentinel:
        frames[1:] = sentinel
    memory.record_clip(memory.episode_id, end - 4, frames, np.zeros(4, int), np.zeros(4),
                       np.zeros(4, bool), np.zeros(4, bool))


def ingest(journal, memory, step):
    snapshot = memory.snapshot(step)
    records = memory.read(snapshot)
    try:
        changed = journal.record_state(snapshot.episode_id, step, snapshot.recent_ids, snapshot.reservoir_ids,
                                       records, snapshot.older_seen, snapshot.rng_state)
    finally:
        memory.release(snapshot)
    return records, changed


def test_checkpoint_delta_views_match_actual_retention_at_every_prefix():
    memory, journal, expected = make(), EventReplayJournal(checkpoint_interval=3), {}
    for step in range(41):
        if step and step % 4 == 0:
            offer(memory, step)
        expected[step], _ = ingest(journal, memory, step)
    for step, records in expected.items():
        assert journal.view("a", step) == records
    episode = journal._episodes["a"]
    assert len(episode["changes"]) == 11
    assert len(episode["checkpoint_indices"]) == 4
    assert len(episode["changes"]) < episode["highwater"]
    assert any(c.recent_drop == 1 and len(c.recent_append) == 1 for c in episode["changes"])


def test_future_writes_do_not_change_past_or_rely_on_final_selection():
    memory, journal = make(), EventReplayJournal(checkpoint_interval=3)
    for end in range(4, 21, 4):
        offer(memory, end)
        ingest(journal, memory, end)
    past = journal.view("a", 12)
    for end in range(24, 65, 4):
        offer(memory, end)
        ingest(journal, memory, end)
    assert journal.view("a", 12) == past
    assert any(r.event_id not in memory.live_ids for r in past)
    with pytest.raises(ValueError, match="high-water"):
        journal.view("a", 65)


def test_serialized_restore_preserves_views_and_continued_retention():
    memory, journal = make(), EventReplayJournal(checkpoint_interval=3)
    for end in range(4, 33, 4):
        offer(memory, end)
        ingest(journal, memory, end)
    restored = EventReplayJournal.from_dict(json.loads(json.dumps(journal.to_dict())))
    for step in range(4, 33):
        assert restored.view("a", step) == journal.view("a", step)
        assert restored.selection("a", step) == journal.selection("a", step)
    offer(memory, 36)
    ingest(journal, memory, 36)
    ingest(restored, memory, 36)
    assert restored.to_dict() == journal.to_dict()


def test_gc_rebases_needed_prefix_and_releases_unreachable_payloads():
    memory, journal = make(), EventReplayJournal(checkpoint_interval=3)
    for end in range(4, 81, 4):
        offer(memory, end)
        ingest(journal, memory, end)
    expected = {step: journal.view("a", step) for step in range(50, 81)}
    before = journal.payload_bytes
    journal.release_before("a", 50)
    assert journal.payload_bytes < before
    with pytest.raises(ValueError, match="released"):
        journal.view("a", 49)
    for step, records in expected.items():
        assert journal.view("a", step) == records
    restored = EventReplayJournal.from_dict(json.loads(json.dumps(journal.to_dict())))
    assert restored.view("a", 50) == expected[50]
    journal.release_before("a", 81)
    assert journal.payload_bytes == 0


def test_cap_failure_is_atomic_for_payloads_changes_and_highwater():
    memory, journal = make(), EventReplayJournal()
    offer(memory, 4)
    ingest(journal, memory, 4)
    before = journal.to_dict()
    journal.max_archive_bytes = journal.retained_bytes
    offer(memory, 8)
    with pytest.raises(MemoryError, match="cap"):
        ingest(journal, memory, 8)
    after = journal.to_dict()
    after["max_archive_bytes"] = before["max_archive_bytes"]
    assert after == before
    assert journal.view("a", 4)
    with pytest.raises(ValueError):
        journal.view("a", 8)


def test_episode_future_anchor_and_payload_conflicts_rejected():
    memory, journal = make(), EventReplayJournal()
    offer(memory, 4)
    records, _ = ingest(journal, memory, 4)
    state = journal.selection("a", 4)
    with pytest.raises(ValueError, match="future"):
        journal.record_state("a", 3, state["recent_ids"], state["reservoir_ids"], records,
                             state["older_seen"], state["rng_state"])
    with pytest.raises(ValueError, match="another episode"):
        journal.record_state("b", 4, state["recent_ids"], state["reservoir_ids"], records,
                             state["older_seen"], state["rng_state"])
    empty = make("b")
    ingest(journal, empty, 0)
    assert journal.view("b", 0) == ()
    with pytest.raises(ValueError, match="high-water"):
        journal.view("c", 0)


def test_unchanged_anchors_add_no_history_or_rng_copies():
    memory, journal = make(), EventReplayJournal()
    ingest(journal, memory, 0)
    size, changes = journal.retained_bytes, journal._episodes["a"]["changes"]
    for step in range(1, 101):
        assert ingest(journal, memory, step)[1] is False
    assert journal._episodes["a"]["changes"] is changes
    assert journal.retained_bytes == size

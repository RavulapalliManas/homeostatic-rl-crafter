"""Causal CPU replay journal for EventMemory's actual retention decisions.

No retention algorithm is duplicated here. Selection changes use recent queue
edits and reservoir position edits; every 64 changes carries a full checkpoint.
Unchanged decision anchors retain only one observed high-water mark per life.
Immutable EventRecords remain strongly owned until all referencing prefixes go.

Default retained payload plus reachable metadata cap is 512 MiB. Candidate
dictionaries add pointer overhead during atomic writes; payload bytes are shared,
not copied. JSON export/base64 temporarily adds about 4/3 of payload bytes and
is an explicit CPU persistence operation, not a bounded device checkpoint path.
One writer per journal. Call release_before when replay evicts old prefixes.
"""
import base64
from bisect import bisect_right
from dataclasses import asdict, dataclass
import hashlib
import random

import numpy as np

from organism.models.event_memory import EventRecord, _bytes_used


@dataclass(frozen=True)
class Selection:
    recent_ids: tuple
    reservoir_ids: tuple
    older_seen: int
    rng_state: tuple


@dataclass(frozen=True)
class Change:
    step: int
    checkpoint: object = None
    recent_drop: int = 0
    recent_append: tuple = ()
    reservoir_length: int = 0
    reservoir_edits: tuple = ()
    older_seen: int = 0
    rng_state: object = None


def _tuples(value):
    return tuple(_tuples(x) for x in value) if isinstance(value, (tuple, list)) else value


def _ids(state):
    return state.recent_ids + state.reservoir_ids


def _apply(state, change):
    if change.checkpoint is not None:
        return change.checkpoint
    recent = state.recent_ids[change.recent_drop:] + change.recent_append
    reservoir = list(state.reservoir_ids[:change.reservoir_length])
    reservoir += [None] * (change.reservoir_length - len(reservoir))
    for index, event_id in change.reservoir_edits:
        reservoir[index] = event_id
    return Selection(recent, tuple(reservoir), change.older_seen,
                     state.rng_state if change.rng_state is None else change.rng_state)


def _delta(old, new, step):
    overlap = min(len(old.recent_ids), len(new.recent_ids))
    while overlap and old.recent_ids[-overlap:] != new.recent_ids[:overlap]:
        overlap -= 1
    edits = tuple((i, x) for i, x in enumerate(new.reservoir_ids)
                  if i >= len(old.reservoir_ids) or old.reservoir_ids[i] != x)
    return Change(step, recent_drop=len(old.recent_ids) - overlap, recent_append=new.recent_ids[overlap:],
                  reservoir_length=len(new.reservoir_ids), reservoir_edits=edits, older_seen=new.older_seen,
                  rng_state=None if new.rng_state == old.rng_state else new.rng_state)


def _validate_state(episode_id, step, state, records, known=None):
    if not isinstance(episode_id, str) or not episode_id or len(episode_id) > 128:
        raise ValueError("episode_id must be a nonempty bounded string")
    if type(step) is not int or not 0 <= step < 2 ** 63:
        raise ValueError("step must be a nonnegative bounded integer")
    ids = _ids(state)
    if len(ids) > 256 or len(set(ids)) != len(ids) or any(not isinstance(x, str) for x in ids):
        raise ValueError("selection requires at most 256 distinct event IDs")
    if type(state.older_seen) is not int or state.older_seen < len(state.reservoir_ids):
        raise ValueError("older_seen cannot be smaller than the reservoir")
    random.Random().setstate(state.rng_state)
    supplied = {record.event_id: record for record in records}
    if len(supplied) != len(records) or set(supplied) != set(ids):
        raise ValueError("records must match the complete selected ID set")
    for record in records:
        if not isinstance(record, EventRecord) or record.episode_id != episode_id or record.end_step > step:
            raise ValueError("record belongs to another episode or a future transition")
        if known is not None and known.get(record.event_id) is record:
            continue  # Immutable bytes already verified; never rehash a full bank per decision.
        arrays = record.arrays()
        n = record.end_step - record.start_step
        if not 0 <= record.start_step < record.end_step or not 1 <= n <= 4:
            raise ValueError("record transition interval is invalid")
        if any(len(arrays[k]) != n for k in ("actions", "rewards", "terminated", "truncated")):
            raise ValueError("record payload lengths disagree")
        if not np.isfinite(arrays["rewards"]).all() or np.any(arrays["terminated"][:-1] | arrays["truncated"][:-1]):
            raise ValueError("record contains invalid outcomes or crosses a reset")
        identity = (record.episode_id, record.start_step, record.end_step, record.frame_shape,
                    record.writer_version, record.encoder_version)
        digest = hashlib.sha256(repr(identity).encode() + record.observations + record.actions
                                + record.rewards + record.terminated + record.truncated).hexdigest()
        if digest != record.event_id:
            raise ValueError("record identity or immutable payload was corrupted")
    return supplied


class EventReplayJournal:
    VERSION = 1

    def __init__(self, *, checkpoint_interval=64, max_archive_bytes=512 * 1024 ** 2):
        if type(checkpoint_interval) is not int or not 1 <= checkpoint_interval <= 1024:
            raise ValueError("checkpoint_interval must be in [1,1024]")
        if type(max_archive_bytes) is not int or max_archive_bytes < 1:
            raise ValueError("max_archive_bytes must be a positive integer")
        self.checkpoint_interval, self.max_archive_bytes = checkpoint_interval, max_archive_bytes
        self._episodes, self._archive = {}, {}
        self._used = self._check({}, {})

    def _check(self, episodes, archive):
        # Reserve a separate high-water integer per episode even when Python
        # currently interns/shares it with a change timestamp. Its later update
        # must not make cached unchanged-anchor accounting underestimate storage.
        size = _bytes_used((episodes, archive)) + 64 * len(episodes)
        if size > self.max_archive_bytes:
            raise MemoryError(f"replay journal needs {size} retained bytes; cap is {self.max_archive_bytes}")
        return size

    @property
    def retained_bytes(self):
        return self._used

    @property
    def payload_bytes(self):
        return sum(len(r.observations) + len(r.actions) + len(r.rewards) + len(r.terminated) + len(r.truncated)
                   for r in self._archive.values())

    def record_state(self, episode_id, step, recent_ids, reservoir_ids, records, older_seen, rng_state):
        """Ingest a causal selected bank after a decision; capture records before releasing its snapshot."""
        state = Selection(tuple(recent_ids), tuple(reservoir_ids), older_seen, _tuples(rng_state))
        records = tuple(records)
        supplied = _validate_state(episode_id, step, state, records, self._archive)
        old = self._episodes.get(episode_id)
        if old is not None and step < old["highwater"]:
            raise ValueError("episode anchors must arrive in order")
        unchanged = old is not None and state == old["current"]
        if old is not None and step == old["highwater"] and not unchanged:
            raise ValueError("a decision anchor cannot acquire a different bank")
        for event_id, record in supplied.items():
            if event_id in self._archive and self._archive[event_id] != record:
                raise ValueError("event ID has conflicting content")
        if unchanged:
            # No new tuples, RNG state, or per-anchor entry enter retained state.
            # The fixed high-water reserve covers all allowed integer widths.
            if self._used > self.max_archive_bytes:
                raise MemoryError("replay journal high-water metadata exceeds cap")
            old["highwater"] = step
            return False
        count = 0 if old is None else old["change_count"]
        checkpoint = old is None or count % self.checkpoint_interval == 0
        change = Change(step, checkpoint=state) if checkpoint else _delta(old["current"], state, step)
        changes = (() if old is None else old["changes"]) + (change,)
        indices = (() if old is None else old["checkpoint_indices"])
        indices += (len(changes) - 1,) if checkpoint else ()
        episode = dict(min_step=step if old is None else old["min_step"], highwater=step,
                       changes=changes, checkpoint_indices=indices, current=state, change_count=count + 1)
        episodes, archive = dict(self._episodes), dict(self._archive)
        episodes[episode_id] = episode
        archive.update(supplied)
        size = self._check(episodes, archive)
        self._episodes, self._archive, self._used = episodes, archive, size
        return True

    def _state_at(self, episode_id, step):
        episode = self._episodes.get(episode_id)
        if episode is None or type(step) is not int or not episode["min_step"] <= step <= episode["highwater"]:
            raise ValueError("episode prefix is unknown, released, or beyond observed high-water mark")
        changes = episode["changes"]
        last = bisect_right(changes, step, key=lambda x: x.step) - 1
        index = episode["checkpoint_indices"][bisect_right(episode["checkpoint_indices"], last) - 1]
        state = changes[index].checkpoint
        for change in changes[index + 1:last + 1]:
            state = _apply(state, change)
        return state

    def selection(self, episode_id, step):
        """Return restored immutable selection metadata, never policy-visible episode identity."""
        return asdict(self._state_at(episode_id, step))

    def view(self, episode_id, step):
        state = self._state_at(episode_id, step)
        records = tuple(self._archive[x] for x in _ids(state))
        if any(r.episode_id != episode_id or r.end_step > step for r in records):
            raise ValueError("restored prefix contains a future or foreign record")
        return records

    def release_before(self, episode_id, oldest_step):
        """Release earlier prefixes; a cutoff after high-water releases the whole life."""
        old = self._episodes.get(episode_id)
        if old is None or type(oldest_step) is not int or oldest_step < old["min_step"]:
            raise ValueError("release cutoff must advance a known episode's retained prefix")
        episodes = dict(self._episodes)
        if oldest_step > old["highwater"]:
            del episodes[episode_id]
        else:
            state = self._state_at(episode_id, oldest_step)
            changes = (Change(oldest_step, checkpoint=state),) + tuple(c for c in old["changes"] if c.step > oldest_step)
            episodes[episode_id] = dict(old, min_step=oldest_step, changes=changes,
                                       checkpoint_indices=tuple(i for i, c in enumerate(changes) if c.checkpoint is not None))
        needed = set()
        for episode in episodes.values():
            for change in episode["changes"]:
                needed.update(_ids(change.checkpoint) if change.checkpoint is not None
                              else change.recent_append + tuple(x for _, x in change.reservoir_edits))
        archive = {k: v for k, v in self._archive.items() if k in needed}
        size = self._check(episodes, archive)
        self._episodes, self._archive, self._used = episodes, archive, size

    def to_dict(self):
        """Versioned JSON-safe persistence; no pickle or live object identities."""
        records = []
        byte_fields = ("observations", "actions", "rewards", "terminated", "truncated")
        for record in self._archive.values():
            row = asdict(record)
            for name in byte_fields:
                row[name] = base64.b64encode(row[name]).decode("ascii")
            records.append(row)
        episodes = {key: dict(min_step=e["min_step"], highwater=e["highwater"], change_count=e["change_count"],
                              changes=[asdict(c) for c in e["changes"]]) for key, e in self._episodes.items()}
        return dict(version=self.VERSION, checkpoint_interval=self.checkpoint_interval,
                    max_archive_bytes=self.max_archive_bytes, records=records, episodes=episodes)

    @classmethod
    def from_dict(cls, data):
        """Restore a trusted internal checkpoint and verify every selected payload."""
        if data.get("version") != cls.VERSION:
            raise ValueError("unsupported replay journal version")
        journal = cls(checkpoint_interval=data["checkpoint_interval"], max_archive_bytes=data["max_archive_bytes"])
        for row in data["records"]:
            row = dict(row)
            for name in ("observations", "actions", "rewards", "terminated", "truncated"):
                row[name] = base64.b64decode(row[name], validate=True)
            row["frame_shape"] = tuple(row["frame_shape"])
            record = EventRecord(**row)
            if record.event_id in journal._archive:
                raise ValueError("duplicate serialized event")
            journal._archive[record.event_id] = record
        for key, episode in data["episodes"].items():
            changes, state, previous = [], None, -1
            for row in episode["changes"]:
                row = dict(row)
                if row["checkpoint"] is not None:
                    row["checkpoint"] = Selection(**{k: _tuples(v) for k, v in row["checkpoint"].items()})
                for name in ("recent_append", "reservoir_edits", "rng_state"):
                    row[name] = _tuples(row[name])
                change = Change(**row)
                if change.step <= previous or (state is None and change.checkpoint is None):
                    raise ValueError("serialized change order or initial checkpoint is invalid")
                state = _apply(state, change)
                _validate_state(key, change.step, state, tuple(journal._archive[x] for x in _ids(state)))
                changes.append(change)
                previous = change.step
            if not changes or changes[0].step != episode["min_step"] or episode["highwater"] < previous:
                raise ValueError("serialized episode bounds are invalid")
            journal._episodes[key] = dict(episode, changes=tuple(changes), current=state,
                checkpoint_indices=tuple(i for i, c in enumerate(changes) if c.checkpoint is not None))
        journal._used = journal._check(journal._episodes, journal._archive)
        return journal

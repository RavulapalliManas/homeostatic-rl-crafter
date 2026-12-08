"""CPU reference for causal pixel-event storage, not an integrated device writer.

One instance owns one life. Default live pixels use at most
256 * 5 * 63 * 63 * 3 = 15,240,960 bytes, plus actions and metadata.
Pinned replay snapshots can retain evicted records. A 64 MiB cap checks retained
payloads and owned Python metadata before mutation; allocator overhead and caller
copies are excluded. One incoming clip and candidate metadata are temporary.
Larger histories stop at the cap instead of silently losing referenced evidence.
Per-time fact fingerprints also detect conflicting overlapping clips after
payload eviction. These bounded ledgers are provenance, never policy inputs.
"""
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import random
import sys

import numpy as np


def _bytes_used(value, seen=None):
    """Count reachable Python objects once; arrays never enter retained state."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if is_dataclass(value):
        return size + sys.getsizeof(value.__dict__) + sum(_bytes_used(getattr(value, f.name), seen) for f in fields(value))
    if isinstance(value, dict):
        return size + sum(_bytes_used(k, seen) + _bytes_used(v, seen) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return size + sum(_bytes_used(x, seen) for x in value)
    return size


@dataclass(frozen=True)
class EventRecord:
    event_id: str
    episode_id: str
    start_step: int
    end_step: int  # exclusive transition end; final observed frame has this index
    frame_shape: tuple
    observations: bytes
    actions: bytes
    rewards: bytes
    terminated: bytes
    truncated: bytes
    writer_version: str
    encoder_version: str

    def arrays(self):
        """Return read-only views backed by immutable bytes, never writable owners."""
        n = self.end_step - self.start_step
        return dict(observations=np.frombuffer(self.observations, np.uint8).reshape((n + 1,) + self.frame_shape),
                    actions=np.frombuffer(self.actions, dtype="<i8"), rewards=np.frombuffer(self.rewards, dtype="<f8"),
                    terminated=np.frombuffer(self.terminated, bool), truncated=np.frombuffer(self.truncated, bool))


@dataclass(frozen=True)
class MemorySnapshot:
    snapshot_id: int
    episode_id: str
    anchor_step: int
    recent_ids: tuple
    reservoir_ids: tuple
    older_seen: int
    rng_state: tuple
    ids: tuple  # recent, then older reservoir, then None padding

    @property
    def mask(self):
        return tuple(event_id is not None for event_id in self.ids)


class EventMemory:
    def __init__(self, episode_id, *, capacity=256, recent_capacity=128, clip_steps=4,
                 write_period=4, seed=0, frame_shape=(63, 63, 3), max_archive_bytes=64 * 1024 ** 2):
        if not isinstance(episode_id, str) or not episode_id or len(episode_id) > 128:
            raise ValueError("episode_id must be a nonempty bookkeeping string of at most 128 characters")
        if not all(type(x) is int for x in (capacity, recent_capacity, clip_steps, write_period, seed, max_archive_bytes)):
            raise ValueError("capacities, periods, seed, and byte cap must be integers")
        if not 0 < recent_capacity < capacity <= 256 or not 0 < clip_steps <= 4 or write_period < 1:
            raise ValueError("require 0 < recent_capacity < capacity <= 256, clip_steps <= 4, and positive period")
        if max_archive_bytes <= 0 or len(frame_shape) != 3 or frame_shape[-1] != 3:
            raise ValueError("require a positive byte cap and an RGB frame shape")
        if any(type(x) is not int or not 0 < x <= 63 for x in frame_shape):
            raise ValueError("frame dimensions must be positive integers no larger than 63")
        self.episode_id, self.capacity, self.recent_capacity = episode_id, capacity, recent_capacity
        self.clip_steps, self.write_period, self.frame_shape = clip_steps, write_period, tuple(frame_shape)
        self.max_archive_bytes = max_archive_bytes
        self._rng = random.Random(seed)
        self._recent, self._reservoir, self._older_seen = (), (), 0
        self._archive, self._fingerprints, self._snapshots = {}, {}, {}
        self._frame_facts, self._transition_facts = {}, {}
        self._last_anchor, self._closed, self._next_snapshot = 0, False, 0

    def _check_size(self, archive, fingerprints, snapshots, recent, reservoir, rng_state,
                    frame_facts=None, transition_facts=None):
        frame_facts = self._frame_facts if frame_facts is None else frame_facts
        transition_facts = self._transition_facts if transition_facts is None else transition_facts
        size = _bytes_used((archive, fingerprints, snapshots, recent, reservoir, rng_state,
                            frame_facts, transition_facts))
        if size > self.max_archive_bytes:
            raise MemoryError(f"retained event archive needs {size} bytes; cap is {self.max_archive_bytes}")
        return size

    @property
    def retained_bytes(self):
        return self._check_size(self._archive, self._fingerprints, self._snapshots,
                                self._recent, self._reservoir, self._rng.getstate())

    @property
    def payload_bytes(self):
        return sum(len(r.observations) + len(r.actions) + len(r.rewards) + len(r.terminated) + len(r.truncated)
                   for r in self._archive.values())

    @property
    def live_ids(self):
        return self._recent + self._reservoir

    def _collect(self, archive, recent, reservoir, snapshots):
        needed = set(recent + reservoir)
        for snapshot in snapshots.values():
            needed.update(x for x in snapshot.ids if x is not None)
        return {key: value for key, value in archive.items() if key in needed}

    def _validate_facts(self, start, obs, act, rew, term, trunc):
        """Build candidate ledgers without changing any known observation."""
        frames, transitions = dict(self._frame_facts), dict(self._transition_facts)
        for offset, frame in enumerate(obs):
            time = start + offset
            digest = hashlib.sha256(frame.tobytes()).digest()
            if time in frames and frames[time] != digest:
                raise ValueError(f"conflicting overlap in observed frame {time}")
            frames[time] = digest
        for offset in range(len(act)):
            time = start + offset
            payload = (act[offset:offset+1].astype("<i8").tobytes() + rew[offset:offset+1].astype("<f8").tobytes()
                       + term[offset:offset+1].tobytes() + trunc[offset:offset+1].tobytes())
            digest = hashlib.sha256(payload).digest()
            if time in transitions and transitions[time] != digest:
                raise ValueError(f"conflicting overlap in observed transition {time}")
            transitions[time] = digest
        return frames, transitions

    def record_clip(self, episode_id, start_step, observations, actions, rewards, terminated, truncated,
                    *, writer_version="event-v1", encoder_version="raw-v1", anchor_step=None):
        """Offer 1..4 completed transitions. Fixed write gate uses end time or latest reward.

        At decision t, permitted records end at or before t; action t and reward
        t must not be present. Caller supplies observed data, never simulator state.
        Exact duplicate clips are idempotent even after eviction; conflicts fail.
        """
        if episode_id != self.episode_id or type(start_step) is not int or start_step < 0:
            raise ValueError("record must have this episode and a nonnegative integer start_step")
        obs, act, rew, term, trunc = map(np.asarray, (observations, actions, rewards, terminated, truncated))
        n = len(act) if act.ndim == 1 else 0
        end = start_step + n
        anchor = end if anchor_step is None else anchor_step
        if type(anchor) is not int or anchor < end:
            raise ValueError("record end exceeds the decision anchor")
        if not 1 <= n <= self.clip_steps or obs.shape != (n + 1,) + self.frame_shape or obs.dtype != np.uint8:
            raise ValueError("record needs 1..clip_steps transitions and matching uint8 RGB observations")
        if not np.issubdtype(act.dtype, np.integer) or np.any(act < 0) or np.any(act > np.iinfo(np.int64).max):
            raise ValueError("actions must be nonnegative integer indices")
        if any(x.shape != (n,) for x in (rew, term, trunc)) or not np.isfinite(rew).all():
            raise ValueError("reward and boundary arrays must match finite completed transitions")
        if term.dtype != bool or trunc.dtype != bool or np.any(term[:-1] | trunc[:-1]):
            raise ValueError("clips must use boolean boundaries and cannot cross an episode reset")
        if any(not isinstance(v, str) or not v or len(v) > 128 for v in (writer_version, encoder_version)):
            raise ValueError("writer and encoder versions must be nonempty bounded strings")
        frame_facts, transition_facts = self._validate_facts(start_step, obs, act, rew, term, trunc)
        payload = (obs.tobytes(), act.astype("<i8").tobytes(), rew.astype("<f8").tobytes(), term.tobytes(), trunc.tobytes())
        identity = (episode_id, start_step, end, self.frame_shape, writer_version, encoder_version)
        digest = hashlib.sha256(repr(identity).encode() + b"".join(payload)).hexdigest()
        clip_key = end  # one fixed writer event per completed-transition end
        if clip_key in self._fingerprints:
            previous_digest, previous_id = self._fingerprints[clip_key]
            if previous_digest != digest:
                raise ValueError("duplicate clip has conflicting content or provenance")
            return previous_id
        if self._closed or anchor < self._last_anchor or end < self._last_anchor:
            raise ValueError("record is out of order or follows a closed life")
        write = end % self.write_period == 0 or rew[-1] != 0
        if not write:
            fingerprints = dict(self._fingerprints)
            fingerprints[clip_key] = (digest, None)
            self._check_size(self._archive, fingerprints, self._snapshots,
                             self._recent, self._reservoir, self._rng.getstate(), frame_facts, transition_facts)
            self._fingerprints = fingerprints
            self._frame_facts, self._transition_facts = frame_facts, transition_facts
            self._last_anchor, self._closed = anchor, bool(term[-1] | trunc[-1])
            return None
        record = EventRecord(digest, episode_id, start_step, end, self.frame_shape, *payload,
                             writer_version, encoder_version)
        recent, reservoir, seen = list(self._recent), list(self._reservoir), self._older_seen
        rng = random.Random()
        rng.setstate(self._rng.getstate())
        recent.append(digest)
        if len(recent) > self.recent_capacity:
            older = recent.pop(0)
            seen += 1
            older_capacity = self.capacity - self.recent_capacity
            if len(reservoir) < older_capacity:
                reservoir.append(older)
            else:
                selected = rng.randrange(seen)
                if selected < older_capacity:
                    reservoir[selected] = older
        recent, reservoir = tuple(recent), tuple(reservoir)
        archive = dict(self._archive)
        archive[digest] = record
        archive = self._collect(archive, recent, reservoir, self._snapshots)
        fingerprints = dict(self._fingerprints)
        fingerprints[clip_key] = (digest, digest)
        self._check_size(archive, fingerprints, self._snapshots, recent, reservoir, rng.getstate(),
                         frame_facts, transition_facts)
        self._archive, self._fingerprints = archive, fingerprints
        self._frame_facts, self._transition_facts = frame_facts, transition_facts
        self._recent, self._reservoir, self._older_seen = recent, reservoir, seen
        self._rng.setstate(rng.getstate())
        self._last_anchor, self._closed = anchor, bool(term[-1] | trunc[-1])
        return digest

    def snapshot(self, anchor_step):
        """Pin the exact current selection. Earlier views must use an existing snapshot."""
        if type(anchor_step) is not int or anchor_step < self._last_anchor:
            raise ValueError("anchor precedes current memory; use its saved snapshot")
        ids = self.live_ids + (None,) * (self.capacity - len(self.live_ids))
        snapshot = MemorySnapshot(self._next_snapshot, self.episode_id, anchor_step, self._recent,
                                  self._reservoir, self._older_seen, self._rng.getstate(), ids)
        snapshots = dict(self._snapshots)
        snapshots[snapshot.snapshot_id] = snapshot
        self._check_size(self._archive, self._fingerprints, snapshots, self._recent, self._reservoir, self._rng.getstate())
        self._snapshots = snapshots
        self._next_snapshot += 1
        self._last_anchor = anchor_step
        return snapshot

    def read(self, snapshot):
        """Restore an earlier read view without changing live memory or its RNG."""
        if self._snapshots.get(snapshot.snapshot_id) is not snapshot or snapshot.episode_id != self.episode_id:
            raise ValueError("snapshot is foreign or released")
        records = tuple(self._archive[x] for x in snapshot.ids if x is not None)
        if any(r.episode_id != snapshot.episode_id or r.end_step > snapshot.anchor_step for r in records):
            raise ValueError("snapshot contains a future event or another episode")
        return records

    def release(self, snapshot):
        self.read(snapshot)
        snapshots = dict(self._snapshots)
        del snapshots[snapshot.snapshot_id]
        self._archive = self._collect(self._archive, self._recent, self._reservoir, snapshots)
        self._snapshots = snapshots

"""Grouped factual banks and streamed full-sequence PPO gradients.

Host packing compacts raw descriptor tables, never learned embeddings. Each
table holds <=4096 descriptors; inference groups hold <=16 of <=48 rows.
With descriptor width1299, one FP32 table needs4096*1299*4=21,282,816 bytes.
Gradient accumulation retains one accumulator and one current gradient tree,
not a gradient tree per row. Policy activation/workspace memory is separate.
The caller owns target/advantage normalization and the single optimizer step.
"""
import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from organism.models.itc_mantle import pack_memory


def _pad_bank(bank, table_rows=None):
    count = bank["features"].shape[0]
    rows = (1 << (count - 1).bit_length()) if table_rows is None else table_rows
    if type(rows) is not int or not 1 <= rows <= 4096:
        raise ValueError("table_rows must be an integer within1..4096")
    if count > rows:
        raise MemoryError("descriptor table exceeds table_rows; reduce the row group")
    return dict(bank, features=np.pad(bank["features"], ((0, rows-count), (0, 0))))


def pack_groups(journal, episode_ids, steps, capacity=256, group_size=16, table_rows=None):
    """Pack contiguous groups, splitting only when a union exceeds its table cap.

    No records are dropped. Without table_rows, tables remain compact; explicit
    table_rows supplies fixed padding for inference. A single overflowing row
    fails, requiring a smaller time window or a separately reviewed table cap.
    """
    episodes, anchors = np.asarray(episode_ids), np.asarray(steps)
    if episodes.ndim != 2 or anchors.shape != episodes.shape or not 1 <= episodes.shape[0] <= 48:
        raise ValueError("episode IDs and steps must share a nonempty (1..48,time) shape")
    if type(group_size) is not int or not 1 <= group_size <= 16:
        raise ValueError("group_size must be within1..16")
    if table_rows is not None and (type(table_rows) is not int or not 1 <= table_rows <= 4096):
        raise ValueError("table_rows must be within1..4096")
    groups, start = [], 0
    while start < len(episodes):
        count = min(group_size, len(episodes)-start)
        def pack(rows):
            bank = pack_memory(journal, episodes[start:start+rows], anchors[start:start+rows], capacity)
            return bank if table_rows is None else _pad_bank(bank, table_rows)
        try:
            bank = pack(count)
        except MemoryError as error:
            # Unique counts are monotone with added rows. Keep the largest
            # contiguous prefix that fits, preserving deterministic ordering.
            low, high, best = 1, count-1, None
            while low <= high:
                middle = (low+high+1)//2
                try:
                    candidate = pack(middle)
                except MemoryError:
                    high = middle-1
                else:
                    best = (middle, candidate)
                    low = middle+1
            if best is None:
                raise error
            count, bank = best
        groups.append(bank)
        start += count
    return tuple(groups)


def grouped_infer(agent, obs, resets, hidden, memory):
    """NNX-jittable inference with one shared agent and preserved batch order."""
    if obs.shape[:2] != resets.shape or hidden.shape[0] != obs.shape[0] or not 1 <= obs.shape[0] <= 48:
        raise ValueError("policy inputs must share1..48 batch rows")
    if memory is None:
        return agent(obs, resets, hidden)
    if isinstance(memory, dict):
        if memory["indices"].shape[:2] != resets.shape:
            raise ValueError("memory does not match policy rows and time")
        return agent(obs, resets, hidden, memory=memory)
    logits, values, states, offset = [], [], [], 0
    for bank in memory:
        rows = bank["indices"].shape[0]
        if not 1 <= rows <= 16 or bank["indices"].shape[1] != obs.shape[1] or offset+rows > obs.shape[0]:
            raise ValueError("bank groups must cover contiguous policy rows")
        pi, value, state = agent(obs[offset:offset+rows], resets[offset:offset+rows], hidden[offset:offset+rows], memory=bank)
        logits.append(pi.logits)
        values.append(value)
        states.append(state)
        offset += rows
    if offset != obs.shape[0]:
        raise ValueError("bank groups do not cover all policy rows")
    return distrax.Categorical(logits=jnp.concatenate(logits)), jnp.concatenate(values), jnp.concatenate(states)


def _compact(bank, selection, table_rows=None):
    features, indices, valid = (np.asarray(bank[k]) for k in ("features", "indices", "valid"))
    if (features.ndim != 2 or not 1 <= features.shape[0] <= 4096 or indices.ndim != 3
            or valid.shape != indices.shape or valid.dtype != bool or not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("invalid descriptor table or bank arrays")
    if np.any(indices < 0) or np.any(indices >= len(features)):
        raise ValueError("bank index is outside its descriptor table")
    indices, valid = indices[selection], valid[selection]
    active = np.unique(indices[valid])
    table = features[active] if len(active) else np.zeros((1, features.shape[1]), features.dtype)
    remapped = np.where(valid, np.searchsorted(active, indices), 0).astype(np.int32)
    return _pad_bank(dict(features=table, indices=remapped, valid=valid.copy()), table_rows)


def row_memory(memory, row, table_rows=None):
    """Host-only single-row extraction; compact valid IDs and power-of-two pad."""
    if type(row) is not int or row < 0:
        raise ValueError("row must be a nonnegative integer")
    if memory is None:
        return None
    groups = (memory,) if isinstance(memory, dict) else memory
    for bank in groups:
        rows = bank["indices"].shape[0]
        if row < rows:
            return _compact(bank, slice(row, row+1), table_rows)
        row -= rows
    raise IndexError("memory row is outside the grouped batch")


def _chunk_memory(memory, start, stop):
    if memory is None:
        return None
    groups = (memory,) if isinstance(memory, dict) else memory
    parts, offset = [], 0
    for bank in groups:
        rows = bank["indices"].shape[0]
        left, right = max(start, offset), min(stop, offset+rows)
        if left < right:
            parts.append(_compact(bank, slice(left-offset, right-offset)))
        offset += rows
    if sum(p["indices"].shape[0] for p in parts) != stop-start:
        raise ValueError("memory groups do not cover the requested microbatch")
    if len(parts) == 1:
        return parts[0]
    time = parts[0]["indices"].shape[1]
    slots = max(p["indices"].shape[2] for p in parts)
    tables, indices, masks, count = [], [], [], 0
    for bank in parts:
        if bank["indices"].shape[1] != time:
            raise ValueError("grouped memory time dimensions disagree")
        tables.append(bank["features"])
        pad = ((0, 0), (0, 0), (0, slots-bank["indices"].shape[2]))
        indices.append(np.pad(np.where(bank["valid"], bank["indices"]+count, 0), pad))
        masks.append(np.pad(bank["valid"], pad))
        count += len(bank["features"])
    if count > 4096:
        raise MemoryError("microbatch descriptor table exceeds4096; reduce microbatch")
    return _pad_bank(dict(features=np.concatenate(tables), indices=np.concatenate(indices), valid=np.concatenate(masks)))


@nnx.jit
def _policy_gradient_step(agent, local, initial_h, bank, targets, mask, coefficient, weight):
    """Compile once per padded microbatch shape; normalization stays outside."""
    kwargs = {} if bank is None else dict(memory=bank)
    if mask is not None:
        kwargs.update(forecast_targets=targets, forecast_mask=mask, forecast_coef=coefficient)
    def objective(model):
        loss, aux = model.loss(local[0], local[1], initial_h, *local[2:], **kwargs)
        return weight*loss, aux
    return nnx.value_and_grad(objective, has_aux=True)(agent)


def accumulate_policy_gradients(agent, data6, initial_h, memory=None, forecast_targets=None,
                                forecast_mask=None, forecast_coef=.1, microbatch=1):
    """Return ((full-minibatch loss, metrics), gradients), with no optimizer.

    Keep full T within each row. PPO uses row/time means; predictive losses use
    valid-channel means. Scale their coefficients separately before streaming
    row-weighted gradient trees. This host-driven helper is not itself jitted.
    """
    if len(data6) != 6 or len(data6[0].shape) < 2:
        raise ValueError("data6 must contain obs/reset/action/logp/adv/target")
    batch, time = data6[0].shape[:2]
    if not 1 <= batch <= 48 or initial_h.shape[0] != batch or any(x.shape[:2] != (batch, time) for x in data6[1:]):
        raise ValueError("policy rows and time dimensions disagree")
    if type(microbatch) is not int or not 1 <= microbatch <= 16 or not np.isfinite(forecast_coef) or forecast_coef < 0:
        raise ValueError("microbatch must be1..16 and forecast_coef finite/nonnegative")
    if (forecast_targets is None) != (forecast_mask is None):
        raise ValueError("forecast targets and masks must be provided together")
    mask = None if forecast_mask is None else np.asarray(forecast_mask)
    if mask is not None and (mask.dtype != bool or mask.shape != forecast_targets.shape or mask.shape[:2] != (batch, time)):
        raise ValueError("forecast arrays must match policy rows/time with a boolean mask")
    total_valid = 0 if mask is None else int(mask.sum())
    total_loss, gradients, metrics = jnp.float32(0.), None, None
    for start in range(0, batch, microbatch):
        stop = min(start+microbatch, batch)
        rows, weight = stop-start, (stop-start)/batch
        local_valid = 0 if mask is None else int(mask[start:stop].sum())
        predictive_weight = local_valid/total_valid if total_valid else 0.
        bank = _chunk_memory(memory, start, stop)
        if bank is not None:
            bank = jax.tree.map(jnp.asarray, bank)
        labels = None if mask is None else jnp.asarray(forecast_targets[start:stop])
        valid = None if mask is None else jnp.asarray(mask[start:stop])
        local = tuple(jnp.asarray(x[start:stop]) for x in data6)
        (loss, aux), current = _policy_gradient_step(agent, local, jnp.asarray(initial_h[start:stop]), bank,
            labels, valid, forecast_coef*predictive_weight/weight, weight)
        total_loss = total_loss + loss
        gradients = current if gradients is None else jax.tree.map(jnp.add, gradients, current)
        if metrics is None:
            metrics = {k: jnp.zeros((batch,)+v.shape[1:], v.dtype) if k in ("advantage", "target")
                       else jnp.zeros_like(v) for k, v in aux.items()}
        for key, value in aux.items():
            if key in ("advantage", "target"):
                metrics[key] = metrics[key].at[start:stop].set(value)
            else:
                metrics[key] = metrics[key] + value*(predictive_weight if key == "predictive_loss" else weight)
        # Finish consumption before dispatching another large gradient tree.
        # Python reference deletion alone does not drain asynchronous GPU work.
        jax.block_until_ready((total_loss, gradients))
        del current
    return (total_loss, metrics), gradients

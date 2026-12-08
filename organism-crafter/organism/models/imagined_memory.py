"""Read-only factual banks for ITC's unchanged imagined token rollout.

Raw descriptors, indices and validity use Flax 0.10.4 nnx.Cache, not Param.
The view owns one agent reference and no learned-embedding cache. A reset before
an imagined frame permanently disables that branch's original factual bank.
Hidden state and the sticky alive mask remain explicit rollout carry.

Constructor-owned banks are capped at 128 MiB before copying. Expanded masks and
indices use at most 48 * 256 * 256 * (4 + 1) = 15,728,640 bytes.
These bounds exclude the underlying policy's parameters and activation memory.
The factual archive and generated world-model tokens are never modified here.
"""
import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


def mask_factual_banks(bank_groups, resets, incoming_alive):
    """Return grouped replay banks and final sticky validity, without side effects.

    Groups have features(U,E), indices(Bg,1,N), valid(Bg,1,N). Resets mark
    boundaries BEFORE their frames. Boolean or integer sampled done flags work.
    PPO replay must use the same groups, initial alive mask and reset sequence.
    """
    if resets.ndim != 2 or not 1 <= resets.shape[1] <= 256:
        raise ValueError("resets must have shape (batch,1..256)")
    if not (jnp.issubdtype(resets.dtype, jnp.integer) or resets.dtype == jnp.bool_):
        raise ValueError("reset flags must be boolean or integer")
    batch, time = resets.shape
    if incoming_alive.shape != (batch,) or incoming_alive.dtype != jnp.bool_:
        raise ValueError("incoming_alive must be a matching boolean vector")
    if not 1 <= batch <= 48 or not bank_groups:
        raise ValueError("factual policy requires 1..48 rows and at least one group")
    prefix = incoming_alive[:, None] & (jnp.cumsum(resets != 0, axis=1) == 0)
    outputs, offset = [], 0
    for group in bank_groups:
        indices, valid = group["indices"], group["valid"]
        if (indices.ndim != 3 or indices.shape[1] != 1 or not 1 <= indices.shape[0] <= 16
                or not 1 <= indices.shape[2] <= 256 or valid.shape != indices.shape or valid.dtype != jnp.bool_):
            raise ValueError("each bank needs matching (1..16,1,1..256) indices and boolean validity")
        rows, _, slots = indices.shape
        if offset + rows > batch:
            raise ValueError("group rows exceed rollout batch")
        mask = jnp.broadcast_to(valid, (rows, time, slots)) & prefix[offset:offset + rows, :, None]
        outputs.append(dict(features=group["features"],
                            indices=jnp.broadcast_to(indices, (rows, time, slots)), valid=mask))
        offset += rows
    if offset != batch:
        raise ValueError("group rows do not cover rollout batch")
    return tuple(outputs), prefix[:, -1]


class _RawBank(nnx.Module):
    def __init__(self, group):
        self.features = nnx.Cache(jnp.array(group["features"], dtype=jnp.float32, copy=True))
        self.indices = nnx.Cache(jnp.array(group["indices"], dtype=jnp.int32, copy=True))
        self.valid = nnx.Cache(jnp.array(group["valid"], dtype=bool, copy=True))

    def arrays(self):
        return dict(features=self.features.value, indices=self.indices.value, valid=self.valid.value)


class FactualBankPolicy(nnx.Module):
    """Bind causal starting banks to one shared optimized agent for imagination.

    Construct outside JAX transformations after host provenance validation.
    Carry is (hidden, alive), with alive initialized true unless an earlier part
    of the SAME imagined branch already crossed a boundary. This is a policy
    view only: no loss, optimizer, factual writer or generated-event insertion.
    """
    def __init__(self, agent, bank_groups, *, max_bank_bytes=128 * 1024 ** 2):
        groups = tuple(bank_groups)
        if not groups or len(groups) > 48 or type(max_bank_bytes) is not int or not 1 <= max_bank_bytes <= 128 * 1024 ** 2:
            raise ValueError("require bounded groups and a bank cap within 128 MiB")
        rows, total = 0, 0
        for group in groups:
            features, indices, valid = (group[k] for k in ("features", "indices", "valid"))
            if (features.ndim != 2 or not 1 <= features.shape[0] <= 4096 or not 1 <= features.shape[1] <= 4096
                    or not np.issubdtype(features.dtype, np.floating)):
                raise ValueError("features must be a bounded floating descriptor table")
            if (indices.ndim != 3 or indices.shape[1] != 1 or not 1 <= indices.shape[0] <= 16
                    or not 1 <= indices.shape[2] <= 256 or valid.shape != indices.shape or valid.dtype != bool
                    or not np.issubdtype(indices.dtype, np.integer)):
                raise ValueError("each group requires integer (1..16,1,1..256) indices and boolean validity")
            rows += indices.shape[0]
            total += features.size * 4 + indices.size * 4 + valid.size
            if total > max_bank_bytes or rows > 48:
                raise MemoryError("factual starting banks exceed their byte or row cap")
            host_features = np.asarray(features)
            if not np.isfinite(host_features).all() or np.any(np.asarray(indices) < 0) or np.any(np.asarray(indices) >= features.shape[0]):
                raise ValueError("factual descriptor table is nonfinite or its indices are invalid")
            finite_limit = np.finfo(np.float32).max
            if host_features.min() < -finite_limit or host_features.max() > finite_limit:
                raise ValueError("factual descriptor values exceed the finite float32 range")
        self.agent = agent
        self.groups = tuple(_RawBank(group) for group in groups)
        self.batch_size, self.bank_bytes = rows, total

    @property
    def bank_groups(self):
        return tuple(group.arrays() for group in self.groups)

    def initial_carry(self, hidden, alive=None):
        if hidden.shape[0] != self.batch_size:
            raise ValueError("hidden carry does not match the factual batch")
        alive = jnp.ones(self.batch_size, bool) if alive is None else alive
        if alive.shape != (self.batch_size,) or alive.dtype != jnp.bool_:
            raise ValueError("initial alive must be a matching boolean vector")
        return hidden, alive

    def __call__(self, obs, resets, carry):
        hidden, alive = carry
        if obs.ndim < 3 or obs.shape[:2] != resets.shape or obs.shape[0] != self.batch_size:
            raise ValueError("observations and resets must match the bound batch and time")
        if hidden.shape[0] != self.batch_size:
            raise ValueError("hidden carry does not match the factual batch")
        banks, next_alive = mask_factual_banks(self.bank_groups, resets, alive)
        logits, values, hidden_parts, offset = [], [], [], 0
        for bank in banks:
            rows = bank["indices"].shape[0]
            end = offset + rows
            pi, value, next_hidden = self.agent(obs[offset:end], resets[offset:end], hidden[offset:end], memory=bank)
            logits.append(pi.logits)
            values.append(value)
            hidden_parts.append(next_hidden)
            offset = end
        return (distrax.Categorical(logits=jnp.concatenate(logits, 0)), jnp.concatenate(values, 0),
                (jnp.concatenate(hidden_parts, 0), next_alive))

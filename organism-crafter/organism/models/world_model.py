"""World model with the PFC state merged in (SPEC_v3.md sections 5.2, 5.3, 5.7), symbolic track.

Per step t there are two passes of ONE weight-tied transformer block, each looped K times:
  encode : tokens(cells_t, extras_t, a_{t-1}, h_{t-1}) -> K loops -> h_t = GRU(h_{t-1}, h-token output)
           The policy and value heads read h_t.
  predict: the encoded tokens with the action token replaced by a_t and the h token by h_t -> K loops ->
           next-step predictions (per-cell block class and mob presence, body change, achievement events).
           Deep supervision: the prediction heads read the output of every loop.

Tokens (dim 256): 63 cell tokens (perception CNN -> 128 -> 256, plus a learned position embedding), 1 extras
token, 1 action token, 1 h token = 66 tokens. The spec's InfoNCE on next cell tokens reduces, for symbolic
cells with a fixed 17-class codebook, to softmax cross-entropy over the codebook (all codebook entries are the
negatives), plus a binary loss per mob channel.

Parameters: about 1.3M (block 0.79M, perception 0.05M, GRU 0.39M, heads). Activations per env step:
2 passes x K x 66 x 256 floats.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, normal, orthogonal

GRID = (7, 9)
N_CELLS = 63
N_BLOCK = 17
N_MOB = 4
NO_ACTION = 17          # "no previous action" index at the start of an episode


class Block(nn.Module):
    dim: int = 256
    heads: int = 4

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm()(x)
        y = nn.MultiHeadDotProductAttention(num_heads=self.heads, qkv_features=self.dim)(y, y)
        x = x + y
        y = nn.LayerNorm()(x)
        y = nn.Dense(self.dim)(nn.gelu(nn.Dense(4 * self.dim)(y)))
        return x + y


class Perception(nn.Module):
    """3-layer CNN over the 7 x 9 x 21 symbolic grid -> one 128-dim token per cell."""

    @nn.compact
    def __call__(self, cells):
        x = nn.relu(nn.Conv(64, (3, 3), padding="SAME")(cells))
        x = nn.relu(nn.Conv(64, (3, 3), padding="SAME")(x))
        x = nn.Conv(128, (1, 1))(x)
        return x.reshape(*x.shape[:-3], N_CELLS, 128)


class WMCore(nn.Module):
    n_actions: int = 17
    dim: int = 256
    K: int = 4
    hidden: int = 256
    with_body: bool = False    # organism track: body vector enters the heads (interoception)

    def setup(self):
        self.percep = Perception()
        self.cell_in = nn.Dense(self.dim)
        self.pos = self.param("pos", normal(0.02), (N_CELLS, self.dim))
        self.extra_in = nn.Dense(self.dim)
        self.act_emb = nn.Embed(self.n_actions + 1, self.dim)
        self.h_in = nn.Dense(self.dim)
        self.block = nn.remat(Block)(self.dim)     # recompute activations in backprop: 2K block calls per step
        self.gru = nn.GRUCell(features=self.hidden)
        self.cell_head = nn.Dense(N_BLOCK + N_MOB)
        self.body_head = nn.Dense(4)
        self.ach_head = nn.Dense(22)
        self.pi_h = nn.Dense(self.hidden, kernel_init=orthogonal(2.0), bias_init=constant(0.0))
        self.pi_o = nn.Dense(self.n_actions, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        self.v_h = nn.Dense(self.hidden, kernel_init=orthogonal(2.0), bias_init=constant(0.0))
        self.v_o = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def encode(self, h, cells, extras, a_prev, frozen):
        tok = self.percep(cells)
        tok = jnp.where(frozen, jax.lax.stop_gradient(tok), tok)
        x = jnp.concatenate([
            self.cell_in(tok) + self.pos,
            self.extra_in(extras)[..., None, :],
            self.act_emb(a_prev)[..., None, :],
            self.h_in(h)[..., None, :]], -2)
        for _ in range(self.K):
            x = self.block(x)
        h, _ = self.gru(h, x[..., -1, :])
        return h, x

    def heads(self, h, body=None):
        z = h if body is None else jnp.concatenate([h, body], -1)
        logits = self.pi_o(nn.relu(self.pi_h(z)))
        v = self.v_o(nn.relu(self.v_h(z)))[..., 0]
        return logits, v

    def predict(self, x_enc, h, a):
        """Deep-supervised next-step predictions: lists over the K loops."""
        x = jnp.concatenate([x_enc[..., :N_CELLS + 1, :], self.act_emb(a)[..., None, :], self.h_in(h)[..., None, :]], -2)
        cells, body, ach = [], [], []
        for _ in range(self.K):
            x = self.block(x)
            cells.append(self.cell_head(x[..., :N_CELLS, :]))
            body.append(self.body_head(x[..., -1, :]))
            ach.append(self.ach_head(x[..., -1, :]))
        return jnp.stack(cells), jnp.stack(body), jnp.stack(ach)

    def __call__(self, h, cells, extras, a_prev, a, body=None):
        """Used for init: touches every submodule."""
        h, x = self.encode(h, cells, extras, a_prev, False)
        logits, v = self.heads(h, body)
        return logits, v, self.predict(x, h, a)


def split_symbolic(obs, standard=True):
    """Craftax-Classic symbolic observation -> (cells (7, 9, 21), extras). Standard: extras = the 22 non-map floats.
    Organism view (1,329): extras = direction, light, sleeping (6)."""
    cells = obs[..., :N_CELLS * 21].reshape(*obs.shape[:-1], 7, 9, 21)
    extras = obs[..., N_CELLS * 21:]
    return cells, extras


def cell_targets(cells):
    """(..., 7, 9, 21) one-hot/binary grid -> block class (..., 63) and mob presence (..., 63, 4)."""
    flat = cells.reshape(*cells.shape[:-3], N_CELLS, 21)
    return jnp.argmax(flat[..., :N_BLOCK], -1), flat[..., N_BLOCK:]


def cells_from_prediction(cell_logits):
    """Predicted (..., 63, 21) logits -> a symbolic grid (..., 7, 9, 21) to feed back in imagination."""
    blk = jax.nn.one_hot(jnp.argmax(cell_logits[..., :N_BLOCK], -1), N_BLOCK)
    mob = (cell_logits[..., N_BLOCK:] > 0).astype(jnp.float32)
    return jnp.concatenate([blk, mob], -1).reshape(*cell_logits.shape[:-2], 7, 9, 21)

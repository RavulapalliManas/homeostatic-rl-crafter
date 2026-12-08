"""The organism network (SPEC_v5 sections 7, 8.2, 9): perception, priority map, looped world-model block with a
prefrontal token, encode and prediction passes, heads.

Token order (73 tokens of width d): 0-62 cells, 63 place, 64 body, 65 threat, 66 action, 67 prefrontal, 68-72 memory.
Implementation choices where the spec leaves room (all recorded in STAGE_REPORT.md):
- The value heads read the prefrontal summary and the body vector, so the learned price is a one-unit difference
  of the heads with the summary held fixed (the body token is not re-run).
- The priority map and arousal read the prior price (the learned price needs the encode pass first).
"""
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, normal, orthogonal

N_CELLS = 63
T_PLACE, T_BODY, T_THREAT, T_ACT, T_H = 63, 64, 65, 66, 67
N_TOK = 73
NO_ACTION = 17
BODY_IN = 5 + 5 + 1 + 11 + 11 + 6        # body, prior price, previous reward, damage context, death context, tail


class Block(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, x, bias=None):
        # bias (..., 1, 1, 73): added to the attention logits over the key tokens (the priority map, att_mode "bias")
        y = nn.LayerNorm()(x)
        fn = nn.dot_product_attention if bias is None else partial(nn.dot_product_attention, bias=bias)
        x = x + nn.MultiHeadDotProductAttention(num_heads=self.heads, qkv_features=self.d, attention_fn=fn)(y, y)
        y = nn.LayerNorm()(x)
        return x + nn.Dense(self.d)(nn.gelu(nn.Dense(4 * self.d)(y)))


class OrgNet(nn.Module):
    d: int = 64
    heads: int = 4
    K: int = 2
    d_h: int = 64
    wm_sep: bool = False          # diagnostic: prediction pass in its own block on stop-gradient input
    final_ln: bool = False        # backbone option: LayerNorm on the summary before the heads (the block is pre-norm)
    pool: bool = False            # backbone option: heads read [prefrontal token; mean of the 63 cell tokens]
    flat_skip: bool = False       # backbone option: an MLP on the flat view is added to the prefrontal token (the Line A path)
    n_wm_heads: int = 1           # fix 1: extra next-cell heads; their disagreement is the curiosity signal
    code_head: bool = False       # fix 3: predicted next cells decoded to cell codes (85 classes) for planning
    n_vheads: int = 1             # fix 4: extra local-value heads; their disagreement gates the learned price
    wm_to_policy: bool = False    # wiring fix 8: the world model's summary token from the last step (stop-gradient) feeds the prefrontal token
    wm_tok_ln: bool = False       # v7: LayerNorm on that token before W_wm; it re-enters every step, and unnormalized it grew without bound (W NaN)

    transition_heads: bool = False  # logged-transition death prediction; does not certify imagined continuation

    def setup(self):
        d = self.d
        self.c1 = nn.Conv(d // 2, (3, 3), padding="SAME")
        self.c2 = nn.Conv(d, (3, 3), padding="SAME")
        self.c3 = nn.Conv(d, (1, 1))
        self.off = self.param("off", normal(0.02), (N_CELLS, d))
        self.pri_ctx = nn.Dense(d)
        self.pri1 = nn.Dense(d)
        self.pri2 = nn.Dense(1)
        self.W_q = nn.Dense(d)
        self.W_b = nn.Dense(d)
        self.W_th = nn.Dense(d)
        self.emb_a = nn.Embed(NO_ACTION + 1, d)
        self.W_h = nn.Dense(d)
        self.W_m = nn.Dense(d)
        self.emb_q = self.param("emb_q", normal(0.02), (5, d))
        self.block = nn.remat(Block)(d, self.heads)
        if self.wm_sep:
            self.block_wm = nn.remat(Block)(d, self.heads)
        self.pi = nn.Dense(17, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        self.vl1 = nn.Dense(d)
        self.vl2 = nn.Dense(1)
        self.vg1 = nn.Dense(d)
        self.vg2 = nn.Dense(1)
        self.eta = nn.Dense(1)
        self.gru = nn.GRUCell(features=self.d_h)
        self.gate = nn.Dense(1)
        self.W_E = nn.Dense(d)
        self.W_db = nn.Dense(5)
        self.W_ach = nn.Dense(22)
        if self.transition_heads:
            self.W_death = nn.Dense(1)
            self.W_context = nn.Dense(97)
            self.W_inventory = nn.Dense(d)
        self.W_Ex = [nn.Dense(d, name=f"W_Ex{i}") for i in range(self.n_wm_heads - 1)]
        if self.code_head:
            self.W_code = nn.Dense(85)
        self.vle1 = [nn.Dense(d, name=f"vle1_{i}") for i in range(self.n_vheads - 1)]
        self.vle2 = [nn.Dense(1, name=f"vle2_{i}") for i in range(self.n_vheads - 1)]
        self.W_pos = nn.Dense(d)
        if self.wm_to_policy:
            self.W_wm = nn.Dense(d)
            if self.wm_tok_ln:
                self.ln_wm = nn.LayerNorm()
        if self.final_ln:
            self.ln_out = nn.LayerNorm()
        if self.flat_skip:
            self.flat1 = nn.Dense(256, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
            self.flat2 = nn.Dense(d, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))

    # --- perception (7.1)
    def perceive(self, cells):                      # (..., 7, 9, 21) -> (..., 63, d)
        x = nn.relu(self.c1(cells))
        x = nn.relu(self.c2(x))
        x = self.c3(x)
        return x.reshape(*x.shape[:-3], N_CELLS, self.d) + self.off

    # --- priority map (7.2)
    def priority(self, E, h, body, price0, theta, d_obs, sharp):
        ctx = self.pri_ctx(jnp.concatenate([h, body, price0], -1))[..., None, :]
        z = jnp.concatenate([E, jnp.broadcast_to(ctx, E.shape), theta[..., None], d_obs[..., None]], -1)
        alpha = self.pri2(nn.relu(self.pri1(z)))[..., 0]
        return jax.nn.softmax(sharp[..., None] * alpha, -1)

    # --- value heads (read summary and body)
    def values(self, s, body):
        z = jnp.concatenate([s, body], -1)
        return self.vl2(nn.relu(self.vl1(z)))[..., 0], self.vg2(nn.relu(self.vg1(z)))[..., 0]

    def vloc_ens(self, s, body):
        """All local-value heads (main head first), (H, ...). s is the head input as returned by loop_heads."""
        return self.vloc_ens_z(jnp.concatenate([s, jnp.broadcast_to(body, (*s.shape[:-1], body.shape[-1]))], -1))

    def vloc_ens_z(self, z):
        """Same as vloc_ens on an already concatenated [s; body] input."""
        out = [self.vl2(nn.relu(self.vl1(z)))[..., 0]]
        out += [l2(nn.relu(l1(z)))[..., 0] for l1, l2 in zip(self.vle1, self.vle2)]
        return jnp.stack(out)

    def decode(self, E_hat):
        """Predicted next-cell embeddings -> logits over the 85 cell codes (block * 5 + creature)."""
        return self.W_code(E_hat)

    def death_logits(self, summary):
        """Predict death on this action from the prediction-pass summary."""
        return self.W_death(summary)[..., 0]

    def transition_context(self, summary):
        """Logged next-observation context: actual motion, tail, threat, damage and inventory change."""
        raw = self.W_context(summary)
        return dict(move_logits=raw[..., :5], direction_logits=raw[..., 5:9], light_logit=raw[..., 9],
                    sleep_logit=raw[..., 10], theta=jax.nn.softplus(raw[..., 11:74]),
                    damage_raw=raw[..., 74:85], inventory_delta=raw[..., 85:97])

    # --- encode pass (9.1-9.3)
    def encode(self, E_gain, place, body_in, threat3, a_prev, h, mf, n_loops=None, flat=None, att_bias=None, wm_tok=None):
        """att_bias (..., 63): log attention gain per cell, added to every token's attention logits on that cell in every
        loop. A gain on the input tokens is removed by the block's pre-LayerNorm; a logit bias is not."""
        mem_tok = self.W_m(mf) + self.emb_q
        pfc_tok = self.W_h(h)
        if self.flat_skip and flat is not None:      # imagined steps have no raw view and pass flat=None
            pfc_tok = pfc_tok + self.flat2(nn.relu(self.flat1(flat)))
        if self.wm_to_policy and wm_tok is not None:  # what the world model expected after the last action
            tok = jax.lax.stop_gradient(wm_tok)
            pfc_tok = pfc_tok + self.W_wm(self.ln_wm(tok) if self.wm_tok_ln else tok)
        x = jnp.concatenate([E_gain, self.W_q(place)[..., None, :], self.W_b(body_in)[..., None, :],
                             self.W_th(threat3)[..., None, :], self.emb_a(a_prev)[..., None, :],
                             pfc_tok[..., None, :], mem_tok], -2)
        bias = None
        if att_bias is not None:
            full = jnp.concatenate([att_bias, jnp.zeros((*att_bias.shape[:-1], N_TOK - N_CELLS))], -1)
            bias = full[..., None, None, :]
        xs = []
        for _ in range(self.K if n_loops is None else n_loops):
            x = self.block(x) if bias is None else self.block(x, bias)
            xs.append(x)
        return jnp.stack(xs)                         # (K, ..., 73, d)

    def loop_heads(self, xs, body):
        s = xs[..., T_H, :]                          # (K, ..., d)
        if self.pool:
            s = jnp.concatenate([s, xs[..., :N_CELLS, :].mean(-2)], -1)
        if self.final_ln:
            s = self.ln_out(s)
        b = jnp.broadcast_to(body, (*s.shape[:-1], body.shape[-1]))
        vl, vg = self.values(s, b)
        return self.pi(s), vl, vg, self.eta(s)[..., 0], s

    def pfc(self, h, s):
        g = jax.nn.sigmoid(self.gate(s))
        h_new, _ = self.gru(h, s)
        return g * h_new + (1.0 - g) * h

    # --- prediction pass (9.3), conditioned on the action
    def predict(self, x_L, a, n_loops=None, ens=False, ret_x=False, inventory=None):
        if self.wm_sep:                              # no world-model gradient reaches the policy trunk
            x_L = jax.lax.stop_gradient(x_L)
        emb = jax.lax.stop_gradient(self.emb_a(a)) if self.wm_sep else self.emb_a(a)
        x = jnp.concatenate([x_L[..., :T_ACT, :], emb[..., None, :], x_L[..., T_ACT + 1:, :]], -2)
        if self.transition_heads:
            inventory = jnp.zeros((*x.shape[:-2], 12)) if inventory is None else inventory
            x = x.at[..., T_BODY, :].add(self.W_inventory(inventory))
        blk = self.block_wm if self.wm_sep else self.block
        E_hat, db, ach = [], [], []
        for _ in range(self.K if n_loops is None else n_loops):
            x = blk(x)
            E_hat.append(self.W_E(x[..., :N_CELLS, :]))
            db.append(self.W_db(x[..., T_H, :]))
            ach.append(self.W_ach(x[..., T_H, :]))
        if ens:                                      # last loop through every next-cell head (main head first)
            cells = x[..., :N_CELLS, :]
            E_ens = jnp.stack([E_hat[-1]] + [w(cells) for w in self.W_Ex])
            out = (jnp.stack(E_hat), jnp.stack(db), jnp.stack(ach), E_ens)
        else:
            out = (jnp.stack(E_hat), jnp.stack(db), jnp.stack(ach))
        return (*out, x[..., T_H, :]) if ret_x else out

    def pos_embed(self, x_L):
        return self.W_pos(x_L[..., T_PLACE, :])

    def __call__(self, cells, h, body, price0, theta, d_obs, sharp, place, body_in, threat3, a_prev, mf, a):
        """Init only: touches every submodule."""
        E = self.perceive(cells)
        att = self.priority(E, h, body, price0, theta, d_obs, sharp)
        xs = self.encode(E * (0.5 + 31.5 * att[..., None]), place, body_in, threat3, a_prev, h, mf,
                         flat=flat_input(cells, body_in) if self.flat_skip else None,
                         wm_tok=jnp.zeros((*h.shape[:-1], self.d)) if self.wm_to_policy else None)
        heads = self.loop_heads(xs, body)
        h2 = self.pfc(h, heads[4][-1])
        pred = self.predict(xs[-1], a, ens=True, ret_x=self.transition_heads)
        extra = []
        if self.transition_heads:
            extra.append(self.death_logits(pred[-1]))
            extra.append(self.transition_context(pred[-1]))
        if self.code_head:
            extra.append(self.decode(pred[0][-1]))
        if self.n_vheads > 1:
            s_in = heads[4][-1]
            extra.append(self.vloc_ens_z(jnp.concatenate([s_in, jnp.broadcast_to(body, (*s_in.shape[:-1], body.shape[-1]))], -1)))
        return heads, h2, pred, self.pos_embed(xs[-1]), extra


def flat_input(cells, body_in):
    """Input of the flat-view path: the raw cells (7 x 9 x 21 = 1,323) and the body-token inputs (39)."""
    return jnp.concatenate([cells.reshape(*cells.shape[:-3], -1), body_in], -1)


def place_code(p, n_q=16, kappa=26.0, period=128):
    """SPEC_v5 8.2: 256 von Mises bumps on the period-128 torus."""
    th = 2 * jnp.pi * p.astype(jnp.float32) / period
    g = 2 * jnp.pi * jnp.arange(n_q) / n_q
    a = kappa * (jnp.cos(th[..., 0, None, None] - g[:, None]) + jnp.cos(th[..., 1, None, None] - g[None, :]) - 2.0)
    v = jnp.exp(a).reshape(*p.shape[:-1], n_q * n_q)
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def codes_from_map(mp):
    """(…, 7, 9, 21) view -> compact code per cell: block * 5 + creature (0 none, 1..4 zombie, cow, skeleton, arrow)."""
    flat = mp.reshape(*mp.shape[:-3], 63, 21)
    blk = jnp.argmax(flat[..., :17], -1)
    mob = jnp.where(flat[..., 17:].max(-1) > 0, jnp.argmax(flat[..., 17:], -1) + 1, 0)
    return (blk * 5 + mob).astype(jnp.int16)


def map_from_codes(codes):
    c = codes.astype(jnp.int32)
    blk, mob = c // 5, c % 5
    return jnp.concatenate([jax.nn.one_hot(blk, 17), jax.nn.one_hot(mob, 5)[..., 1:]], -1).reshape(*codes.shape[:-1], 7, 9, 21)

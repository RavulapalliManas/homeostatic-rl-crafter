"""Map memory keyed by integer cell, and the path integrator (SPEC_v3.md sections 5.4, 5.6).

One 128 x 128 table per life (per environment): block ID, creature ID, last-write step. int32 each: 192 KB.
Relative cells lie in [-63, 63] within a life, so indexing modulo 128 is collision-free.
"""
import jax
import jax.numpy as jnp

PERIOD = 128
UNKNOWN = -1


def integrate(cell, delta):
    """cell: (2,) int relative position; delta: (2,) int in {-1, 0, 1}."""
    return cell + delta


def table_index(cell):
    return jnp.mod(cell, PERIOD)


def unwrap(idx):
    """Table index -> relative cell in [-64, 63]."""
    return jnp.where(idx >= PERIOD // 2, idx - PERIOD, idx)


def place_code(cell, centers, kappa=104.0):
    """von Mises bumps on the period-128 torus; centers: (1024, 2) cells on a 32 x 32 grid, 4-cell spacing."""
    th = 2 * jnp.pi * cell / PERIOD
    mu = 2 * jnp.pi * centers / PERIOD
    a = kappa * (jnp.cos(th[0] - mu[:, 0]) + jnp.cos(th[1] - mu[:, 1]) - 2.0)
    v = jnp.exp(a)
    return v / (jnp.linalg.norm(v) + 1e-8)


def place_centers(spacing=4):
    g = jnp.arange(0, PERIOD, spacing)
    return jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2).astype(jnp.float32)


def map_init():
    full = lambda v: jnp.full((PERIOD, PERIOD), v, jnp.int32)
    return dict(block=full(UNKNOWN), mob=full(UNKNOWN), t_seen=full(-1))


def write_mask(m, u, pi, c_write, b_w):
    """Arousal lowers the write threshold; c_write is a cost vector over body variables."""
    return m * (1.0 + b_w * u) > jnp.dot(pi, c_write)


def map_write(mem, cells, blocks, mobs, t, do_write):
    """cells: (k, 2) relative cells of candidate view cells; do_write: (k,) bool. Cells must be distinct."""
    idx = table_index(cells)
    i, j = idx[:, 0], idx[:, 1]
    keep = lambda tbl, new: tbl.at[i, j].set(jnp.where(do_write, new, tbl[i, j]))
    return dict(block=keep(mem["block"], blocks), mob=keep(mem["mob"], mobs),
                t_seen=keep(mem["t_seen"], jnp.full_like(blocks, t)))


def read_by_place(mem, cell):
    i, j = table_index(cell)
    return mem["block"][i, j], mem["mob"][i, j], mem["t_seen"][i, j]


def read_nearest(table, here, target_id, k_r=3):
    """Nearest cells holding target_id, by Manhattan distance in unwrapped relative coordinates.
    Returns offsets from `here` (k_r, 2) and distances (k_r,); distance INT_MAX means no hit."""
    ii, jj = jnp.meshgrid(jnp.arange(PERIOD), jnp.arange(PERIOD), indexing="ij")
    rel = unwrap(jnp.stack([ii, jj], -1))
    dist = jnp.abs(rel - here).sum(-1)
    big = jnp.iinfo(jnp.int32).max
    dist = jnp.where(table == target_id, dist, big)
    neg, flat = jax.lax.top_k(-dist.ravel(), k_r)
    return rel.reshape(-1, 2)[flat] - here, -neg

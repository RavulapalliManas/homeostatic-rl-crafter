"""Block and creature memory with slots keyed by world cell (SPEC_v5 sections 8.3-8.7).

One memory per environment slot, M slots: world cell (dx, dy relative to birth), block type last seen, creature
last seen (0 none, 1 zombie, 2 cow, 3 skeleton), life step last written, priority, in-use flag. Writes are
discrete (no gradient); reads return the nearest matching slot, never an average.
Memory per environment: M x 6 values (M = 256: about 6 KB).
"""
import jax
import jax.numpy as jnp

WATER, STONE, TABLE, RIPE_PLANT = 3, 4, 11, 16
ZOMBIE, COW, SKELETON = 1, 2, 3
N_QUERY = 5
BIG = 1e9


def init(M):
    return dict(key=jnp.zeros((M, 2), jnp.int32), blk=jnp.full((M,), -1, jnp.int32), cr=jnp.zeros((M,), jnp.int32),
                t=jnp.zeros((M,), jnp.int32), r=jnp.zeros((M,)), u=jnp.zeros((M,), bool))


def cell_contents(mp):
    """(7, 9, 21) view -> block type (63,) and creature code (63,)."""
    flat = mp.reshape(63, 21)
    blk = jnp.argmax(flat[:, :17], -1)
    cr = jnp.where(flat[:, 17] > 0, ZOMBIE, jnp.where(flat[:, 18] > 0, COW, jnp.where(flat[:, 19] > 0, SKELETON, 0)))
    return blk, cr


def world_cells(p):
    """World coordinates (dx, dy) of the 63 view cells for path-integrated position p."""
    i, j = jnp.meshgrid(jnp.arange(7), jnp.arange(9), indexing="ij")
    return p[None, :] + jnp.stack([j.reshape(-1) - 4, i.reshape(-1) - 3], -1)


def write(mem, cells, blks, crs, gains, t_life, price_write, price_slot):
    """Candidates processed in the given order (the caller sorts by attention). Returns memory and counts
    (overwrites, allocations)."""
    def one(c, x):
        mem, n_ow, n_al = c
        w, bk, cr, g = x
        match = mem["u"] & jnp.all(mem["key"] == w, -1)
        exists = match.any()
        i_match = jnp.argmax(match)
        free = ~mem["u"]
        i_new = jnp.where(free.any(), jnp.argmax(free), jnp.argmin(jnp.where(mem["u"], mem["r"], BIG)))
        do_ow = exists & (g > price_write)
        do_al = ~exists & (g > price_slot)
        idx = jnp.where(exists, i_match, i_new)
        do = do_ow | do_al
        new_r = jnp.where(do_ow, mem["r"][idx] + g, g)
        set_ = lambda arr, v: arr.at[idx].set(jnp.where(do, v, arr[idx]))
        mem = dict(key=set_(mem["key"], w), blk=set_(mem["blk"], bk), cr=set_(mem["cr"], cr), t=set_(mem["t"], t_life),
                   r=set_(mem["r"], new_r), u=set_(mem["u"], True))
        return (mem, n_ow + do_ow, n_al + do_al), None

    (mem, n_ow, n_al), _ = jax.lax.scan(one, (mem, jnp.int32(0), jnp.int32(0)), (cells, blks, crs, gains))
    mem = dict(mem, r=mem["r"] * 0.995)
    return mem, n_ow, n_al


def read_nearest(mem, p, sel, t_life):
    """Nearest used slot with sel True (ties: most recent). -> (found, dx/64, dy/64, dist/64, min(age/300, 3))."""
    d = jnp.linalg.norm((mem["key"] - p[None, :]).astype(jnp.float32), axis=-1)
    ok = mem["u"] & sel
    score = jnp.where(ok, d - 1e-6 * mem["t"], BIG)
    i = jnp.argmin(score)
    found = ok.any()
    dp = (mem["key"][i] - p).astype(jnp.float32)
    age = (t_life - mem["t"][i]).astype(jnp.float32)
    return jnp.where(found, jnp.array([1.0, dp[0] / 64, dp[1] / 64, d[i] / 64, jnp.minimum(age / 300, 3.0)]), 0.0)


def features(mem, p, t_life):
    """SPEC_v5 8.7: water, food (cow or ripe plant), table, shelter material (stone), threat (zombie or skeleton)."""
    sels = [mem["blk"] == WATER, (mem["cr"] == COW) | (mem["blk"] == RIPE_PLANT), mem["blk"] == TABLE,
            mem["blk"] == STONE, (mem["cr"] == ZOMBIE) | (mem["cr"] == SKELETON)]
    return jnp.stack([read_nearest(mem, p, s, t_life) for s in sels])       # (5, 5)

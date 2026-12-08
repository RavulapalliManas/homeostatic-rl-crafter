"""Cause of death for scripted policies (random, NOOP) at 1.0x and 2.0x pressure, organism wrapper.
Peak memory: 256 envs x 1,500 steps of small per-step info (a few MB)."""
import json
import jax
import jax.numpy as jnp
import numpy as np
from organism.envs.craftax_wrappers import CAUSES, OrganismConfig, OrganismEnv

out = {}
for pressure in (1.0, 2.0):
    env = OrganismEnv(OrganismConfig(pressure=pressure))
    for policy in ("random", "noop"):
        def one(key):
            k0, k1 = jax.random.split(key)
            _, st = env.reset(k0)
            def body(st, k):
                ka, ks = jax.random.split(k)
                a = jax.random.randint(ka, (), 0, 17) if policy == "random" else jnp.int32(0)
                _, st, info = env.step(ks, st, a)
                return st, (info["died"], info["cause"], info["ep_length"], info["asleep_at_death"], info["dark_at_death"])
            return jax.lax.scan(body, st, jax.random.split(k1, 1500))[1]
        died, cause, length, asleep, dark = map(np.asarray, jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0), 256)))
        n = int(died.sum())
        counts = {c: int(((cause == i) & died).sum()) for i, c in enumerate(CAUSES) if i > 0}
        out[f"{policy}_p{pressure}"] = dict(deaths=n, share={c: round(v / max(n, 1), 3) for c, v in counts.items()},
                                           median_lifespan=float(np.median(length[died])), asleep=int(asleep.sum()), dark=int(dark.sum()))
        print(f"{policy} p{pressure}: deaths {n}, median life {np.median(length[died]):.0f}, "
              + ", ".join(f"{c} {v / max(n, 1):.0%}" for c, v in counts.items() if v) + f"; asleep {int(asleep.sum())}, dark {int(dark.sum())}", flush=True)
json.dump(out, open("../results/diag/death_causes_scripted.json", "w"), indent=1)

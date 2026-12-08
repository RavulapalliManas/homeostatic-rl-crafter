"""Smoke test: env names, observation shapes, state fields, random-policy throughput.

Peak memory: one batch of 4096 symbolic observations (4096 x 1345 x 4 B = 22 MB) plus env state; under 1 GB.
"""
import inspect
import re
import time

import jax
import craftax.craftax_env as ce
from craftax.craftax_env import make_craftax_env_from_name

names = sorted(set(re.findall(r'"(Craftax[-A-Za-z0-9]+)"', inspect.getsource(ce))))
print("env names in make_craftax_env_from_name:", names)
for name in ["Craftax-Classic-Symbolic-v1", "Craftax-Classic-Pixels-v1", "Craftax-Symbolic-v1"]:
    env = make_craftax_env_from_name(name, auto_reset=True)
    p = env.default_params
    obs, st = env.reset(jax.random.PRNGKey(0), p)
    mt = getattr(p, "max_timesteps", None)
    print(f"{name}: obs {obs.shape} {obs.dtype}, actions {env.action_space(p).n}, max_timesteps {mt}")

env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=True)
p = env.default_params
obs, st = env.reset(jax.random.PRNGKey(0), p)
print("state fields:", list(st.__dataclass_fields__))
print("achievements", st.achievements.shape, st.achievements.dtype,
      "| health, food, drink, energy", st.player_health, st.player_food, st.player_drink, st.player_energy,
      "| position", st.player_position)

N, T = 4096, 1000


def rollout(key):
    obs, s = jax.vmap(env.reset, (0, None))(jax.random.split(key, N), p)

    def step(s, k):
        ka, ks = jax.random.split(k)
        a = jax.random.randint(ka, (N,), 0, 17)
        o, s, r, d, i = jax.vmap(env.step, (0, 0, 0, None))(jax.random.split(ks, N), s, a, p)
        return s, (r.sum(), d.sum())

    s, (r, d) = jax.lax.scan(step, s, jax.random.split(key, T))
    return r.sum(), d.sum()


f = jax.jit(rollout)
t = time.time(); out = jax.block_until_ready(f(jax.random.PRNGKey(1))); c = time.time() - t
t = time.time(); out = jax.block_until_ready(f(jax.random.PRNGKey(2))); r = time.time() - t
print(f"random policy, {N} envs x {T} steps: compile+run {c:.1f} s, run {r:.2f} s -> {N * T / r / 1e6:.2f}M steps/s; "
      f"reward sum {float(out[0]):.1f}, episodes ended {int(out[1])}")

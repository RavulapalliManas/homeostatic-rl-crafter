# DreamerV3 with homeostasis: architecture and modification spec

29 Sep 2026. For Manas, who will make the changes in DreamerV3. Nothing here is built or run.

**Question.** Do our homeostatic measures help a world-model agent learn Crafter? Line A (model-free PPO) found an inverted U in need pressure, peaking near 6× and confirmed on fresh seeds. DreamerV3 already has the parts our Line B tried to build: a world model, and learning from imagined experience. So this tests the homeostatic layer on a strong, working base.

Every DreamerV3 and Crafter fact below was checked against the paper and the code; see `checks/provenance_development_v6.md`, items 21, 23 and 24. Code references are to `github.com/danijar/dreamerv3` at commit e3f0224869 and `github.com/danijar/crafter` at commit e04542a215.

---

## 1. DreamerV3 as it is

```
observation x_t (image 64×64, plus any vector keys)
   │ encoder (CNN for images, MLP for vectors; symlog on vectors)
   ▼
RSSM world model
   h_t = f(h_{t-1}, z_{t-1}, a_{t-1})        deterministic state (block GRU)
   z_t ~ q(z_t | h_t, x_t)                  stochastic state (categorical codes, 1% uniform mix)
   ẑ_t ~ p(ẑ_t | h_t)                       dynamics predictor (used in imagination)
   heads on (h_t, z_t): decoder x̂_t, reward r̂_t (symexp two-hot), continue ĉ_t (binary)
   ▼
Imagination: from replayed states, roll the dynamics predictor 15 steps with the actor
   ▼
Actor-critic trained on imagined trajectories
   critic v(s): return distribution (symexp two-hot), slow EMA target
   actor π(a|s): loss −sg((R^λ − v)/max(1, S)) log π − η H(π), η = 3e-4
   S = 95th − 5th percentile of returns (return normalization)
```

Settings that matter here (paper Table 4 and `configs.yaml`):

| Setting | Value |
|---|---|
| Discount horizon 1/(1 − γ) | 333 (γ ≈ 0.997) |
| Imagination horizon | 15 |
| Return λ | 0.95 |
| Replay | capacity 5 × 10^6; batch 16 sequences × 64 steps |
| Optimizer | LaProp, learning rate 4 × 10^−5, AGC 0.3 |
| Crafter run | 1.1M steps, 1 environment, train ratio 512 |
| Default model | size200m setting (deter 8192, hidden 1024); sizes from 12M to 400M exist |

Two code facts shape the changes:
- **Extra observation keys are handled for free.** `agent.py` encodes and decodes every key except `is_first`, `is_last`, `is_terminal` and `reward`. A new vector key such as `body` is encoded, and the world model learns to predict it.
- **Termination sets future value to zero.** The continue target is `1 − is_terminal` (times 1 − 1/horizon), and `imag_loss` puts zero value after a terminal step.

Crafter's own reward is already weakly homeostatic: `(health − last_health) / 10`, plus 1.0 when a new achievement unlocks (`crafter/env.py`).

---

## 2. What we add

Changes are listed from cheapest to most invasive. Each names its file, its equation, and the result it rests on.

### M1. Body as an observation (environment)
Add `body = (health, food, drink, energy, safety)`, each scaled to [0, 1]:
- The first four come from `info['inventory'] / 9`.
- Safety follows SPEC_v5 §3.3. Build the threat field from visible zombies and skeletons (from `info['semantic']` around `info['player_pos']`) plus darkness times exposure.

File: a new env, `embodied/envs/crafter_organism.py`, copied from `crafter.py`. DreamerV3 then encodes the body and learns to predict it.

### M2. Need pressure (environment)
After each step, add `(m_need − 1) × increment` to the player's `_hunger`, `_thirst` and `_fatigue` counters, where the increment is 1 awake and 0.5 asleep. This mirrors Crafter's own update in `crafter/objects.py`. It equals SPEC_v5 §1.3 because Crafter's thresholds (25, 20, 30) give the drain rates we measured (1/26, 1/21, 1/31). Pressures to test: 1×, 6×, 24×.

### M3. Homeostatic reward with a survival offset (environment)
Return a second reward key:

$$r^{h}_t = \frac{D_{\max} - D(b_t)}{D_{\max}}, \qquad D(b) = \sum_k (1 - b^k)^2,\ D_{\max} = 5$$

**Why the offset is needed.** SPEC_v5 uses r = −D with a death value of −D_max/(1 − γ). DreamerV3 puts zero value after death. With r = −D, dying would end a stream of negative rewards and look good. The offset form is the SPEC's scheme exactly. For any life ending at step T, the two returns differ by the constant D_max/(1 − γ), so they give the same advantages and the same best policy.

### M4. Two reward streams, as in Line A (agent)
Line A found the pressure effect with two value streams: homeostatic (γ 0.99) and achievements (γ 0.997), each normalized on its own, with advantages summed. In `dreamerv3/agent.py`:
1. Add a second reward head `rew_h` trained on `obs['reward_h']`, a second critic `val_h`, and their own `retnorm`, `valnorm` and `advnorm`.
2. Run `imag_loss` once per stream, the homeostatic one with horizon 100 (γ 0.99).
3. Train the actor on the sum of the two normalized advantages.

Cheaper alternative: a single stream `reward + w_h · reward_h`. It is simpler, but the weight w_h has no measured value, and the achievement signal can drown in the dense homeostatic one.

### M5. A body head, and reward read from the predicted body (agent, optional)
Add a small head `body_head: (h, z) → b̂` trained on `obs['body']`. In imagination, compute the homeostatic reward exactly from the predicted body, (D_max − D(b̂))/D_max, instead of learning it. This matches our planner's chain value in SPEC_v5 §10.3. It is also the input M6 needs during imagination.

### M6. Price-set temperature (agent)
Compute the prior price from the body (SPEC_v5 §4.2: one-unit drive differences divided by 1 − γ), then λ = sum of the price vector and τ = 1/(1 + λ/λ_ref).
- Divide the actor's logits by τ in three places: at acting time (`Agent.policy`, using `obs['body']`), in imagination (`policyfn`, using `body_head`), and in `imag_loss` (log π and entropy).
- λ_ref is the median λ under the base policy, measured on the 1× run.
- Add a flag for a fixed τ, the control arm.

In Line A this channel rose steadily with pressure (1/τ 2.46 → 4.0 → 4.68 at 1×, 6×, 24×). It is the main rival explanation for the inverted U.

### M7. Logging
Log per update: the body means; D; λ; τ; policy entropy (DreamerV3 already logs `ent/action` and `rand/action`); each stream's return range. Log per life: lifespan, cause of death, sleep share, and whether death came while asleep. In Line A the share of deaths while asleep went from 6% to 62% across pressures.

---

## 3. Experiments

### 3.1 Pilot, before anything else
Vanilla DreamerV3 on the organism env at 1×, 2 seeds, 1M steps, at a small size (size12m or size25m). It measures three things:
1. Wall-clock time and cost per run. This prices everything else before any launch.
2. Seed spread, to size the main runs. At our Line A spread (SD 0.29) it takes 20 seeds to see 0.26.
3. That the new keys and the offset reward train without errors.

### 3.2 Main design (all evaluated at 1×)

| Arm | Reward | Temperature | Pressure |
|---|---|---|---|
| V | Crafter's own reward | DreamerV3 default | 1×, 6×, 24× |
| H | Two streams, M3 + M4 | Price-set, M6 | 1×, 6×, 24× |
| H-fixτ | Two streams | Fixed at the 1× median | 6×, 24× |

Metric: Crafter score AUC over 8 checkpoints (every 125k steps), the same as Line A, plus lifespan.

### 3.3 Predictions, fixed before the runs
1. **Inverted U with homeostasis.** In arm H: AUC(6×) > AUC(1×) and AUC(6×) > AUC(24×), one-sided p < 0.05, as in Line A.
2. **Pressure alone.** In arm V, pressure without the homeostatic reward gives a smaller 6× advantage than in arm H. This is the test that the homeostatic layer, not the harder world alone, carries the effect.
3. **Temperature channel.** If the 6× advantage in H-fixτ is less than half of that in H, temperature carries most of the effect.

---

## 4. Pitfalls

- **Sign at death.** Without the M3 offset, a homeostatic reward of −D gives the agent an incentive to die. Check that lifespan rises with training in the pilot.
- **Stream balance.** Dense survival reward can swamp achievements in one stream; M4 avoids this. If you use the single stream, log each term's share of the return.
- **Model size and compute.** The default Crafter setting uses the large model and train ratio 512. Our arms use one fixed smaller size, so our scores are not comparable to published DreamerV3 Crafter results. Compare arms with each other only.
- **Vanilla already sees health.** Crafter's reward includes ±0.1 per health unit. Arm V is weakly homeostatic, which makes prediction 2 conservative.
- **Safety needs the semantic view.** If building it is slow, run first without safety (4 body variables) and add it later.

---

## 5. Left out on purpose

Curiosity, our slot memory, our planner, development stages and nurturers all stay out. DreamerV3's world model and imagination cover what Line B tried to build. The first question is only whether the homeostatic layer helps a world-model agent. The other parts can follow one at a time, with the logging above.

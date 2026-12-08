# Organism: a homeostatic world-model agent for Crafter

**Design spec, v3 (27 Sep 2026).** This replaces v2 ([SPEC_v2.md](SPEC_v2.md)). It applies the seven fixes from the v2 review and the four decisions signed off on 27 Sep 2026. Section 0 lists every change.

Companion files in this folder:

- [PROVENANCE.md](PROVENANCE.md): the source and link for every number or fact taken from a paper or from the Craftax code.
- [checks/review_checks.py](checks/review_checks.py) and [checks/review_checks.out.txt](checks/review_checks.out.txt): the script and output behind every number this spec computes itself. Section letters (for example "checks §C") point into that output.
- [SPEC_v1.md](SPEC_v1.md) and [SPEC_v2.md](SPEC_v2.md): earlier versions. SPEC_v2.md §0 lists the v1 to v2 changes.

Items marked *(verify)* are facts that must be checked against the source before code or claims depend on them. Section 3.1 lists the items already checked.

---

## 0. Changes from v2

### 0.1 Signed-off decisions

| # | Decision | Consequence written into v3 |
|---|---|---|
| D1 | Path integrator with period 128 cells per axis | It never wraps in a life, so it is the same as two integer counters. No claim about toroidal topology. 1,024 place cells at 4-cell spacing |
| D2 | Cell-keyed map memory | Neural Map (Parisotto and Salakhutdinov) is the cited precedent. The biology is an analogy only. On the symbolic track, α, β, η and b_w have no gradient path and become fixed or swept. H5's primary outcomes are lifespan and score |
| D3 | $\gamma_{\text{loc}} = 0.99$ | Death value −400. Discount modulation is rescaled to horizon units. The price warmup ramps on price signal-to-noise |
| D4 | H7 is secondary | Its falsification row is filled before Stage 5. Every report labels it secondary |

### 0.2 All changes

| # | v2 | v3 | Why |
|---|---|---|---|
| 1 | H1 evaluated every arm at native pressure | **6 × 6 cross-evaluation**: every arm under every pressure. H1 needs the U in every evaluation column, and the peak must not follow the evaluation condition (Section 9.1) | Native-pressure evaluation gives the 1.0× arm a home advantage. That alone makes an inverted U with its peak at 1.0× |
| 2 | Yoked lifespans resampled from the whole run | Yoked by training step (25k-step windows) | Lifespans grow as the agent learns |
| 3 | Slot memory keyed by place-code similarity, softmax reads | **Direct-addressed map memory keyed by integer cell**. Reads by place are exact lookups. Reads by content return the nearest matching cells, not an average (Section 5.6) | v2 merged adjacent cells, blended reads, and averaged two lakes to a point near neither (checks §B) |
| 4 | Torus period 64 | **Period 128.** Directions come from unwrapped relative cells | At period 64 the shortest torus path points the wrong way on at least one axis for 42.6% of position pairs. At period 128 the rate is 0% (checks §C) |
| 5 | Place cells were the memory key | Place cells are a world-model input only | The cell is the key (D2) |
| 6 | Content was a learned CNN token | Content is the block ID and creature ID on the symbolic track, and the fixed codebook index on the pixel track | Exact, discrete content. No token blending |
| 7 | Pressure sweep scaled food and drink drain only | The sweep scales **food, drink and energy** drain. Thinking, memory and learning costs use the same drain vector as basal cost | v2 never changed the price of thinking or memory under pressure |
| 8 | H7 regressed behavior that includes chain length; "no effect in the no-pricing arm" | H7 is **secondary**. "Pricing off" is defined exactly. The test is the arm × price interaction on outputs that the price does not set (Section 9.4) | Chain length and exploration temperature are set by the price, so they track it by design |
| 9 | $\gamma_{\text{loc}} = 0.9$ | $\gamma_{\text{loc}} = 0.99$; death value −400 | At 0.9 the price looks about 20 steps ahead (checks §F). Food runs from full to empty in 234 steps (checks §I) |
| 10 | Price by autodiff of $V_{\text{loc}}$ w.r.t. the body input | **One-unit finite difference** (value lost when one unit is spent) | Body variables are integers 0 to 9. Input gradients are noisy. Cost: 4 extra forward passes |
| 11 | ζ ramped on value loss | ζ ramps on **price signal-to-noise** | A longer horizon makes the value function noisier |
| 12 | Discount modulation $\gamma_t = \gamma_0 - g_\gamma\,\mathrm{relu}(-v_t)$ | Horizon rule: $1-\gamma_t = (1-\gamma_0)(1 + g_H\,\mathrm{relu}(-v_t))$, $g_H = 0.5$ | At $\gamma_0 = 0.99$, the v2 rule cut the horizon 6.0×, not 1.5× (checks §H) |
| 13 | σ from the Stage 1 score; two-sample formula for everything | σ from a pilot of the H1 metric; seeds from the upper confidence bound; power for the two-lines test by simulation | Stage 1 σ belongs to a different metric. With 5 seeds, the seed count is uncertain by up to 8.3× (checks §G) |
| 14 | H2 at three pressure levels | H2 at all **six** levels: on, off, fixed-at-average (18 arms) | Three levels cannot place a peak |
| 15 | ω(λ) on outside the H1 sweep | ω fixed at $\omega_0$ in every hypothesis test that compares pressures (H1, H2, H7). ω(λ) is an ablation | ω(λ) lowers achievement pay under pressure by construction |
| 16 | Reference table mixed Dedieu's two variants | Corrected (Section 3.2) | Source error |
| 17 | No compute section | Section 3.7. Stage 3 cost is measured before Stage 5 is committed | Dedieu's world-model agent took 101.2 to 366.5 H100-hours per run |
| 18 | — | Sleep steps and replay count logged per arm | Energy scaling changes sleep time, and sleep is when consolidation runs |

---

## 1. Summary

We are building an agent treated as an organism. It goes through a provisioned childhood where food is supplied. Then it lives under full survival pressure until it dies. Everything it does costs the resources its body runs on. The marginal value of those resources, learned from its own value function, sets the price of acting, thinking, remembering and exploring.

The central claim: **sample efficiency is a function of survival pressure and emotion.** Moderate background pressure gives a dense learning signal and forces prioritization. Emotional state (valence and arousal computed from the body) retunes how the agent learns. The prediction is an inverted U in pressure, with emotional modulation moving the peak.

On top sits spatial structure. A path integrator tracks the agent's own position. A place-cell code of that position feeds the world model. A map memory keyed by world cell stores what the agent saw there and answers "what is here?" and "where is the nearest water?". This memory follows Neural Map (Parisotto and Salakhutdinov). The biological names are analogies. Each part is tested by removal, not by resemblance. A world model with a persistent prefrontal-style state plans by predicting chains of future states.

Testbed: Crafter via Craftax-Classic. Stretch goal on the standard benchmark: a **Crafter score of at least 50.5%** (the human score) at 1M steps.

---

## 2. Thesis and hypotheses

### 2.1 The claim

An organism under constant, moderate survival pressure, whose internal state modulates how it learns, learns from fewer samples than the same learner without that pressure or modulation.

Mechanisms:

1. **Pressure is a dense signal.** Reward tied to the body carries information every step.
2. **Pressure prioritizes.** A learned price decides what is worth attending to, remembering and thinking about.
3. **Emotion sets the meta-parameters** (Doya, 2002). Valence and arousal adjust memory writes, exploration, time horizon and attention.

### 2.2 Hypotheses

| ID | Rank | Hypothesis | Test |
|---|---|---|---|
| H1 | primary | Learning speed is an inverted-U function of background pressure. | 6 × 6 cross-evaluation; ω fixed; yoked-lifespan control; two-lines test in every column; peak-location slope (Section 9.1) |
| H2 | primary | Emotional modulation raises the curve and moves its peak to higher pressure. It beats the same meta-parameters fixed at their average modulated values. | Modulation on / off / fixed-at-average at all six pressures (Section 9.2) |
| H3 | primary | Survival stakes matter beyond reward density. | Dense-reward control: same reward terms, no death, pricing off (Section 9.3) |
| H4 | primary | A provisioned childhood improves adult sample efficiency. The best childhood length is longer in more complex worlds. | Childhood on/off; weaning sweep on Craftax-Classic and full Craftax |
| H5 | primary | The map memory improves organism-track lifespan and score. | Memory on vs off. Path efficiency on returns is a manipulation check, not the outcome (Section 9.5) |
| H6 | primary | The architecture's advantage over the baseline grows with environment complexity. | Architecture × complexity interaction |
| H7 | **secondary** | At matched drive level, behavior depends on the learned price more with pricing on than with pricing off. | Arm × price interaction on outputs the price does not set (Section 9.4) |
| H8 | stretch | Standard-track Crafter score ≥ 50.5% at 1M steps. | Standard protocol, pixels |

**Unit tests, not hypotheses (true by construction):** fewer memory writes under a high price; shorter chains under a high price; lower exploration temperature under a high price; less achievement pay under a high price when ω(λ) is on.

A secondary hypothesis is reported as secondary in every write-up. It is never promoted to primary after the data are in.

### 2.3 Falsification (fill in before running each experiment; do not edit afterwards)

| ID | Minimum effect that counts as support | Seeds per arm (Section 2.4) | Test | Filled in on |
|---|---|---|---|---|
| H1 | | | (a) two-lines test in every evaluation column, both slopes significant with opposite signs, all six columns pass (intersection-union test); (b) peak-location slope inside ±δ_peak, δ_peak = ___ | |
| H2 | | | | |
| H3 | | | | |
| H4 | | | | |
| H5 | | | lifespan and score, memory on vs off | |
| H6 | | | interaction term, architecture × complexity | |
| H7 (secondary) | | | arm × price interaction; must be filled before Stage 5 | |
| H8 | score ≥ 50.5% | | one-sided test against 50.5 | |

### 2.4 Seeds

1. Run a pilot of the actual H1 metric in Stage 2A: 10 seeds at each of the two pilot pressure levels.
2. Estimate σ of the H1 metric from the pilot. Use the upper 95% confidence bound of σ, not the point estimate. With 10 seeds, that bound is 1.83 times the estimate (checks §G).
3. For pairwise contrasts, seeds per arm $n = 2(z_{1-\alpha/2} + z_{1-\beta})^2\sigma^2/\delta^2$ with α = 0.05 and power 0.8.
4. For the two-lines test, estimate power by simulation: draw curves with the preregistered effect and the pilot σ, run the test, count passes.
5. Minimum 5 seeds per arm.

---

## 3. Environment and protocol

### 3.1 Crafter facts the code depends on

Checked against the source (links in PROVENANCE.md):

- 64 × 64 world. Local view of 7 × 9 cells: 4 cells west and east, 3 north and south (`OBS_DIM = (7, 9)`).
- 17 discrete actions, in this order: NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT, MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD.
- 22 achievements, stored as booleans (first unlock only). Repeats must be detected by the wrapper (Section 4.4).
- Body: health, food, drink, energy, each 0 to 9. Awake, food drops one unit every 26 steps (hunger > 25), drink every 21 (thirst > 20), energy every 31 (fatigue > 30). Sleep halves hunger and thirst growth and restores energy. Health recovers when all three needs are met (the energy need counts as met while asleep) and falls otherwise. *(verify the exact sleep condition)*
- Day length 300 steps. Episode ends at health zero or at 10,000 steps.
- Standard reward: +1 per first unlock, plus 0.1 × health change.

Still open *(verify)*: the environment names in Section 3.3; whether the reference scoring computes success rates per seed and then averages.

### 3.2 Metrics

Two metrics are in use in the literature. Report both.

- **Crafter score:** geometric mean of per-achievement success rates,
  $$S = \exp\Big(\tfrac{1}{N}\sum_{i=1}^{N}\ln(1+s_i)\Big) - 1, \qquad s_i \in [0,100]$$
- **Reward %:** arithmetic mean of success rates (equivalently, achievements unlocked per episode / 22).

Success rates pool **all training episodes up to 1M steps**. So both metrics measure the whole learning curve, not the final policy. A slow start costs permanently.

Reference points at 1M steps (PROVENANCE.md):

| | Crafter score | Reward % |
|---|---|---|
| Human experts | 50.5 ± 6.8 | 65.0 ± 10.5 |
| DreamerV3 | 14.5 ± 1.6 | 53.2 ± 8 |
| Dedieu et al. 2025, fast variant | 27.91 ± 0.63 | 67.42 ± 0.55 |
| Dedieu et al. 2025, slow variant | 31.77 ± 1.43 | 69.66 ± 1.20 |

H8's target, score ≥ 50.5%, is far above the best published score (31.77%). Milestones: beat DreamerV3's score, then Dedieu's slow-variant score, then 50.5%.

### 3.3 Library

Craftax (JAX). Craftax-Classic reproduces Crafter and runs "up to 250x faster" than the Python original. Environment names *(verify)*: `Craftax-Classic-Symbolic-v1` (development), `Craftax-Classic-Pixels-v1` (headline), `Craftax-Symbolic-v1` (complexity test).

### 3.4 Two tracks

| | Standard track | Organism track |
|---|---|---|
| Purpose | Comparable benchmark numbers | The scientific claims |
| Game | Unmodified | Wrapped (Section 4) |
| Observation | Pixels for the headline; symbolic during development | Symbolic first; inventory and body stats removed from the view |
| Reward | Standard Crafter reward (homeostatic terms may be added in training) | Homeostatic reward (Section 4) |
| Childhood provisioning | Only as a disclosed training curriculum; scored episodes unmodified | Yes |
| Metabolic costs | No | Yes |
| Metrics | Score and reward % at 1M steps | Lifespan, cross-evaluation curves, score, behavior |

### 3.5 Budget and pretraining

- All environment steps count toward 1M, including the steps used to train perception (Section 5.3).
- No pretraining in Stages 0 to 5. Any later pretraining is disclosed. It must not be Crafter or built from knowledge of Crafter's achievement structure.

### 3.6 Parallel environments

Parallel environments share slow weights, which makes them a population in disguise. They are allowed for engineering reasons. Every step in every environment counts toward the budget. Each environment has its own body, map memory and life. Report the number of parallel environments. Do not describe results as "one organism" without this caveat.

### 3.7 Compute

- **Line A (model-free).** Reference: Dedieu's model-free baseline trained 11M steps in 15 min on one A100, that is 1.36 min per 1M steps. Our cost is measured in Stage 1.
- **Stages 3 to 5 (world model and planning).** Reference: Dedieu's world-model agent took 101.2 H100-hours per run (fast variant) and 366.5 (slow variant). At that cost, H2's 90 runs (18 arms × 5 seeds) need 9,108 to 32,988 H100-hours (checks §J). The agent's compute, not the environment, sets this cost.
- Stage 3 measures its own cost per 1M steps. Stage 5 is committed only after that measurement and a priced budget.
- Every GPU launch gets a cost estimate and approval before it starts.

---

## 4. Body, reward and the price

### 4.1 Drives

Body $b = (\text{health}, \text{food}, \text{drink}, \text{energy})$, normalized to $[0,1]$ (one game unit = 1/9). Setpoints $b^*_k$ (maximum by default):

$$D(b) = \sum_k w_k\,(b^*_k - b_k)^p, \qquad p = 2,\ w_k = 1 \text{ (defaults)}$$

$D_{\max} = \sum_k w_k (b^*_k)^p = 4$ with the defaults.

### 4.2 The price

The price is the value of one unit of each body variable under the learned local value function. It is a vector with one entry per variable. Costs spend units, so the price is the value lost when one unit is spent:

$$\pi_{t,k} = V_{\text{loc}}(h_t, \text{pos}_t, b_t) - V_{\text{loc}}(h_t, \text{pos}_t, b_t - e_k/9), \qquad \pi_t \ge 0 \text{ (clipped)}$$

At $b_{t,k} = 0$ no unit can be spent, so the forward difference $V_{\text{loc}}(b_t + e_k/9) - V_{\text{loc}}(b_t)$ is used. Gradients are stopped through $\pi$. It is a decision input, not a training path. It costs 4 extra forward passes of the value head per step.

This is a shadow price: the value of the situation per unit of resource. Unlike the drive level, it looks forward. At the same hunger level, food is worth more when none is nearby. With $\gamma_{\text{loc}} = 0.99$, the look-ahead reaches about 100 steps. In a toy model, the price of one food unit with a cow 50 steps away is 0.44 of the price with no cow. With $\gamma_{\text{loc}} = 0.9$ it is 0.99 (checks §F).

**Price of an activity.** Each activity $a$ drains a cost vector $c_a = c_a^{\text{scalar}}\,\hat d$. Here $\hat d$ is the native drain vector over food, drink and energy, normalized to sum to 1, measured in Stage 0. The activity's price is $\pi_t \cdot c_a$. So pressure on any of the three variables raises the price of every activity.

**Scalar price** where one number is needed (exploration, ω, κ): $\lambda_t = \|\pi_t\|_1$.

**Warmup.** Early in training the value function is meaningless, so the price starts from a myopic prior in the same units:

$$\pi_t = (1-\zeta)\,\pi^0_t + \zeta\,\pi^{V}_t, \qquad \pi^0_{t,k} = \frac{D(b_t - e_k/9) - D(b_t)}{1-\gamma_{\text{loc}}}$$

$\pi^0$ is the value of one unit if the body did not change over the horizon. $\zeta$ ramps with the price signal-to-noise ratio:

$$\text{SNR} = \frac{\text{mean}\,|\pi^V|}{\text{RMSE}(V_{\text{loc}},\ \lambda\text{-returns on a held-out batch})}, \qquad \zeta \leftarrow \max\!\Big(\zeta,\ \mathrm{clip}\big(\tfrac{\text{SNR}-1}{2}, 0, 1\big)\Big)$$

ζ never decreases. Log ζ, SNR and value error, and report when ζ reached 1.

### 4.3 Reward

$$r_t = -D(b_t) + \omega\,r^{\text{glob}}_t + \kappa(\lambda_t)\,I_t$$

- Local survival term: negative drive level (not drive change, which behaves like shaping and barely penalizes death).
- **ω is fixed at $\omega_0$ by default.** The price-weighted form $\omega(\lambda) = \omega_0/(1 + \lambda/\lambda_{\text{ref}})$ is an ablation only (Section 9.8).
- $I_t$: learning progress, the drop in world-model prediction error over a recent window. $\kappa(\lambda) = \kappa_0/(1 + \lambda/\lambda_{\text{ref}})$. It exists only when a world model exists (Line B and Stage 5).

**Death value**, with the discount of the head that bootstraps from it:

$$V_{\text{loc}}(\text{dead}) = -\frac{D_{\max}}{1-\gamma_{\text{loc}}} = -400 \text{ with } \gamma_{\text{loc}} = 0.99, \qquad V_{\text{glob}}(\text{dead}) = 0$$

### 4.4 Achievement reward with bounded habituation

For achievement $k$ occurring for the $n$-th time in this life ($n = 0$ is the first):

$$r^{\text{glob}} = \begin{cases} F_0 & n = 0 \\ F_0\,\varepsilon\,(1-\rho)\,\rho^{\,n-1} & n \ge 1 \end{cases}$$

The repeats sum to at most $\varepsilon F_0$. With $\varepsilon = 0.2$, a life's total for any achievement is at most $1.2F_0$. The first unlock pays exactly what standard Crafter pays, so repeating never pays more than doing something new.

**Repeat detection.** Craftax records first unlocks only, so the wrapper infers each event from state changes. Every rule gets a unit test *(verify each against Craftax state)*:

| Achievement family | Event signature |
|---|---|
| collect wood / stone / coal / iron / diamond / sapling | matching inventory count increases |
| collect drink | drink stat increases while facing water |
| place stone / table / furnace / plant | inventory decreases and the map cell in front changes to that block |
| make pickaxes and swords | tool count increases |
| eat cow | food increases and a cow disappears in front |
| eat plant | food increases from a ripe plant in front |
| defeat zombie / skeleton | the creature in front disappears after attacks |
| wake up | sleeping flag goes from on to off |

### 4.5 Childhood and weaning

Food and drink are topped up unconditionally every $N_{\text{sub}}$ steps, fading as $s_t = s_0 e^{-t/T_{\text{wean}}}$. The subsidy never depends on behavior. Weaning is gradual. $T_{\text{wean}}$ is swept (H4). Continuous accumulators add whole units when they cross 1, capped at the maximum.

### 4.6 Metabolic costs (organism track)

All costs drain the native drain vector $\hat d$ over food, drink and energy (Section 4.2).

| Cost | Charged |
|---|---|
| $c_{\text{basal}}$ | every step; can be negative (below) |
| $c_{\text{think}}$ | per imagined step and per world-model loop |
| $c_{\text{write}}$ | per map-memory cell write |
| $c_{\text{learn}}$ | constant per step |

**Pressure levels.** Measure the native drain rates of food, drink and energy in Stage 0. Express every pressure level as a multiple of them. The multiple applies to all three variables. A negative $c_{\text{basal}}$ adds back a fraction of the native drain, so the sweep can go below the game's own pressure.

Energy scaling changes how long the agent sleeps. Log sleep steps per life in every arm. In Stage 5, also log replay count per arm, because consolidation runs during sleep.

Implementation: continuous per-variable accumulators; whole units are subtracted from (or added to) the game state when an accumulator crosses 1.

### 4.7 Failure integrator

Leaky integrate-and-fire over failure events:

$$u_{t+1} = u_t\,e^{-1/\tau_{\text{fail}}} + f_t, \qquad \text{spike if } u \ge u_{\text{thresh}} \text{ and not refractory}$$

$f_t = 1$ when health drops, plus 1 when valence falls below a threshold. A spike forces replanning and briefly raises exploration temperature. Cost leniency after spikes is an ablation only. The agent does not see $u$.

### 4.8 Life structure

One world is one life. Childhood (provisioned) → adulthood (full pressure) → death (terminal value, slow-weight update, map memory lost) → next life in a new world.

---

## 5. Architecture

### 5.1 Diagram

```mermaid
flowchart TB
    V[Local view<br/>no inventory] --> P[Perception]
    B[Body stats] --> M[Modulation<br/>valence, arousal]
    A[Last action + view shift] --> PI[Path integrator<br/>period 128]
    PI --> PC[Place-cell code]
    subgraph WM[World model, looped K times]
        BLK[Attention block] <--> H[PFC state h]
    end
    P --> BLK
    PC --> BLK
    M --> H
    PI --> MEM[Map memory<br/>keyed by cell]
    V --> MEM
    MEM -- nearest reads --> BLK
    BLK --> PM[Priority map]
    H --> VAL[Values<br/>local + global]
    VAL --> PR[Price π, one-unit difference]
    PR --> PL[Planning<br/>chains, replan]
    VAL --> PL
    PL --> ACT[Action, 1 of 17]
    ACT --> A
    PM -. which cells to write .-> MEM
```

```mermaid
flowchart LR
    CH[Childhood<br/>food provided] --> AD[Adulthood<br/>full pressure]
    AD --> DE[Death<br/>health = 0]
    DE -- next life: updated slow weights, empty memory --> CH
```

### 5.2 Modules

| Module | Input | Output | Starting size | Learns by |
|---|---|---|---|---|
| Perception | local view | one token per cell, dim 128 | 3-layer CNN, 64 channels | SGD inside the budget, then frozen (5.3) |
| Interoception | body stats | body vector, dim 4 | none | none |
| Modulation | body, λ, surprise, spike | valence, arousal, meta-parameter multipliers | small MLP | SGD where a gradient path exists (7.5) |
| Velocity encoder | last action, view shift | displacement, one of 5 classes (none, left, right, up, down) | MLP | SGD |
| Path integrator | displacement | relative cell, period 128 | integer addition | fixed |
| Place-cell layer | relative cell | place code, dim 1,024 | 32 × 32 von Mises bumps | fixed |
| Map memory | relative cells and contents of written view cells | exact reads by cell; nearest reads by content | 128 × 128 table per life | gated writes (5.6) |
| World model block | cell tokens, place token, memory read tokens, $h$, body, action | next-state predictions, updated $h$ | 1 transformer block, dim 256, 4 heads, looped $K=4$ | SGD |
| PFC state $h$ | world-model output | $h_t$, dim 256 | gated recurrent unit | SGD |
| Priority map | cell tokens, $h$, uncertainty, raw view change | weights over cells | small MLP | SGD + auxiliary target |
| Value heads | $h$, place code, body | $V_{\text{loc}}$, $V_{\text{glob}}$ | MLP | TD |
| Price | $V_{\text{loc}}$, body | $\pi_t$ | one-unit differences | none (derived) |
| Policy | $h$, place code, body | 17 actions | MLP | PPO / planning |

### 5.3 Perception

- Trained by SGD **inside the 1M budget**, jointly with the rest, then frozen at step $T_{\text{freeze}}$ (default 200k). Every step counts.
- Pixels: patches mapped to a codebook built online. An entry is fixed once created, so downstream targets never move.
- Organism track: inventory and body stats removed from the view. Body stats go through interoception. Inventory is withheld by default (ablation: give it as input). *(verify slicing for the Craftax version in use)*

### 5.4 Path integrator

- The agent keeps its position as a relative integer cell, starting at (0, 0) in each life. It never sees its world coordinates.
- Update: $\text{cell}_{t+1} = \text{cell}_t + \Delta_t$, where $\Delta_t$ is the velocity encoder's class (none, left, right, up, down). A discrete displacement keeps the position on integer cells.
- **Velocity comes from the observed view shift, not the action alone**, because movement is often blocked.
- The phase on the torus is $\theta = 2\pi\,\text{cell}/128$. The period is 128 cells, at least twice the world width. Within one life, every relative offset lies in −63 to 63, so no two world cells are ever closer around the back. Torus displacement equals true displacement (checks §C: 0 of 4,096 pairs wrong per axis).
- At this period the integrator is the same as two integer counters. We make no claim about toroidal topology. Its removal test compares it against a plain counter.
- Router and day-phase mapping: deferred to Stage 6. Position is the only mapping until then.

### 5.5 Place-cell layer (world-model input only)

1,024 von Mises bumps on the period-128 torus, centers on a 32 × 32 grid (4-cell spacing), width about 2 cells:

$$p_j(\theta) \propto \exp\Big(\kappa_p\big[\cos(\theta_x - \mu_{j,x}) + \cos(\theta_y - \mu_{j,y}) - 2\big]\Big), \qquad \kappa_p \approx 104$$

normalized to unit length. $\kappa_p = 104$ gives the same 2-cell width as v2's $\kappa_p = 26$ at period 64 (checks §D). One life reaches 25% of the plane, so about a quarter of the bumps are active in any life. A linear layer projects the code to a 256-dim place token for the world model. The place code is not the memory key.

### 5.6 Map memory keyed by cell (replaces v2 slot memory)

**Why it changed.** v2 keyed slots by place-code similarity and read them with a softmax. Adjacent cells merged into one slot, reads blended neighbors, and a content read averaged two lakes to a point near neither (checks §B). The fix is exact keys and nearest-match reads.

**Precedent.** Neural Map (Parisotto and Salakhutdinov) is a spatially structured 2D memory for RL agents. This memory follows it. Hippocampal indexing theory was considered as the framing and dropped. That theory indexes the neocortical pattern of an episode and retrieves it from a partial cue. A table keyed by cell does neither. The biology is an analogy only.

**Storage.** One table per life, indexed by the relative cell modulo 128 (collision-free within a life, Section 5.4). Each entry holds:

- block ID (symbolic track) or codebook index (pixel track), or UNKNOWN if never seen;
- creature ID seen there (for example cow), or none;
- the step when the entry was last written.

The table has 16,384 entries, so there is no capacity limit or eviction within a 64 × 64 world.

**What gets written.** Each step the agent sees 7 × 9 cells at known offsets from itself. A view cell's relative cell is the agent's relative cell plus the offset. The candidates are the top $k$ view cells by priority-map weight (default $k = 4$).

**Gate.** For each candidate cell $c$:

$$m_{t,c} = a_{t,c}\;S_t\;(\alpha + \beta\,|\Delta V_t|)$$

**Write rule.** Write cell $c$ only if

$$m_{t,c}\,(1 + b_w u_t) > \pi_t\cdot c_{\text{write}}$$

A write overwrites the entry with the current content and step. Arousal $u_t$ lowers the write threshold, so intense moments are stored more readily. Content is discrete, so there is no graded content update and no write-rate η.

**Read by place** ("what is at this cell?"): an exact lookup. It returns the content and its age, or UNKNOWN.

**Read by content** ("where is the nearest water?"): among cells that hold the queried ID, return the $k_r$ nearest by Manhattan distance in unwrapped relative coordinates (default $k_r = 3$). Each hit returns its offset from the agent and its age. No hit returns "none". There is no averaging across hits.

**Queries.** Every step, the memory issues a nearest read for a fixed list of resource IDs: water, tree, stone, coal, iron, diamond, table, furnace, ripe plant, cow. The hits go to the world model as memory tokens. There is no learned query head.

**Why it matters for planning.** Chains reach 8 steps. A nearest read gives the direction and distance to a remembered resource far beyond that horizon.

Memory is per life and lost at death.

### 5.7 World model with PFC merged in

- One weight-tied block looped $K$ times per step, deep supervision on every loop, halting priced at $\pi_t\cdot c_{\text{think}}$ with at least 1 loop.
- Inputs include the place token and the memory tokens from Section 5.6.
- $h$ is the persistent recurrent state, carried across real and imagined steps; gated updates.
- Predicts next cell tokens, change in body, achievement events. Never pixels.

### 5.8 Priority map

Inputs: expected surprise, expected value relevance, top-down bias from $h$, bottom-up raw change. Outputs: gain on perception and the per-cell weights that choose which cells are write candidates. Auxiliary target: where prediction error will occur next.

### 5.9 Planning

- Up to 8 imagined steps, 16 sampled chains (tree search is an open alternative).
- $Q = \sum_{k=1}^{L}\gamma^k w_k(-D(\hat b_k)) + \gamma^L w_L V(\text{end})$, with $w_k$ discounting by predicted uncertainty.
- Extend a chain only while the expected gain exceeds $\pi_t\cdot(c_{\text{think}} + c_{\text{basal}}\tau_{\text{think}})$; at least 1 step.
- Warmup: off until world-model error is below a threshold. Block teacher forcing in rollouts.
- Commit the best chain in $h$; replan on high surprise or a failure spike.

---

## 6. Modulation (emotion)

$$v_t = D(b_{t-1}) - D(b_t) \quad\text{(valence)}, \qquad u_t = \sigma\big(c_1\lambda_t + c_2 S_t + c_3\,\text{spike}_t\big) \quad\text{(arousal)}$$

| Meta-parameter | Set by | Default formula | Status |
|---|---|---|---|
| Memory write threshold | arousal | write if $m(1 + b_w u_t) > \pi\cdot c_{\text{write}}$ | fixed or swept (no gradient path on the symbolic track) |
| SGD learning-rate multiplier | arousal | $1 + b_l u_t$ | fixed, swept |
| Exploration temperature | price | $\tau_0/(1 + \lambda_t/\lambda_{\text{ref}})$ | fixed |
| Discount | valence | $1-\gamma_t = (1-\gamma_0)\,(1 + g_H\,\mathrm{relu}(-v_t))$ | fixed |
| Attention sharpness | arousal | temperature $\tau_a/(1 + b_a u_t)$ | learned |
| Replay priority | arousal at encoding | $m(1 + b_r u_t)$ | fixed (sampling is not differentiable) |

**Discount rule.** The horizon $1/(1-\gamma)$ shrinks by the factor $1 + g_H\,\mathrm{relu}(-v_t)$, whatever $\gamma_0$ is. With $g_H = 0.5$, a valence of −1 cuts the horizon 1.5×, as v2 intended at $\gamma_0 = 0.9$. The v2 rule at $\gamma_0 = 0.99$ would have cut it 6.0× (checks §H). The rule applies to the local head.

**Valence is sparse.** Awake under native drains, a body unit changes on about 1 step in 8.5 (checks §I). On other steps $v_t = 0$. Whether to smooth valence is Open decision 8.

Moderate arousal speeds learning; extreme arousal collapses exploration and shortens the horizon. That is where the inverted U is expected to come from.

---

## 7. Learning

### 7.1 Losses

| Loss | Target | Notes |
|---|---|---|
| World model | InfoNCE on next cell tokens | hard negatives one action away |
| Place consistency | loop closure | returning to a cell by a different path gives the same relative cell |
| Body prediction | change in body | MSE |
| Achievement prediction | achievement events | BCE |
| Deep supervision | all of the above at every loop | |
| Local value | TD($\lambda$), $\gamma_{\text{loc}} = 0.99$ | on $-D(b)$; death value −400 |
| Global value | TD($\lambda$), $\gamma_{\text{glob}} = 0.997$ | on $r^{\text{glob}}$ |
| Policy | PPO on real data (Lines A and B early); Dyna with warmup later | |
| Priority map auxiliary | next prediction-error location | |

### 7.2 Local memory rule

Gated cell writes as in Section 5.6, every step.

### 7.3 How local and global learning interact

1. Memory writes every step; SGD in batches.
2. SGD shapes the codes around the memory (cell tokens, the velocity encoder, the priority map), not the table contents.
3. Replay of high-priority experience feeds SGD.
4. Writes and thinking are priced at $\pi_t$.
5. At death: terminal value, TD error, slow-weight update; memory lost.

### 7.4 Consolidation during sleep

Crafter's sleep action is the consolidation slot. While asleep, replay high-priority experience and train the world model on it.

### 7.5 Which scalars can be learned

- **Learned:** $b_a$ and $c_1, c_2, c_3$. Arousal sets attention sharpness, which sets perception gain, which reaches the world-model loss. That path carries gradients to $b_a$ and to $c_1$ to $c_3$ through $u_t$.
- **No gradient path on the symbolic track:** $\alpha$, $\beta$ and $b_w$. Writes are hard thresholds over discrete content. These are fixed, and $b_w$ is swept in the gate ablation. $\eta$ no longer exists.
- **Fixed or swept:** everything else (Section 8).

---

## 8. All parameters

### 8.1 Body, reward, price

| Parameter | Default | Status |
|---|---|---|
| $p$, $w_k$ | 2, 1 | fixed |
| $\gamma_{\text{loc}}$, $\gamma_{\text{glob}}$ | 0.99, 0.997 | fixed |
| $V_{\text{loc}}(\text{dead})$ | $-D_{\max}/(1-\gamma_{\text{loc}}) = -400$ | derived |
| $\omega_0$ | 1.0 | fixed (ω(λ) ablation only) |
| $\lambda_{\text{ref}}$ | median λ from Stage 1 | fixed |
| $\kappa_0$ | 0.1 | fixed |
| $F_0$, $\varepsilon$, $\rho$ | 1.0, 0.2, 0.7 | fixed |
| price SNR ramp (ζ = 0 at SNR 1, ζ = 1 at SNR 3) | 1, 3 | fixed |

### 8.2 Development and pressure

| Parameter | Default | Status |
|---|---|---|
| $s_0$, $N_{\text{sub}}$ | offsets native drain; 50 steps | fixed |
| $T_{\text{wean}}$ | | **swept** (H4) |
| pressure multiple of native drain (food, drink, energy) | 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 | **swept** (H1, H2) |
| $c_{\text{think}}$, $c_{\text{write}}$ | small; on the native drain vector | fixed |
| $c_{\text{learn}}$ | constant; on the native drain vector | fixed |
| yoking window | 25k steps | fixed |

### 8.3 Map memory and place code

| Parameter | Default | Status |
|---|---|---|
| path-integrator period | 128 cells | fixed |
| place grid, spacing, $\kappa_p$ | 32 × 32, 4 cells, ~104 | fixed |
| table size per life | 128 × 128 | fixed |
| write candidates per step $k$ | 4 | fixed |
| nearest hits per query $k_r$ | 3 | fixed |
| query list | water, tree, stone, coal, iron, diamond, table, furnace, ripe plant, cow | fixed |
| $\alpha$, $\beta$ | 0.2, 1.0 | fixed (no gradient path) |
| $b_w$ | 1.0 | fixed; swept in the gate ablation |

### 8.4 Modulation, failure, planning

| Parameter | Default | Status |
|---|---|---|
| $b_a$ | 0.5 | learned |
| $b_l$ | 0.5 | **swept** |
| $b_r$ | 1.0 | fixed |
| $g_H$ | 0.5 | fixed |
| $c_1, c_2, c_3$ | 1, 1, 2 | learned (through attention) |
| $\tau_{\text{fail}}$, $u_{\text{thresh}}$, refractory | 200, 3, 100 | fixed |
| $K$, chain length, chains | 4, 8, 16 | fixed |
| planning warmup, replan threshold | from curves; 95th percentile surprise | fixed |
| $T_{\text{freeze}}$ (perception) | 200k steps | fixed |
| $T_{\text{trunc}}$ | 32 | open |

---

## 9. Experiment designs

### 9.1 H1: pressure sweep

1. **Arms:** pressure at 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 times the native drain of food, drink and energy (below 1.0 via negative basal cost).
2. **ω fixed** at $\omega_0$ in every arm.
3. **Cross-evaluation.** Every 125k steps, each arm's checkpoint runs on fresh worlds under **all six** pressure conditions: ω fixed, no subsidy, organism observation. The outcome for cell (training pressure $T$, evaluation pressure $E$) is the area under that evaluation curve. Training-time score is reported but is not the H1 metric.
4. **Yoked-lifespan control.** For each pressure arm there is a native-pressure arm whose training episodes are cut at lifespans resampled from the pressure arm's lifespans **in the same 25k-step training window**. The pressure arm runs first; the yoked arm reads its lifespan log. Cut episodes get no death value. If the yoked arm matches the pressure arm, the effect was lifespan, not pressure.
5. **Tuning.** Return normalization in all arms, plus a 3-value learning-rate sweep per arm on separate tuning seeds. Report results with shared and with per-arm tuning.
6. **Support for H1 needs both:**
   - (a) **U in every column.** For each evaluation pressure $E$, run Simonsohn's two-lines test over training pressure (breakpoint chosen by the procedure in Simonsohn, 2018). Both slopes must be significant at α = 0.05 with opposite signs, rising then falling. All six columns must pass. This is an intersection-union test, so no multiplicity correction applies.
   - (b) **The peak does not follow the evaluation condition.** For each column, take the peak training pressure $T^*(E)$ (the two-lines breakpoint). Regress $\log_2 T^*(E)$ on $\log_2 E$. The 90% bootstrap CI of the slope (resampling seeds) must lie inside ±δ_peak (a TOST equivalence test at α = 0.05). A slope near 1 is the home-advantage pattern. δ_peak is filled in Section 2.3 before the run.

**Stage 2A (cheapest check and pilot):** two pressure levels, each with ω fixed and with ω(λ), 10 seeds each. Cross-evaluate both levels under both conditions. If the difference between levels disappears with ω fixed, the v1 effect was the payment schedule. The ω-fixed runs are the σ pilot for Section 2.4.

### 9.2 H2: modulation

Modulation on / off / fixed at the average modulated values, at **all six** pressure levels, ω fixed. That is 18 arms times the seed count. Each arm uses the cross-evaluation of Section 9.1. The peak of each modulation condition comes from the same two-lines procedure. H2's peak shift is the difference in breakpoints between on and off.

This is the largest experiment in the plan. Its cost is set by the Stage 3 measurement (Section 3.7). If the measured cost exceeds the approved budget, the reduced design is chosen then. No fallback is chosen in advance.

### 9.3 H3: stakes vs density

Dense-reward control: same reward terms and density, but health is clamped at 1 or above (no death) and pricing is off (Section 9.4 definition). Lives end only at the time limit. In Line A the price reaches decisions only through exploration temperature (ω is fixed, and there is no world model, planning or map memory). So in Line A, pricing off means a fixed temperature.

### 9.4 H7 (secondary): price beyond drive

**Pricing on and off.** In the pricing-off arm, every decision rule that reads the price reads a constant instead: the mean price from the pricing-on arm at the same pressure. These rules are exploration temperature, the thinking and chain-extension thresholds, and the memory write threshold. Body costs still drain the body. The pricing-off arm still computes π from its own value head, for analysis only.

**Outcomes the price does not set:**

- which remembered resource the agent heads for, among the nearest-read hits;
- the route it takes (path efficiency and detours);
- which achievements it pursues, with ω fixed.

Chain length, write counts and exploration temperature are excluded, because the price sets them directly.

**Test.** For each outcome, regress it on drive level $D$, price π, arm, and arm × π. Support: a significant arm × π term in the preregistered direction. A π effect inside one arm alone is not support, because any competent agent forages when it is hungry and food is far.

**Manipulation (if feasible).** Worlds with sparse vs plentiful cows and water at world creation. *(verify whether Craftax world generation can be modified without forking the library)*

The H7 row in Section 2.3 is filled before Stage 5 starts.

### 9.5 H5: map memory

- **Primary outcomes:** lifespan and score, memory on vs off. These can fail.
- **Manipulation check:** path efficiency on return-to-resource events (the agent reaches a previously seen water, cow or table cell after at least 50 steps away from it; steps taken / shortest path). An exact map almost guarantees an improvement here, so it only confirms that the memory is in use.
- Also by achievement.

### 9.6 H6: complexity

Architecture vs baseline on Craftax-Classic and full Craftax; the architecture × complexity interaction is the test.

### 9.7 H8: headline

Standard track, pixels, 1M steps, score and reward %. Milestones: beat DreamerV3's score, then Dedieu's slow-variant score, then 50.5%.

### 9.8 Other ablations

- Inventory withheld vs given.
- Gate: combined vs surprise-only vs value-only; $b_w$ sweep.
- ω(λ) vs ω fixed.
- Path integrator vs a plain counter (removal test for D1).
- Place-cell input vs none.
- v2 slot memory as a documented negative control.
- Synergy 2 × 2 × 2: map memory × pricing × modulation.

---

## 10. Build plan: two lines

```mermaid
flowchart LR
    S0[Stage 0<br/>env + unit tests] --> S1[Stage 1<br/>baseline]
    S1 --> A2A[2A: cheapest H1 check<br/>+ sigma pilot]
    A2A --> A2B[2B: H1, H3, H4]
    S1 --> B3[3: world model + planning<br/>+ cost per 1M steps]
    B3 --> B4[4: path integrator, place cells, map memory]
    A2B --> S5[Stage 5<br/>merge: H2, H5, H7]
    B4 --> S5
    S5 --> S6[Stage 6<br/>complexity, headline, router]
```

### Stage 0: environment, wrappers, unit tests

Build the organism wrapper (body, drives, price with warmup, reward, bounded habituation with repeat detection, subsidy, pressure accumulators on all three drains including negative basal cost, failure integrator, death value), the observation wrapper, and logging.

Unit tests:

- Score and reward % match the reference implementation on stored success rates.
- Native drain rates of food, drink and energy measured and recorded; the drain vector $\hat d$ computed.
- Conservation: with costs on and no food, the body drains at the specified rates; a negative basal cost slows the drain by the specified fraction; the pressure multiple scales all three variables.
- **Scripted-policy drain test:** random and fixed policies over long runs; the drain stays bounded (no runaway).
- Habituation: lifetime payment per achievement never exceeds $(1+\varepsilon)F_0$.
- Repeat detection: each rule in Section 4.4 fires on its event and not otherwise.
- Death value applied once per life, with $\gamma_{\text{loc}}$.
- Subsidy: on schedule, decaying, capped, never action-dependent.
- Failure integrator: isolated events never spike, clustered events do, refractory holds.
- Price: the one-unit difference equals $V(b) - V(b - e_k/9)$ on a planted value function; forward difference at zero; ζ never decreases.
- **Map memory (on planted maps, before any training):**
  - a written cell reads back its content; a never-seen cell reads UNKNOWN;
  - lakeshore: adjacent water and grass cells are both stored and read back exactly;
  - two lakes: the nearest read returns a cell in the nearer lake, and switches when the agent moves near the other lake;
  - seam: a target 40 cells to the right gives offset +40, never −24; for every start and target in a 64 × 64 world, the unwrapped offset equals the true offset;
  - a cow that moved: the read returns its last-seen cell and age;
  - path integration: scripted walks with blocked moves; the integrated cell equals the true cell at every step (symbolic track).

  A numpy prototype of the first four memory tests passes on planted data (checks §E). The JAX version must pass the same tests.
- By-construction unit tests: writes, chain length and exploration temperature fall as the price rises.

### Stage 1: baseline (standard track)

CNN + GRU, PPO, standard reward, tuned as hard as later models. Record score and reward % at 1M and the cost per 1M steps.

### Line A (pressure)

- **2A:** the cheapest check and the σ pilot (Section 9.1). Fill the seed counts in Section 2.3 from Section 2.4.
- **2B:** full H1 design, H3 control, H4 childhood sweep. No new architecture: the Stage 1 network plus the organism wrappers.

### Line B (structure, standard track first)

- **3:** world model with $h$, contrastive training, planning with warmup. Tests: rollout accuracy over 8 steps; planning switches on only after warmup; improvement over Stage 1 at matched steps. **Measure GPU-hours per 1M steps.** Price Stage 5 from this number before it starts.
- **4:** path integrator, place cells, map memory. Tests: integrated cell vs true cell (from game state, diagnostics only); **key error rate** (fraction of writes at the wrong cell); loop closure; memory-off hurts predictions at revisited cells; lifespan and score with memory on vs off; path efficiency on returns.

### Stage 5: merge

Organism wrappers + structure + modulation + learned price. H2, H5, H7. Starts only after the Stage 3 cost is priced and approved.

### Stage 6: extensions

Full Craftax (H4 complexity arm, H6); pixels headline (H8); router with day-phase mapping; later, a second agent.

---

## 11. Instrumentation

Per step (sampled) or per life:

- Body, $D$, $\pi$ per variable, λ, ζ, price SNR, value error, valence, arousal.
- Reward components.
- Achievements: first unlocks, detected repeats, payments.
- Lifespan, cause of death, subsidy delivered, pressure multiple, sleep steps.
- Failure integrator: $u$, spikes.
- Planning: chain lengths, replans, warmup state.
- World model: error per loop and per rollout step.
- Path integrator: integrated vs true cell; key error rate; loop-closure error.
- Memory: cells written, writes per step, reads by content with hits and misses, $\alpha$ and $b_w$ settings.
- Replay count per life (Stage 5).
- Attention entropy.
- Cross-evaluation matrices (H1, H2).
- Plasticity: learning speed on fresh worlds early vs late.
- Behavior vs $D$ and $\pi$, both arms (H7).
- GPU-hours per 1M steps per stage.

---

## 12. Issues register

| # | Issue | Severity | Mitigation | Status |
|---|---|---|---|---|
| 1 | Survival alone may not produce achievements | critical | two objectives, achievement reward | designed |
| 2 | Comparability; metric confusion | critical | two tracks; score and reward % both reported; H8 on score | fixed in v2 |
| 3 | H1 confounds (pay schedule, lifespan, tuning, native floor) | critical | Section 9.1 | fixed in v2 |
| 4 | H1 home advantage from native-pressure evaluation | critical | 6 × 6 cross-evaluation; peak-location slope | **fixed in v3** |
| 5 | Memory could not store a map (v1); v2 slots merged, blended and averaged | critical | cell-keyed table, nearest reads | **fixed in v3** |
| 6 | Torus seam pointed the wrong way | critical | period 128, unwrapped offsets | **fixed in v3** |
| 7 | Pressure did not reach the price of thinking or memory | critical | all drains scaled; costs on the drain vector | **fixed in v3** |
| 8 | Price indistinguishable from drive | critical | learned shadow price; $\gamma_{\text{loc}} = 0.99$; one-unit difference | fixed in v3 |
| 9 | Planning with an immature world model | critical | warmup | designed |
| 10 | On-screen inventory as scratchpad | critical | removed from view | designed |
| 11 | Thinking collapse under pricing | critical | minimum 1 step; childhood | designed |
| 12 | Price is noisy, more so at the longer horizon | serious | prior blend; ζ on price SNR; log value error | designed |
| 13 | Path-integration errors write to the wrong cell | serious | discrete displacement; loop-closure loss; key error rate measured in Stage 4 | new |
| 14 | Stage 5 compute may exceed budget (H2 alone is 18 arms) | serious | Stage 3 cost measured and priced first | new |
| 15 | Too many parameters | serious | Section 8 register | ongoing |
| 16 | Pressure effect could be density only | serious | H3 control | designed |
| 17 | Self-reinforcing loops | serious | α baseline, bottom-up attention; monitor | designed |
| 18 | Rollout drift | serious | uncertainty discount, block teacher forcing, replanning | designed |
| 19 | Parallel envs as hidden population | serious | disclose | designed |
| 20 | H8 far above published results | serious | milestones | designed |
| 21 | H7 may end up circular | serious | secondary; interaction test on outputs the price does not set | fixed in v3 |
| 22 | Energy scaling changes sleep and consolidation across arms | manageable | log sleep steps and replay count per arm | new |
| 23 | Valence is zero on most steps | manageable | Open decision 8 | new |
| 24 | Gate scalars have no gradient path on the symbolic track | manageable | fixed; $b_w$ swept | new |
| 25 | H7 manipulation may need world-generation changes | manageable | the interaction test works without it | designed |
| 26 | Farming | manageable | bounded habituation | fixed in v2 |
| 27 | Leniency exploit | manageable | ablation only; $u$ hidden | designed |
| 28 | Learning-cost runaway | manageable | constant cost; scripted test | fixed in v2 |
| 29 | Credit assignment through nested loops | manageable | truncation; staged build | designed |
| 30 | Loss of plasticity | watch | logged | watch |
| 31 | Blocked movement vs path integration | manageable | velocity from view shift | designed |

---

## 13. Prior work and lessons

| Work | Lesson | What we do |
|---|---|---|
| Yoshida et al. 2024; Horibe et al. 2024 | homeostatic agents develop implicit, uninspectable world models; drive-reduction reward behaves like shaping | explicit structure; negative drive level + death value |
| Dedieu et al. 2025 | fixed tokenizer targets; imagination only after the model is good; block teacher forcing; strong baseline first; the world-model agent is expensive | codebook fixed once created; warmup; BTF; Stage 1; compute measured before Stage 5 |
| Stanić et al. 2022 | on-screen inventory used as memory; tuned PPO beat DreamerV2 | remove inventory; tune baseline |
| Active inference; dark-room problem | surprise minimizers can hide; small tasks only | RL implementation; basal cost |
| Neural Map (Parisotto and Salakhutdinov) | a spatially structured 2D memory lets an RL agent keep information over long time lags | map memory keyed by cell |
| TEM (Whittington et al. 2020); modern Hopfield networks (Ramsauer et al. 2020) | conjunctive memory with softmax retrieval | v2 tried this for a map; softmax averaged across matches and failed review. v3 uses exact keys and nearest reads |
| Schlag et al. 2021 | linear fast weights = linear attention; saturate | v1's failure |
| Schaeffer, Khona & Fiete 2022 | grid-like emergence is weak evidence | test predictions; removal test for every part |
| ACT, PonderNet | priced halting collapses | minimum thinking; childhood |
| Option learning | options degenerate | options deferred |
| Dohare et al. 2024 | loss of plasticity | log it |
| HRM vs TRM | biological parts failed ablation | removal test for every part, including the path integrator vs a counter |
| Gopnik 2020 | provisioned childhood solves explore/exploit | H4 |
| Doya 2002; Aston-Jones & Cohen 2005; McGaugh 2004 | neuromodulators as meta-parameters; arousal strengthens memory | modulation |
| Simonsohn 2018 | quadratic fits find U shapes that are not there | two-lines test |

---

## 14. Decisions

**Decided in v3 (signed off 27 Sep 2026):** path integrator with period 128; map memory keyed by cell, after Neural Map; $\gamma_{\text{loc}} = 0.99$ with death value −400; H7 secondary.

**Also in v3:** 6 × 6 cross-evaluation for H1; pressure on all three drains; costs on the drain vector; price as a one-unit difference with an SNR ramp; horizon-unit discount modulation; ω fixed in pressure comparisons; σ pilot and simulated power; H2 at six levels; compute measured before Stage 5.

**Still decided from v2:** H8 is Crafter score ≥ 50.5%; learned shadow price with warmup; bounded habituation; constant learning cost; two build lines.

**Still decided from v1:** Crafter via Craftax-Classic, local view; two tracks; negative drive level reward with death value; provisioned childhood; one position mapping; PFC merged into world model; chain planning with surprise replanning; implicit soft attention; modulation; no population search or culture; plasticity logged only.

**Reversed (do not reintroduce):** torus period 64; place-code similarity as the memory key; softmax averaging for content reads; learned CNN tokens as memory content on the symbolic track; hippocampal-indexing framing for the map memory; native-pressure-only evaluation for H1; pressure on food and drink only; $\gamma_{\text{loc}} = 0.9$; autodiff price; $g_\gamma$ discount rule; everything reversed in v2 (per-axis Fourier read-out, linear fast-weight memory, drive-gradient price, "score 65%" target, unbounded habituation, arousal-scaled learning cost, learned SGD-rate boost) and in v1 (CompressARC design, static partition, separate PFC, multiple tori, memory reset per game, gaze as action, drive-reduction reward).

## 15. Open decisions

1. Sampled chains (default) or tree search.
2. $T_{\text{trunc}}$ (start 32).
3. Achievements also restore a little food/drink, or reward only.
4. Inventory withheld (default) or given.
5. Symbolic vs pixels for the organism track long term.
6. Pretraining environments for Stage 6 (not Crafter-derived).
7. Whether H7's manipulation needs a Craftax fork.
8. Valence smoothing. Valence is zero on about 7 of 8 awake steps, so the discount and the failure integrator respond only on the steps when a body unit changes. Keep it raw, or use an exponential moving average.
9. Reduced H2 design, only if the Stage 3 cost measurement exceeds the approved budget.

## 16. Parked

Router and day-phase mapping (Stage 6); second agent; options; naturalness in animals and networks; cultural inheritance; text actions; cross-context assimilation.

---

## 17. Code layout and core functions

```
organism/
  envs/craftax_wrappers.py   # body, costs on the drain vector incl. negative basal, subsidy, habituation, repeat detection, death value
  envs/failure.py
  body/drive.py              # D, price (one-unit difference, prior, zeta), reward, kappa
  body/modulation.py         # valence, arousal, horizon-unit discount
  models/perception.py
  models/path_integrator.py  # velocity encoder (5 classes), relative cell, phase
  models/place.py            # von Mises place code, period 128
  models/map_memory.py       # cell-keyed table, gated writes, exact and nearest reads
  models/world_model.py
  models/priority.py
  models/heads.py            # values, policy
  planning/chains.py
  train/ppo.py  train/dyna.py  train/consolidation.py
  eval/crafter_metrics.py    # score and reward %
  eval/cross_eval.py         # 6 x 6 H1 and H2 evaluation
  eval/diagnostics.py        # path integration, key error rate, memory checks, return-to-resource
  experiments/yoked.py       # yoked-lifespan control, by training window
  experiments/two_lines.py   # U-shape test and peak-location slope
  experiments/power_sim.py   # simulated power for the two-lines test
  tests/
```

```python
import jax, jax.numpy as jnp

UNIT = 1.0 / 9.0      # one Crafter body unit, normalized
PERIOD = 128          # path-integrator period in cells
UNKNOWN = -1

def drive(b, b_star, w, p=2.0):
    return jnp.sum(w * (b_star - b) ** p)

def price(value_fn, params, h, pos, b, b_star, w, p, gamma_loc, zeta):
    # value of one unit per body variable: spend one unit (backward), or gain one at zero (forward)
    down = b >= UNIT - 1e-6
    E = jnp.diag(jnp.where(down, -UNIT, UNIT))                      # (4, 4)
    V0 = value_fn(params, h, pos, b)
    V1 = jax.vmap(lambda e: value_fn(params, h, pos, b + e))(E)
    dV = jnp.where(down, V0 - V1, V1 - V0)
    D0 = drive(b, b_star, w, p)
    D1 = jax.vmap(lambda e: drive(b + e, b_star, w, p))(E)
    pi0 = jnp.where(down, D1 - D0, D0 - D1) / (1.0 - gamma_loc)     # myopic prior, same units
    pi = (1.0 - zeta) * pi0 + zeta * jax.lax.stop_gradient(dV)
    return jnp.maximum(pi, 0.0)

def zeta_update(zeta, snr, lo=1.0, hi=3.0):
    return jnp.maximum(zeta, jnp.clip((snr - lo) / (hi - lo), 0.0, 1.0))   # never decreases

def discount(gamma0, valence, g_H=0.5):
    # the horizon 1/(1-gamma) shrinks by (1 + g_H * relu(-valence)), whatever gamma0 is
    return 1.0 - (1.0 - gamma0) * (1.0 + g_H * jax.nn.relu(-valence))

def achievement_pay(n, F0=1.0, eps=0.2, rho=0.7):
    # n = number of previous occurrences of this achievement in this life
    return jnp.where(n == 0, F0, F0 * eps * (1 - rho) * rho ** (n - 1))

def integrate(cell, delta):
    # cell: (2,) int relative position; delta: (2,) int in {-1, 0, 1}, argmax of the velocity encoder
    return cell + delta              # |cell| <= 63 in one life, so it never wraps at PERIOD = 128

def table_index(cell):
    return jnp.mod(cell, PERIOD)     # collision-free within one life

def place_code(cell, centers, kappa=104.0):
    # centers: (1024, 2) cells on a 32 x 32 grid, 4-cell spacing
    th = 2 * jnp.pi * cell / PERIOD
    mu = 2 * jnp.pi * centers / PERIOD
    a = kappa * (jnp.cos(th[0] - mu[:, 0]) + jnp.cos(th[1] - mu[:, 1]) - 2.0)
    v = jnp.exp(a)
    return v / (jnp.linalg.norm(v) + 1e-8)

def map_init():
    full = lambda v: jnp.full((PERIOD, PERIOD), v, jnp.int32)
    return dict(block=full(UNKNOWN), mob=full(UNKNOWN), t_seen=full(-1))

def write_mask(m, u, pi, c_write, b_w):
    # arousal lowers the write threshold; c_write is a cost vector over body variables
    return m * (1.0 + b_w * u) > jnp.dot(pi, c_write)

def map_write(mem, cells, blocks, mobs, t, do_write):
    # cells: (k, 2) relative cells of the candidate view cells; do_write: (k,) bool
    i, j = table_index(cells).T
    keep = lambda tbl, new: tbl.at[i, j].set(jnp.where(do_write, new, tbl[i, j]))
    return dict(block=keep(mem["block"], blocks), mob=keep(mem["mob"], mobs),
                t_seen=keep(mem["t_seen"], jnp.full_like(blocks, t)))

def read_by_place(mem, cell):
    i, j = table_index(cell)
    return mem["block"][i, j], mem["mob"][i, j], mem["t_seen"][i, j]   # UNKNOWN if never seen

def read_nearest(table, here, target_id, k_r=3):
    # nearest cells holding target_id, Manhattan distance in unwrapped relative coordinates
    ii, jj = jnp.meshgrid(jnp.arange(PERIOD), jnp.arange(PERIOD), indexing="ij")
    rel = jnp.stack([ii, jj], -1)
    rel = jnp.where(rel >= PERIOD // 2, rel - PERIOD, rel)             # unwrap to [-64, 63]
    dist = jnp.abs(rel - here).sum(-1)
    dist = jnp.where(table == target_id, dist, jnp.iinfo(jnp.int32).max)
    neg, flat = jax.lax.top_k(-dist.ravel(), k_r)
    return rel.reshape(-1, 2)[flat] - here, -neg                        # offsets; INT_MAX = no hit

def gate(attn, surprise, dV, alpha, beta):
    return attn * surprise * (alpha + beta * jnp.abs(dV))

def modulation(D_prev, D_now, lam, surprise, spike, c):
    valence = D_prev - D_now
    arousal = jax.nn.sigmoid(c[0] * lam + c[1] * surprise + c[2] * spike)
    return valence, arousal
```

These are sketches. The numpy prototype in checks/review_checks.py §E runs the memory tests on planted maps; the JAX code must pass the same tests in Stage 0.

---

## 18. References

- Aston-Jones, G. & Cohen, J. D. (2005). Adaptive gain and the locus coeruleus-norepinephrine system.
- Dedieu, A., Ortiz, J., et al. (2025). Improving Transformer World Models for Data-Efficient RL. ICML. arXiv:2502.01591.
- Dohare, S., et al. (2024). Loss of plasticity in deep continual learning. Nature.
- Doya, K. (2002). Metalearning and neuromodulation. Neural Networks.
- Gopnik, A. (2020). Childhood as a solution to explore-exploit tensions. Phil. Trans. R. Soc. B.
- Hafner, D. (2021). Benchmarking the Spectrum of Agent Capabilities (Crafter). arXiv:2109.06780.
- Hafner, D., et al. (2023). Mastering Diverse Domains through World Models (DreamerV3).
- Horibe, K., et al. (2024). Emergence of Implicit World Models from Mortal Agents. NeurIPS workshop.
- Keramati, M. & Gutkin, B. (2014). Homeostatic reinforcement learning. eLife.
- Matthews, M., et al. (2024). Craftax. ICML. arXiv:2402.16801.
- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences.
- Parisotto, E. & Salakhutdinov, R. Neural Map: Structured Memory for Deep Reinforcement Learning. arXiv:1702.08360.
- Ramsauer, H., et al. (2020). Hopfield Networks is All You Need.
- Schaeffer, R., Khona, M. & Fiete, I. (2022). No free lunch from deep learning in neuroscience.
- Schlag, I., Irie, K. & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers.
- Simonsohn, U. (2018). Two lines: A valid alternative to the invalid testing of U-shaped relationships with quadratic regressions.
- Stanić, A., et al. (2022). Learning to generalize with object-centric agents in the open world survival game Crafter.
- Teyler, T. J. & DiScenna, P. (1986). The hippocampal memory indexing theory. Behavioral Neuroscience. (Cited for the dropped framing, Section 5.6.)
- Whittington, J. C. R., et al. (2020). The Tolman-Eichenbaum Machine. Cell.
- Yoshida, N., Daikoku, T., Nagai, Y. & Kuniyoshi, Y. (2024). Emergence of integrated behaviors through direct optimization for homeostasis. Neural Networks.

# Organism: a homeostatic world-model agent for Crafter

**Design spec, v2 (27 Sep 2026).** This replaces v1. It fixes the problems found in the v1 review: the wrong benchmark metric, confounds built into the pressure experiment, a fast memory that could not store a map, hypotheses that held by construction, and five internal contradictions. Section 0 lists every change.

Items marked *(verify)* are facts about Crafter or Craftax, or numbers from papers, that must be checked against the source before code or claims depend on them.

---

## 0. Changes from v1

| # | v1 | v2 | Why |
|---|---|---|---|
| 1 | H8 target: "Crafter score 65%" | **Crafter score ≥ 50.5%** (human score); reward % reported alongside | v1 mixed two metrics. 65.0% is the human *reward* %, not the *score* |
| 2 | Pressure sweep with price-weighted achievement pay, one PPO tuning, sweep starting at native pressure | ω fixed during the sweep; all arms evaluated under one common condition; pressure levels below native; yoked-lifespan control; per-arm tuning check; two-lines test for the U | v1's design produced a falling curve even with no change in learning speed |
| 3 | Fast memory: 128 x 16 weight matrix read linearly from per-axis Fourier features | **Slot memory of conjunctive patterns** [place code; content], place-cell layer on the torus, **softmax (modern Hopfield) read in both directions**, match strength as an occupancy signal | v1 memory was additive in x and y, could not localize a cell, had no "nothing stored" signal, only mapped position to content, and was capped at rank 16 |
| 4 | Price = norm of drive gradient (with defaults, exactly 2√D) | **Price = marginal value of each body variable under the learned value function**, π = ∂V/∂b, with a warmup from the drive gradient | v1 price could not be told apart from hunger level |
| 5 | H7 included "fewer writes / shorter chains under pressure" | Those become unit tests. H7 keeps only claims not wired in: price vs drive dissociation, and achievement-seeking against the no-pricing arm | They held by construction |
| 6 | Perception "pretrained then frozen" and "no pretraining" in the same stages | Perception trains inside the 1M budget and freezes at a set step; all steps counted | Contradiction |
| 7 | Death value used γ = 0.99, local head γ = 0.9 | Death value uses the local head's own discount | Death was 10x worse than the stated worst state |
| 8 | Habituation paid F0ρⁿ per repeat (lifetime total 3.33 F0) | First unlock pays F0; all repeats together pay at most 0.2 F0; wrapper detects repeats from state changes | v1 made farming *more* profitable than standard Crafter |
| 9 | SGD learning-rate boost b_l "learned" | Fixed and swept | No gradient path to it |
| 10 | Learning cost scaled with arousal | Constant per step; scripted-policy test for runaway drain | Positive feedback loop with no gate |
| 11 | Structure stages waited for H1 | Two parallel lines: pressure (A) and structure (B), merging at Stage 5 | A failed H1 says nothing about the structure |
| 12 | Falsification table for H1-H4, 5 seeds by default | Table for every hypothesis; seed count from a power analysis on Stage 1 variance | Coverage and noise |

---

## 1. Summary

We are building an agent treated as an organism. It goes through a provisioned childhood where food is supplied, then lives under full survival pressure until it dies. Everything it does costs the resources its body runs on, and the marginal value of those resources, learned from its own value function, sets the price of acting, thinking, remembering and exploring.

The central claim: **sample efficiency is a function of survival pressure and emotion.** Moderate background pressure gives a dense learning signal and forces prioritization; emotional state (valence and arousal computed from the body) retunes how the agent learns. The prediction is an inverted U in pressure, with emotional modulation moving the peak.

On top sits structure borrowed from the hippocampal-entorhinal system: a torus that path-integrates the agent's own position in a world larger than its view, a layer of place cells on that torus, and a fast memory that binds places to what was seen there and can be queried both ways ("what is here?" and "where was the water?"). A world model with a persistent prefrontal-style state plans by predicting chains of future states.

Testbed: Crafter via Craftax-Classic. Stretch goal on the standard benchmark: a **Crafter score of at least 50.5%** (the human score) at 1M steps.

---

## 2. Thesis and hypotheses

### 2.1 The claim

An organism under constant, moderate survival pressure, whose internal state modulates how it learns, learns from fewer samples than the same learner without that pressure or modulation.

Mechanisms:

1. **Pressure is a dense signal.** Reward tied to the body carries information every step.
2. **Pressure prioritizes.** A learned price decides what is worth attending to, remembering and thinking about.
3. **Emotion sets the meta-parameters** (Doya, 2002): valence and arousal adjust memory strength, exploration, time horizon and attention.

### 2.2 Hypotheses

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Learning speed is an inverted-U function of background pressure. | Pressure sweep including levels below native; ω fixed; common evaluation; yoked-lifespan control; two-lines test (Section 9.1) |
| H2 | Emotional modulation raises the curve and moves its peak to higher pressure, and beats the same meta-parameters fixed at their average modulated values. | Modulation on / off / fixed-at-average across the sweep |
| H3 | Survival stakes matter beyond reward density. | Dense-reward control: same reward density, no death, no pricing |
| H4 | A provisioned childhood improves adult sample efficiency, and the best childhood length is longer in more complex worlds. | Childhood on/off; weaning sweep on Craftax-Classic and full Craftax |
| H5 | The map and memory improve organism-track performance, with gains concentrated on returns to remembered resources. | Add/remove; analyze by achievement and by return-to-resource events |
| H6 | The architecture's advantage over the baseline grows with environment complexity. | Same comparison on Classic and full Craftax |
| H7 | Behavior tracks the learned price beyond the drive level: at matched hunger, the agent behaves differently when food is scarce vs plentiful, and achievement-seeking under pressure falls more with pricing than without. | Dissociation analysis; comparison against the no-pricing arm (Section 9.4) |
| H8 | Stretch: standard-track Crafter score ≥ 50.5% at 1M steps. | Standard protocol, pixels |

**Moved to unit tests (hold by construction):** fewer memory writes under high price; shorter chains under high price; less achievement pay under high price when ω(λ) is on.

### 2.3 Falsification (fill in before running each experiment; do not edit afterwards)

| ID | Minimum effect that counts as support | Seeds per arm (from power analysis) | Test | Filled in on |
|---|---|---|---|---|
| H1 | | | two-lines test, both slopes significant with opposite signs | |
| H2 | | | | |
| H3 | | | | |
| H4 | | | | |
| H5 | | | | |
| H6 | | | interaction term, architecture x complexity | |
| H7 | | | | |
| H8 | score ≥ 50.5% | | one-sided test against 50.5 | |

**Seeds:** after Stage 1, compute the standard deviation σ of the Stage 1 score across runs. For a preregistered effect δ, seeds per arm $n = 2(z_{1-\alpha/2} + z_{1-\beta})^2\sigma^2/\delta^2$ with α = 0.05, power 0.8. Minimum 5.

---

## 3. Environment and protocol

### 3.1 Crafter facts the code depends on

- Top-down 2D survival game, procedurally generated 64 x 64 world, local view around the player. *(verify view size in Craftax-Classic)*
- 17 discrete actions. *(verify list and order)*
- 22 achievements.
- Body: health, food, drink, energy. Food, drink and energy fall over time; sleep restores energy; health falls when any of the others is at zero and regenerates otherwise. *(verify ranges and rules in Craftax state)*
- Day/night cycle.
- Episode ends at health zero or the time limit. *(verify default length)*
- Craftax stores achievements as booleans (first unlock only). Repeats must be detected by the wrapper (Section 4.4).

### 3.2 Metrics (corrected)

Two metrics are in use in the literature. Report both.

- **Crafter score:** geometric mean of per-achievement success rates,
  $$S = \exp\Big(\tfrac{1}{N}\sum_{i=1}^{N}\ln(1+s_i)\Big) - 1, \qquad s_i \in [0,100]$$
- **Reward %:** arithmetic mean of success rates (equivalently achievements unlocked per episode / 22).

Success rates pool **all training episodes up to 1M steps**, so both metrics measure the whole learning curve, not the final policy. A slow start costs permanently. *(verify both formulas against the reference implementation)*

Reference points at 1M steps *(verify each against the papers)*:

| | Crafter score | Reward % |
|---|---|---|
| Human experts | 50.5 ± 6.8 | 65.0 |
| DreamerV3 | 14.5 | 53.2 |
| Dedieu et al. 2025, best | 31.77 ± 1.43 | 67.42 (69.66 ± 1.20 for the slow variant in a later version) |

H8's target, score ≥ 50.5%, is well above the best published score. Intermediate milestones: beat DreamerV3's score, then beat Dedieu's score.

### 3.3 Library

Craftax (JAX). Craftax-Classic reproduces Crafter and runs about 250x faster than the original. Environment names *(verify)*: `Craftax-Classic-Symbolic-v1` (development), `Craftax-Classic-Pixels-v1` (headline), `Craftax-Symbolic-v1` (complexity test).

### 3.4 Two tracks

| | Standard track | Organism track |
|---|---|---|
| Purpose | Comparable benchmark numbers | The scientific claims |
| Game | Unmodified | Wrapped (Section 4) |
| Observation | Pixels for the headline; symbolic during development | Symbolic first; inventory and body stats removed from the view |
| Reward | Standard Crafter reward (homeostatic terms may be added in training) | Homeostatic reward (Section 4) |
| Childhood provisioning | Only as a disclosed training curriculum; scored episodes unmodified | Yes |
| Metabolic costs | No | Yes |
| Metrics | Score and reward % at 1M steps | Lifespan, common-condition evaluation curves, score, behavior |

### 3.5 Budget and pretraining

- All environment steps count toward 1M, including those used to train perception (Section 5.3).
- No pretraining in Stages 0-5. Any later pretraining is disclosed and must not be Crafter or built from knowledge of Crafter's achievement structure.

### 3.6 Parallel environments

Parallel environments share slow weights, which makes them a population in disguise. They are allowed for engineering reasons; every step in every environment counts toward the budget; each environment has its own body, fast memory and life. Report the number of parallel environments and do not describe results as "one organism" without this caveat.

---

## 4. Body, reward and the price

### 4.1 Drives

Body $b = (\text{health}, \text{food}, \text{drink}, \text{energy})$, normalized to $[0,1]$, setpoints $b^*_k$ (maximum by default):

$$D(b) = \sum_k w_k\,(b^*_k - b_k)^p, \qquad p = 2,\ w_k = 1 \text{ (defaults)}$$

$D_{\max} = \sum_k w_k (b^*_k)^p = 4$ with the defaults.

### 4.2 The price (changed)

The price is the marginal value of each body variable under the learned local value function, a vector with one entry per variable:

$$\pi_t = \frac{\partial V_{\text{loc}}(h_t, \text{pos}_t, b_t)}{\partial b}\bigg|_{b_t}, \qquad \pi_t \ge 0 \text{ (clipped)}$$

This is a shadow price in the economic sense: the derivative of the value of the situation with respect to a resource. Unlike the drive gradient, it is forward-looking. At the same hunger level, food is worth more when none is nearby. Gradients are stopped through $\pi$; it is a decision input, not a training path.

**Price of an activity.** Each activity $a$ drains a cost vector $c_a$ (how much of each body variable it uses). Its price is $\pi_t \cdot c_a$. Thinking and memory writes drain energy; basal cost drains food and drink.

**Scalar price** where a single number is needed (exploration, ω, κ): $\lambda_t = \|\pi_t\|_1$.

**Warmup.** Early in training the value function is meaningless, so blend from the drive gradient:

$$\pi_t = (1-\zeta)\,\pi^0_t + \zeta\,\frac{\partial V_{\text{loc}}}{\partial b}, \qquad \pi^0_{t,k} = p\,w_k\,(b^*_k - b_{t,k})^{p-1}$$

$\zeta$ ramps from 0 to 1 once the local value loss falls below a threshold (set from Stage 1 curves). Log $\zeta$ and report when it reached 1.

### 4.3 Reward

$$r_t = -D(b_t) + \omega(\lambda_t)\,r^{\text{glob}}_t + \kappa(\lambda_t)\,I_t$$

- Local survival term: negative drive level (not drive change, which behaves like shaping and barely penalizes death).
- $\omega(\lambda) = \omega_0/(1 + \lambda/\lambda_{\text{ref}})$. **During the H1 sweep, ω is held fixed at $\omega_0$** (Section 9.1).
- $I_t$: learning progress, the drop in world-model prediction error over a recent window. $\kappa$ has the same form as ω.

**Death value (fixed):** computed with the discount of the head that bootstraps from it:

$$V_{\text{loc}}(\text{dead}) = -\frac{D_{\max}}{1-\gamma_{\text{loc}}} = -40 \text{ with } \gamma_{\text{loc}} = 0.9, \qquad V_{\text{glob}}(\text{dead}) = 0$$

### 4.4 Achievement reward with bounded habituation (fixed)

For achievement $k$ occurring for the $n$-th time in this life ($n = 0$ is the first):

$$r^{\text{glob}} = \begin{cases} F_0 & n = 0 \\ F_0\,\varepsilon\,(1-\rho)\,\rho^{\,n-1} & n \ge 1 \end{cases}$$

The repeats sum to at most $\varepsilon F_0$. With $\varepsilon = 0.2$, a life's total for any achievement is at most $1.2F_0$. The first unlock pays exactly what standard Crafter pays, so repeating is never more profitable than doing something new.

**Repeat detection.** Craftax only records first unlocks, so the wrapper infers each event from state changes. Every rule gets a unit test *(verify each against Craftax state)*:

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

Food and drink topped up unconditionally every $N_{\text{sub}}$ steps, fading as $s_t = s_0 e^{-t/T_{\text{wean}}}$. Never conditional on behavior; weaning gradual; $T_{\text{wean}}$ is swept (H4). Implemented with continuous accumulators that add whole units when they cross 1, capped at the maximum.

### 4.6 Metabolic costs (organism track)

| Cost | Charged | Drains |
|---|---|---|
| $c_{\text{basal}}$ | every step; **can be negative** (see below) | food, drink |
| $c_{\text{think}}$ | per imagined step and per world-model loop | energy |
| $c_{\text{write}}$ | per memory write | energy |
| $c_{\text{slot}}$ | per new memory slot | energy |
| $c_{\text{learn}}$ | **constant** per step (no longer scaled by arousal) | energy |

**Below native pressure.** Crafter already drains food, drink and energy. A negative $c_{\text{basal}}$ adds back a fraction of the native drain, so the sweep can go below the game's own pressure. Measure the native drain rates in Stage 0 and express all pressure levels as multiples of them.

Implementation: continuous per-variable accumulators; whole units are subtracted from (or added to) the game state when an accumulator crosses 1.

### 4.7 Failure integrator

Leaky integrate-and-fire over failure events:

$$u_{t+1} = u_t\,e^{-1/\tau_{\text{fail}}} + f_t, \qquad \text{spike if } u \ge u_{\text{thresh}} \text{ and not refractory}$$

$f_t = 1$ when health drops, plus 1 when valence falls below a threshold. A spike forces replanning and briefly raises exploration temperature. Cost leniency after spikes is an ablation only. The agent does not see $u$.

### 4.8 Life structure

One world is one life. Childhood (provisioned) → adulthood (full pressure) → death (terminal value, slow-weight update, fast memory lost) → next life in a new world.

---

## 5. Architecture

### 5.1 Diagram

```mermaid
flowchart TB
    V[Local view<br/>no inventory] --> P[Perception]
    B[Body stats] --> M[Modulation<br/>valence, arousal]
    A[Last action + view shift] --> T[Torus<br/>own position]
    T --> PC[Place-cell layer]
    subgraph WM[World model, looped K times]
        TEM[TEM attention] <--> H[PFC state h]
    end
    P --> TEM
    M --> H
    PC --> MEM[Slot memory<br/>place + content]
    P --> MEM
    MEM <--> TEM
    TEM --> PM[Priority map]
    H --> VAL[Values<br/>local + global]
    VAL --> PR[Price π = ∂V/∂b]
    PR --> PL[Planning<br/>chains, replan]
    VAL --> PL
    PL --> ACT[Action, 1 of 17]
    ACT --> A
    PM -. gain, what to store .-> MEM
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
| Velocity encoder | last action, view shift | displacement | MLP | SGD |
| Torus | displacement | $\theta \in T^2$ | fixed rotation dynamics | fixed |
| Place-cell layer | $\theta$ | place code $p(\theta)$, dim 256 | 16 x 16 von Mises bumps | fixed |
| Slot memory | place codes and cell tokens of attended cells | reads by place or by content, with match strength | up to 1024 slots per life | local writes (5.6) |
| World model block | cell tokens, place token, memory read tokens, $h$, body, action | next-state predictions, updated $h$ | 1 transformer block, dim 256, 4 heads, looped $K=4$ | SGD |
| PFC state $h$ | world-model output | $h_t$, dim 256 | gated recurrent unit | SGD |
| Priority map | cell tokens, $h$, uncertainty, raw view change | weights over cells | small MLP | SGD + auxiliary target |
| Value heads | $h$, place code, body | $V_{\text{loc}}$, $V_{\text{glob}}$ | MLP | TD |
| Price | $V_{\text{loc}}$, body | $\pi_t$ | autodiff w.r.t. body input | none (derived) |
| Policy | $h$, place code, body | 17 actions | MLP | PPO / planning |

### 5.3 Perception (fixed contradiction)

- Trained by SGD **inside the 1M budget**, jointly with the rest, then frozen at step $T_{\text{freeze}}$ (default 200k). Every step counts.
- Pixels: patches mapped to a codebook built online and kept fixed once an entry is created, so downstream targets never move.
- Organism track: inventory and body stats removed from the view. Body stats go through interoception. Inventory is withheld by default (ablation: give it as input). *(verify slicing for the Craftax version in use)*

### 5.4 Torus

- $\theta \in T^2$, updated by $\theta_{t+1} = \theta_t + W\,\Delta_t \pmod{2\pi}$.
- One period = 64 cells per axis, so the torus covers the 64 x 64 world exactly.
- **Velocity comes from the observed view shift, not the action alone**, because movement is often blocked.
- Router and day-phase mapping: kept as in v1 but **deferred to Stage 6**. Position is the only mapping until then.

### 5.5 Place-cell layer (new)

256 von Mises bumps on the torus, centers on a 16 x 16 grid (4-cell spacing), width about 2 cells:

$$p_j(\theta) \propto \exp\Big(\kappa_p\big[\cos(\theta_x - \mu_{j,x}) + \cos(\theta_y - \mu_{j,y}) - 2\big]\Big), \qquad \kappa_p \approx 26$$

normalized to unit length. Unlike v1's per-axis Fourier features, a bump depends on both coordinates jointly, so a single location can be picked out. Resolution is about 2-4 cells, set by spacing and width.

Position is decoded from any place code by a circular mean of the bump centers weighted by activity.

### 5.6 Slot memory with conjunctive patterns (replaces v1 fast memory)

**Why it changed.** v1 read memory linearly from per-axis features. That made every read-out a sum of a function of x and a function of y, so it could not store "water at (12, 40)"; it could not localize a cell, could not say "nothing stored here", and could only be queried by position. A linear fast-weight matrix is equivalent to linear attention; the linearity is what failed. Retrieval here is nonlinear (softmax), which is a one-step modern Hopfield network.

**What is stored.** Each slot holds a conjunctive pattern $\xi_i = [p_i;\ x_i]$: the place code of a world cell and the content token seen there, plus a priority.

**What gets written.** The agent sees a local view of cells at known offsets from itself. For the top $k$ cells by priority-map weight each step (default $k = 4$), the world position of that cell is the agent's position plus the offset, so the pattern is $[\,p(\theta_t + \text{offset}_c);\ x_c\,]$. This builds an allocentric map of the world out of egocentric views.

**Gate.** For each candidate cell $c$:

$$m_{t,c} = a_{t,c}\;S_t\;(\alpha + \beta\,|\Delta V_t|)$$

**Write rule:**

1. If an existing slot is at the same place ($\langle p_c, p_i\rangle > \tau_{\text{same}}$), update its content toward the new observation (delta-style), only if $m_{t,c} > \pi_t\cdot c_{\text{write}}$:
   $$x_i \leftarrow x_i + \eta_{\text{eff}}\,m_{t,c}\,(x_c - x_i)$$
2. Otherwise allocate a new slot, only if $m_{t,c} > \pi_t \cdot c_{\text{slot}}$.
3. If memory is full, evict the lowest-priority slot. Priorities decay by $\lambda_{\text{decay}}$ per step and are refreshed by reads and writes.

**Read by place** ("what is at this location?"):

$$w_i = \mathrm{softmax}_i\big(\beta_p\langle p_q, p_i\rangle\big), \qquad \hat x = \sum_i w_i x_i, \qquad o = \max_i \langle p_q, p_i\rangle$$

**Read by content** ("where was the water?"):

$$w_i = \mathrm{softmax}_i\big(\beta_x \cos(x_q, x_i)\big), \qquad \hat p = \sum_i w_i p_i \;\rightarrow\; \hat\theta, \qquad o = \max_i \cos(x_q, x_i)$$

**Occupancy signal.** The match strength $o$ says whether anything relevant is stored. Below $\tau_{\text{occ}}$ the read returns "unknown", and the world model receives $o$ as an input.

**Why it matters for planning.** Chains only reach 8 steps. A content read gives the direction to a remembered resource far beyond that horizon, so the policy can head toward it.

Memory is per life and lost at death.

### 5.7 World model with PFC merged in

- One weight-tied block looped $K$ times per step, deep supervision on every loop, halting priced at $\pi_t\cdot c_{\text{think}}$ with at least 1 loop.
- TEM attention reads memory: the current place code queries by place; the PFC state can issue content queries (for example the token for water when drink is low).
- $h$ is the persistent recurrent state, carried across real and imagined steps; gated updates.
- Predicts next cell tokens, change in body, achievement events. Never pixels.

### 5.8 Priority map

Inputs: expected surprise, expected value relevance, top-down bias from $h$, bottom-up raw change. Outputs: gain on perception and the per-cell weights that decide which cells are written to memory. Auxiliary target: where prediction error will occur next.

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
| Memory write gain | arousal | $\eta_{\text{eff}} = \eta(1 + b_w u_t)$ | learned |
| SGD learning-rate multiplier | arousal | $1 + b_l u_t$ | **fixed, swept** (no gradient path) |
| Exploration temperature | price | $\tau_0/(1 + \lambda_t/\lambda_{\text{ref}})$ | fixed |
| Discount | valence | $\gamma_t = \gamma_0 - g_\gamma\,\mathrm{relu}(-v_t)$ | fixed |
| Attention sharpness | arousal | temperature $\tau_a/(1 + b_a u_t)$ | learned |
| Replay priority | arousal at encoding | $m(1 + b_r u_t)$ | fixed (sampling is not differentiable) |

Moderate arousal speeds learning; extreme arousal collapses exploration and shortens the horizon. That is where the inverted U is expected to come from.

---

## 7. Learning

### 7.1 Losses

| Loss | Target | Notes |
|---|---|---|
| World model | InfoNCE on next cell tokens | hard negatives one action away |
| Place consistency | loop closure | returning to a place by a different path gives the same $\theta$ |
| Body prediction | change in body | MSE |
| Achievement prediction | achievement events | BCE |
| Deep supervision | all of the above at every loop | |
| Local value | TD($\lambda$), $\gamma_{\text{loc}} = 0.9$ | on $-D(b)$; death value $-40$ |
| Global value | TD($\lambda$), $\gamma_{\text{glob}} = 0.997$ | on $r^{\text{glob}}$ |
| Policy | PPO on real data (Lines A and B early); Dyna with warmup later | |
| Priority map auxiliary | next prediction-error location | |

### 7.2 Local memory rule

Slot writes and content updates as in Section 5.6, every step.

### 7.3 How local and global learning interact

1. Memory writes every step; SGD in batches.
2. SGD shapes the codes that are written (cell tokens, place alignment via the velocity encoder), not the slot contents.
3. Replay of high-priority slots feeds SGD.
4. Writes and thinking are priced at $\pi_t$.
5. At death: terminal value, TD error, slow-weight update; memory lost.

### 7.4 Consolidation during sleep

Crafter's sleep action is the consolidation slot. While asleep, replay high-priority slots and train the world model on them.

### 7.5 Which scalars can be learned

Gradients reach $\alpha$, $\beta$, $\eta$, $b_w$ and $c_1..c_3$ only through the content-update path of existing slots (Section 5.6, rule 1), backpropagated through a truncated window $T_{\text{trunc}}$ (start at 32). New-slot allocation and eviction are hard thresholds with no gradient; their thresholds are fixed. $b_a$ learns through attention's effect on perception gain. Everything else is fixed or swept.

---

## 8. All parameters

### 8.1 Body, reward, price

| Parameter | Default | Status |
|---|---|---|
| $p$, $w_k$ | 2, 1 | fixed |
| $\gamma_{\text{loc}}$, $\gamma_{\text{glob}}$ | 0.9, 0.997 | fixed |
| $V_{\text{loc}}(\text{dead})$ | $-D_{\max}/(1-\gamma_{\text{loc}}) = -40$ | derived |
| $\omega_0$, $\lambda_{\text{ref}}$ | 1.0, median λ from Stage 1 | fixed |
| $\kappa_0$ | 0.1 | fixed |
| $F_0$, $\varepsilon$, $\rho$ | 1.0, 0.2, 0.7 | fixed |
| price warmup threshold (for ζ) | from Stage 1 value-loss curve | fixed |

### 8.2 Development and pressure

| Parameter | Default | Status |
|---|---|---|
| $s_0$, $N_{\text{sub}}$ | offsets native drain; 50 steps | fixed |
| $T_{\text{wean}}$ | | **swept** (H4) |
| pressure multiple of native drain | 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 | **swept** (H1) |
| $c_{\text{think}}$, $c_{\text{write}}$, $c_{\text{slot}}$ | small; slot > write | fixed |
| $c_{\text{learn}}$ | constant | fixed |

### 8.3 Memory and place code

| Parameter | Default | Status |
|---|---|---|
| place grid, spacing, $\kappa_p$ | 16 x 16, 4 cells, ~26 | fixed |
| max slots per life | 1024 | fixed |
| cells written per step $k$ | 4 | fixed |
| $\tau_{\text{same}}$ | 0.8 | fixed |
| $\tau_{\text{occ}}$ | from Stage 0 tests | fixed |
| $\beta_p$, $\beta_x$ (read sharpness) | 10, 10 | fixed |
| $\lambda_{\text{decay}}$ (priority decay) | 0.995 | fixed |
| $\eta$, $\alpha$, $\beta$ | 0.1, 0.2, 1.0 | learned |

### 8.4 Modulation, failure, planning

| Parameter | Default | Status |
|---|---|---|
| $b_w$, $b_a$ | 1.0, 0.5 | learned |
| $b_l$ | 0.5 | **swept** |
| $b_r$, $g_\gamma$ | 1.0, 0.05 | fixed |
| $c_1, c_2, c_3$ | 1, 1, 2 | learned |
| $\tau_{\text{fail}}$, $u_{\text{thresh}}$, refractory | 200, 3, 100 | fixed |
| $K$, chain length, chains | 4, 8, 16 | fixed |
| planning warmup, replan threshold | from curves; 95th percentile surprise | fixed |
| $T_{\text{freeze}}$ (perception) | 200k steps | fixed |
| $T_{\text{trunc}}$ | 32 | open |

**Warning sign:** if $\alpha$ is pushed toward zero, the memory gate is closing itself off.

---

## 9. Experiment designs

### 9.1 H1: pressure sweep (redesigned)

1. **Arms:** pressure at 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 times the native drain (below 1.0 via negative basal cost).
2. **ω fixed** at $\omega_0$ in every arm, so achievement pay does not change with pressure.
3. **Common evaluation.** Every 125k steps, each arm's checkpoint is evaluated on fresh worlds under one condition: native pressure, ω fixed, no subsidy, no metabolic costs. The learning-speed metric is the area under that evaluation curve. Training-time score is reported but is not the H1 metric.
4. **Yoked-lifespan control.** For each pressure arm, a native-pressure arm whose training episodes are cut at lifespans resampled from that pressure arm's lifespan distribution (cut episodes get no death value). If the yoked arm matches the pressure arm, the effect was lifespan, not pressure.
5. **Tuning.** Return normalization in all arms, plus a 3-value learning-rate sweep per arm on separate tuning seeds. Report results with shared and with per-arm tuning.
6. **U test.** Simonsohn's two-lines test: support requires a significant rise below the breakpoint and a significant fall above it.

**Cheapest first check (Stage 2A):** two pressure levels, each run with ω fixed and with ω(λ). If the difference between levels disappears with ω fixed, the v1 effect was the payment schedule.

### 9.2 H2: modulation

Modulation on / off / fixed at the average modulated values, at three pressure levels around the H1 peak.

### 9.3 H3: stakes vs density

Dense-reward control: same reward terms and density, but health is clamped above zero (no death) and pricing is off. Lives end only at the time limit.

### 9.4 H7: price vs drive

- **Dissociation.** Bin states by drive level $D$. Within a bin, the learned price differs with how far away food is. Regress behavior (fraction of foraging vs achievement actions, content queries for food, chain length) on both $D$ and $\pi$. Support: $\pi$ predicts behavior beyond $D$ in the pricing arm, and not in the no-pricing arm.
- **Manipulation (if feasible).** Worlds with sparse vs plentiful cows and water at world creation. *(verify whether Craftax world generation can be modified without forking the library)*
- **Achievement-seeking:** compare the drop under pressure between the pricing arm and the no-pricing arm, not against zero.

### 9.5 H5: map and memory

Return-to-resource events: the agent reaches a previously seen water, cow or table cell after at least 50 steps away from it. Metric: path efficiency (steps taken / shortest path). Compare memory on vs off; also by achievement.

### 9.6 H6: complexity

Architecture vs baseline on Craftax-Classic and full Craftax; the architecture x complexity interaction is the test.

### 9.7 H8: headline

Standard track, pixels, 1M steps, score and reward %. Milestones: beat DreamerV3's score, then Dedieu's, then 50.5%.

### 9.8 Other ablations

Inventory withheld vs given; gate (combined vs surprise-only vs value-only); place-cell layer vs per-axis features (the v1 design, as a documented negative control); synergy 2 x 2 x 2 (map/memory x pricing x modulation).

---

## 10. Build plan: two lines

```mermaid
flowchart LR
    S0[Stage 0<br/>env + unit tests] --> S1[Stage 1<br/>baseline, seed variance]
    S1 --> A2A[2A: cheapest H1 check]
    A2A --> A2B[2B: H1, H3, H4]
    S1 --> B3[3: world model + planning]
    B3 --> B4[4: torus, place cells, memory]
    A2B --> S5[Stage 5<br/>merge: H2, H5, H7]
    B4 --> S5
    S5 --> S6[Stage 6<br/>complexity, headline, router]
```

### Stage 0: environment, wrappers, unit tests

Build the organism wrapper (body, drives, price warmup, reward, bounded habituation with repeat detection, subsidy, pressure accumulators including negative basal cost, failure integrator, death value), the observation wrapper, and logging.

Unit tests:
- Score and reward % match the reference implementation on stored success rates.
- Native drain rates measured and recorded.
- Conservation: with costs on and no food, the body drains at the specified rates; negative basal cost slows the drain by the specified fraction.
- **Scripted-policy drain test:** random and fixed policies over long runs; the drain stays bounded (no runaway).
- Habituation: lifetime payment per achievement never exceeds $(1+\varepsilon)F_0$.
- Repeat detection: each rule in Section 4.4 fires on its event and not otherwise.
- Death value applied once per life, with $\gamma_{\text{loc}}$.
- Subsidy: on schedule, decaying, capped, never action-dependent.
- Failure integrator: isolated events never spike, clustered events do, refractory holds.
- **Memory checks (numpy, before any training):**
  - read by place at a written cell returns its content; at unwritten cells, match strength falls below $\tau_{\text{occ}}$;
  - read by content returns the written position within 4 cells;
  - two different contents at different places do not blend;
  - capacity curve: retrieval accuracy vs number of stored patterns up to 1024.
- Unit tests for the by-construction claims: writes and chain length fall as the price rises.

### Stage 1: baseline (standard track)

CNN + GRU, PPO, standard reward, tuned as hard as later models. Record score and reward % at 1M over the initial seeds; compute σ; run the power analysis; fill in seed counts in Section 2.3.

### Line A (pressure)

- **2A:** the cheapest check (Section 9.1).
- **2B:** full H1 design, H3 control, H4 childhood sweep. No new architecture: Stage 1 network plus the organism wrappers.

### Line B (structure, standard track first)

- **3:** world model with $h$, contrastive training, planning with warmup. Tests: rollout accuracy over 8 steps; planning switches on only after warmup; improvement over Stage 1 at matched steps.
- **4:** torus, place cells, slot memory. Tests: decoded position vs true position (from game state), error bounded over long walks; loop closure; memory-off hurts predictions at revisited cells; return-to-resource path efficiency improves.

### Stage 5: merge

Organism wrappers + structure + modulation + learned price. H2, H5, H7.

### Stage 6: extensions

Full Craftax (H4 complexity arm, H6); pixels headline (H8); router with day-phase mapping; later, a second agent.

---

## 11. Instrumentation

Per step (sampled) or per life:

- Body, $D$, $\pi$ per variable, λ, ζ (price warmup), valence, arousal.
- Reward components.
- Achievements: first unlocks, detected repeats, payments.
- Lifespan, cause of death, subsidy delivered, pressure multiple.
- Failure integrator: $u$, spikes.
- Planning: chain lengths, replans, warmup state.
- World model: error per loop and per rollout step.
- Torus: decoded vs true position error; loop-closure error.
- Memory: slots used, writes, content updates, evictions, occupancy $o$ on reads, content-query success, $\alpha$ over training.
- Attention entropy.
- Common-condition evaluation curves (H1).
- Plasticity: learning speed on fresh worlds early vs late.
- Behavior vs $D$ and $\pi$ (H7).

---

## 12. Issues register

| # | Issue | Severity | Mitigation | Status |
|---|---|---|---|---|
| 1 | Survival alone may not produce achievements | critical | two objectives, achievement reward | designed |
| 2 | Comparability; metric confusion | critical | two tracks; score and reward % both reported; H8 on score | **fixed in v2** |
| 3 | H1 confounds (pay schedule, lifespan, tuning, native floor) | critical | Section 9.1 | **fixed in v2** |
| 4 | Memory could not store a map | critical | place cells, conjunctive slots, softmax reads | **fixed in v2** |
| 5 | Price indistinguishable from drive | critical | learned shadow price | **fixed in v2** |
| 6 | Planning with an immature world model | critical | warmup | designed |
| 7 | On-screen inventory as scratchpad | critical | removed from view | designed |
| 8 | Thinking collapse under pricing | critical | minimum 1 step; childhood | designed |
| 9 | Price is noisy while the value function is untrained | serious | warmup blend from the drive gradient; log ζ | new, designed |
| 10 | Too many parameters | serious | Section 8 register | ongoing |
| 11 | Pressure effect could be density only | serious | H3 control | designed |
| 12 | Self-reinforcing loops | serious | α baseline, bottom-up attention; monitor | designed |
| 13 | Rollout drift | serious | uncertainty discount, block teacher forcing, replanning | designed |
| 14 | Parallel envs as hidden population | serious | disclose | designed |
| 15 | H8 far above published results | serious | intermediate milestones | new |
| 16 | Content queries confuse similar tokens | manageable | Stage 0 blending test; sharper $\beta_x$ | new |
| 17 | Place resolution ~2-4 cells | manageable | measured in Stage 0; finer grid if needed | new |
| 18 | Slot allocation has no gradient | manageable | thresholds fixed; learning via content updates | new |
| 19 | H7 manipulation may need world-generation changes | manageable | dissociation analysis works without it | new |
| 20 | Farming | manageable | bounded habituation | **fixed in v2** |
| 21 | Leniency exploit | manageable | ablation only; $u$ hidden | designed |
| 22 | Learning-cost runaway | manageable | constant cost; scripted test | **fixed in v2** |
| 23 | Credit assignment through nested loops | manageable | truncation; staged build | designed |
| 24 | Loss of plasticity | watch | logged | watch |
| 25 | Blocked movement vs path integration | manageable | velocity from view shift | designed |

---

## 13. Prior work and lessons

| Work | Lesson | What we do |
|---|---|---|
| Yoshida et al. 2024; Horibe et al. 2024 | homeostatic agents develop implicit, uninspectable world models; drive-reduction reward behaves like shaping | explicit structure; negative drive level + death value |
| Dedieu et al. 2025 | fixed tokenizer targets; imagination only after the model is good; block teacher forcing; strong baseline first | codebook fixed once created; warmup; BTF; Stage 1 |
| Stanić et al. 2022 | on-screen inventory used as memory; tuned PPO beat DreamerV2 | remove inventory; tune baseline |
| Active inference; dark-room problem | surprise minimizers can hide; small tasks only | RL implementation; basal cost |
| TEM (Whittington et al. 2020) | memory stores conjunctions of position and content and is queried by pattern completion | conjunctive slots, reads both ways |
| Modern Hopfield networks (Ramsauer et al. 2020) | softmax retrieval is one-step Hopfield retrieval; high capacity, sharp recall | softmax reads |
| Schlag et al. 2021 | linear fast weights = linear attention; saturate | v1's failure; v2 uses nonlinear reads |
| Schaeffer, Khona & Fiete 2022 | grid-like emergence is weak evidence | test predictions |
| ACT, PonderNet | priced halting collapses | minimum thinking; childhood |
| Option learning | options degenerate | options deferred |
| Dohare et al. 2024 | loss of plasticity | log it |
| HRM vs TRM | biological parts failed ablation | removal test for every part |
| Gopnik 2020 | provisioned childhood solves explore/exploit | H4 |
| Doya 2002; Aston-Jones & Cohen 2005; McGaugh 2004 | neuromodulators as meta-parameters; arousal strengthens memory | modulation |
| Simonsohn 2018 | quadratic fits find U shapes that are not there | two-lines test |

---

## 14. Decisions

**Decided in v2:** H8 is Crafter score ≥ 50.5%; conjunctive slot memory with place cells and softmax reads both ways; price is the learned shadow price $\partial V_{\text{loc}}/\partial b$ with warmup; all v1 review fixes above.

**Still decided from v1:** Crafter via Craftax-Classic, local view; two tracks; negative drive level reward with death value; provisioned childhood; one torus; PFC merged into world model; chain planning with surprise replanning; implicit soft attention; modulation; no population search or culture; plasticity logged only.

**Reversed (do not reintroduce):** per-axis Fourier read-out; linear fast-weight memory; drive-gradient price; "score 65%" target; unbounded habituation; arousal-scaled learning cost; learned SGD-rate boost; everything reversed in v1 (CompressARC design, static partition, separate PFC, multiple tori, memory reset per game, gaze as action, drive-reduction reward).

## 15. Open decisions

1. Sampled chains (default) or tree search.
2. $T_{\text{trunc}}$ (start 32).
3. Achievements also restore a little food/drink, or reward only.
4. Inventory withheld (default) or given.
5. Symbolic vs pixels for the organism track long term.
6. Pretraining environments for Stage 6 (not Crafter-derived).
7. Whether H7's manipulation needs a Craftax fork.

## 16. Parked

Router and day-phase mapping (Stage 6); second agent; options; naturalness in animals and networks; cultural inheritance; text actions; cross-context assimilation.

---

## 17. Code layout and core functions

```
organism/
  envs/craftax_wrappers.py   # body, costs incl. negative basal, subsidy, habituation, repeat detection, death value
  envs/failure.py
  body/drive.py              # D, pi warmup blend, reward, omega, kappa
  body/modulation.py
  models/perception.py
  models/torus.py            # phase update, velocity encoder
  models/place.py            # von Mises place code, position decode
  models/slot_memory.py      # conjunctive slots, gated writes, reads by place and by content
  models/world_model.py
  models/priority.py
  models/heads.py            # values, policy, price via autodiff
  planning/chains.py
  train/ppo.py  train/dyna.py  train/consolidation.py
  eval/crafter_metrics.py    # score and reward %
  eval/common_condition.py   # H1 evaluation
  eval/diagnostics.py        # path integration, loop closure, memory checks, return-to-resource
  experiments/yoked.py       # yoked-lifespan control
  experiments/two_lines.py   # U-shape test
  tests/
```

```python
import jax, jax.numpy as jnp

def drive(b, b_star, w, p=2.0):
    return jnp.sum(w * (b_star - b) ** p)

def price(value_fn, params, h, pos, b, b_star, w, p, zeta):
    dVdb = jax.grad(lambda bb: value_fn(params, h, pos, bb))(b)
    pi0 = p * w * (b_star - b) ** (p - 1)            # drive-gradient prior
    pi = (1 - zeta) * pi0 + zeta * jax.lax.stop_gradient(dVdb)
    return jnp.maximum(pi, 0.0)

def achievement_pay(n, F0=1.0, eps=0.2, rho=0.7):
    # n = number of previous occurrences of this achievement in this life
    return jnp.where(n == 0, F0, F0 * eps * (1 - rho) * rho ** (n - 1))

def place_code(theta, centers, kappa=26.0):
    # theta: (2,), centers: (256, 2), both in radians
    a = kappa * (jnp.cos(theta[0] - centers[:, 0]) + jnp.cos(theta[1] - centers[:, 1]) - 2.0)
    v = jnp.exp(a)
    return v / (jnp.linalg.norm(v) + 1e-8)

def read_by_place(p_q, P, X, beta_p=10.0):
    sims = P @ p_q                                    # P: (M, 256) stored place codes
    w = jax.nn.softmax(beta_p * sims)
    return w @ X, jnp.max(sims)                       # content, occupancy

def read_by_content(x_q, P, X, beta_x=10.0):
    Xn = X / (jnp.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    sims = Xn @ (x_q / (jnp.linalg.norm(x_q) + 1e-8))
    w = jax.nn.softmax(beta_x * sims)
    return w @ P, jnp.max(sims)                       # place code (decode to theta), occupancy

def update_slot(x_i, x_new, m, eta_eff):
    return x_i + eta_eff * m * (x_new - x_i)          # delta-style content update

def gate(attn, surprise, dV, alpha, beta):
    return attn * surprise * (alpha + beta * jnp.abs(dV))

def modulation(D_prev, D_now, lam, surprise, spike, c):
    valence = D_prev - D_now
    arousal = jax.nn.sigmoid(c[0] * lam + c[1] * surprise + c[2] * spike)
    return valence, arousal
```

Slot allocation, eviction and occupancy masking are handled in `slot_memory.py`; empty slots must be masked out of both reads.

---

## 18. References

- Aston-Jones, G. & Cohen, J. D. (2005). Adaptive gain and the locus coeruleus-norepinephrine system.
- Dedieu, A., Ortiz, J., et al. (2025). Improving Transformer World Models for Data-Efficient RL. ICML.
- Dohare, S., et al. (2024). Loss of plasticity in deep continual learning. Nature.
- Doya, K. (2002). Metalearning and neuromodulation. Neural Networks.
- Gardner, R. J., et al. (2022). Toroidal topology of population activity in grid cells. Nature.
- Gopnik, A. (2020). Childhood as a solution to explore-exploit tensions. Phil. Trans. R. Soc. B.
- Hafner, D. (2021). Benchmarking the Spectrum of Agent Capabilities (Crafter).
- Hafner, D., et al. (2023). Mastering Diverse Domains through World Models (DreamerV3).
- Horibe, K., et al. (2024). Emergence of Implicit World Models from Mortal Agents. NeurIPS workshop.
- Keramati, M. & Gutkin, B. (2014). Homeostatic reinforcement learning. eLife.
- Matthews, M., et al. (2024). Craftax. ICML.
- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences.
- Ramsauer, H., et al. (2020). Hopfield Networks is All You Need.
- Schaeffer, R., Khona, M. & Fiete, I. (2022). No free lunch from deep learning in neuroscience.
- Schlag, I., Irie, K. & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers.
- Simonsohn, U. (2018). Two lines: A valid alternative to the invalid testing of U-shaped relationships with quadratic regressions.
- Stanić, A., et al. (2022). Learning to generalize with object-centric agents in the open world survival game Crafter.
- Whittington, J. C. R., et al. (2020). The Tolman-Eichenbaum Machine. Cell.
- Yoshida, N., Daikoku, T., Nagai, Y. & Kuniyoshi, Y. (2024). Emergence of integrated behaviors through direct optimization for homeostasis. Neural Networks.
# Organism: a homeostatic world-model agent for Crafter

**Design spec, v1 (27 Sep 2026).** This is the working document for building and testing the model. Every section marks what is decided, what is a default we can change, and what is still open. Where a fact about Crafter or Craftax matters for code, it is marked *(verify)* so it gets checked against the library before anything depends on it.

---

## 0. Summary

We are building an agent that is treated as an organism. It is pretrained to "adulthood" (the evolution stage), goes through a provisioned childhood where food is supplied, and then lives under full survival pressure until it dies. Everything it does (acting, thinking, attending, remembering, learning) costs the same internal resources its body runs on, and one number, the marginal value of those resources, sets the price of all of it.

The central claim is that **sample efficiency is a function of survival pressure and emotion**. Constant, moderate background pressure gives a dense learning signal and forces prioritization, and emotional state (valence and arousal computed from the body) retunes how the agent learns. The prediction is an inverted U: some pressure helps, too much hurts, and emotional modulation moves the peak.

On top of that sits structure borrowed from the hippocampal-entorhinal system: a toroidal map that tracks hidden variables (first of all, the agent's own position in a world larger than its view), a fast memory written into the weights by a local learning rule, and a world model with a persistent prefrontal-style state that plans by predicting chains of future states.

The testbed is Crafter, run through Craftax-Classic (the JAX reimplementation). The stretch goal on the standard benchmark is the human baseline: a Crafter score of 65% after 1M environment steps.

---

## 1. Thesis and hypotheses

### 1.1 The claim

An organism under constant, moderate survival pressure, whose internal state modulates how it learns, learns from fewer samples than the same learner without that pressure or modulation.

Three mechanisms are proposed:

1. **Pressure is a dense signal.** With reward tied to the body's state, every step carries information. The agent never learns in silence between rare successes.
2. **Pressure prioritizes.** The price of resources decides what is worth attending to, remembering, and thinking about.
3. **Emotion sets the meta-parameters.** Following Doya (2002), neuromodulators act as meta-parameters: learning rate, exploration, time horizon, memory strength. Here valence and arousal play that role.

### 1.2 Hypotheses

| ID | Hypothesis | How it is tested |
|---|---|---|
| H1 | Learning speed is an inverted-U function of background pressure. | Sweep basal cost; measure score at fixed step counts. |
| H2 | Emotional modulation raises the curve and moves its peak to higher pressure. It beats the same meta-parameters fixed at their average modulated values. | Modulation on / off / fixed-at-average, across the pressure sweep. |
| H3 | Survival stakes matter beyond reward density. | Compare against a dense-reward control with the same reward density but no death and no pricing. |
| H4 | A provisioned childhood improves adult sample efficiency, and the best childhood length is longer in more complex worlds. | Childhood on/off; sweep weaning time on Craftax-Classic and full Craftax. |
| H5 | The torus and fast memory improve organism-track performance, with gains concentrated where memory is needed (returning to known resources). | Add/remove; analyze by achievement and by revisit events. |
| H6 | The architecture's advantage over the baseline grows with environment complexity. | Same comparison on Craftax-Classic and full Craftax. |
| H7 | Behavior tracks the price: achievement-seeking falls as pressure rises (risky achievements first), planning depth changes with the price, memory writes drop when starving. | Behavioral logging (Section 12). |
| H8 | Stretch: the standard-track agent reaches the human baseline (65% Crafter score at 1M steps). | Standard protocol. |

### 1.3 Falsification

Before any of the main runs, write down the effect size that counts as support for each hypothesis, the number of seeds, and the statistical test. Fill in this table before running Stage 2 and do not edit it afterwards.

| ID | Minimum effect that counts as support | Seeds | Test |
|---|---|---|---|
| H1 | _to fill_ | _to fill_ | _to fill_ |
| H2 | _to fill_ | _to fill_ | _to fill_ |
| H3 | _to fill_ | _to fill_ | _to fill_ |
| H4 | _to fill_ | _to fill_ | _to fill_ |

---

## 2. Environment and protocol

### 2.1 Crafter facts the code depends on

- Top-down 2D survival game, procedurally generated world of 64 x 64 cells, local view around the player. *(verify view size in Craftax-Classic)*
- 17 discrete actions. *(verify list and order)*
- 22 achievements (collect, craft, place, eat, drink, sleep, defeat, and so on).
- Body variables: health, food, drink, energy. Food, drink and energy fall over time; energy is restored by sleeping. Health falls when any of the others hits zero and regenerates otherwise. *(verify exact ranges and rules in Craftax state)*
- Day/night cycle.
- An episode ends when health reaches zero, or at the time limit. *(verify default episode length)*
- Standard protocol: 1M environment steps. Score is the geometric mean of per-achievement success rates, computed per seed and then averaged:

$$S = \exp\Big(\tfrac{1}{N}\sum_{i=1}^{N}\ln(1+s_i)\Big) - 1, \qquad s_i \in [0,100]$$

*(verify against the reference implementation)*

Reference points on Craftax-Classic at 1M steps: human 65.0%, DreamerV3 53.2%, best published (Dedieu et al., 2025) 67.42%.

### 2.2 Library

- Craftax, JAX. Craftax-Classic is a near-replica of Crafter and runs roughly 250x faster than the original.
- Environment names to use *(verify)*: `Craftax-Classic-Symbolic-v1` for development, `Craftax-Classic-Pixels-v1` for the standard-track headline, `Craftax-Symbolic-v1` for the complexity test.

### 2.3 Two tracks (decided)

| | Standard track | Organism track |
|---|---|---|
| Purpose | Comparable benchmark number | The scientific claims |
| Game | Unmodified | Modified by wrappers (Section 3) |
| Observation | Pixels for the headline, symbolic during development | Symbolic first, inventory and body stats removed from the view |
| Reward | Standard Crafter reward, homeostatic terms may be added during training | Homeostatic reward (Section 3) |
| Childhood provisioning | Allowed only as a disclosed training curriculum; evaluation episodes are unmodified | Yes |
| Metabolic costs | No | Yes |
| Reported metric | Crafter score at 1M steps | Lifespan, score, learning curves, behavioral measures |

The same architecture runs on both.

### 2.4 Pretraining disclosure (decided)

The 1M-step budget counts Crafter steps from birth. Anything the agent was pretrained on is reported separately and must not be Crafter or built from knowledge of Crafter's achievement structure. Early stages (Sections 10.2-10.4) use no pretraining at all.

### 2.5 Parallel environments (issue to keep in view)

RL training normally runs many environments in parallel with shared weights. For the organism framing, those are parallel lives sharing slow weights, which is a population in disguise. Decision: parallel environments are allowed as an engineering convenience; every step in every environment counts toward the 1M budget; each environment has its own body, its own fast memory, and its own life. Report the number of parallel environments. Do not describe the result as "one organism" without this caveat.

---

## 3. Body, reward and the price

### 3.1 Drives

The body is the vector $b = (\text{health}, \text{food}, \text{drink}, \text{energy})$, normalized to $[0,1]$. Each variable has a setpoint $b^*_k$ (its maximum by default).

$$D(b) = \sum_k w_k\,(b^*_k - b_k)^p, \qquad p = 2 \text{ (default)}$$

### 3.2 The price

$$\lambda_t = \|\nabla_b D(b_t)\|$$

This is the marginal value of the body's resources. Every activity with a cost (Section 3.6) happens only if its expected benefit exceeds $\lambda_t$ times its cost. When the body is fine, $\lambda$ is small and everything is cheap. When the body is in trouble, $\lambda$ is large and everything is expensive.

### 3.3 Two objectives (decided)

- **Local: survival.** Keep the body in range. Fast, always on.
- **Global: achievement.** Collect achievements over the life. Slow, long-horizon.

$$r_t = -D(b_t) + \omega(\lambda_t)\,r^{\text{glob}}_t + \kappa(\lambda_t)\,I_t$$

- $\omega(\lambda) = \omega_0 / (1 + \lambda/\lambda_{\text{ref}})$: achievement matters in proportion to how well the body is doing.
- $I_t$: learning progress (reduction in world-model prediction error over a recent window). $\kappa$ shrinks with $\lambda$ the same way as $\omega$.
- Reward uses the **negative drive level**, not the change in drive. Drive reduction behaves like potential-based shaping and barely penalizes death.

**Death** (health reaches zero):

$$V(\text{dead}) = -\frac{D_{\max}}{1-\gamma}$$

Death is permanent maximal drive, the worst state there is.

### 3.4 Achievement reward with habituation (decided)

$$r^{\text{glob}}_t = \sum_k \mathbb{1}[\text{achievement } k \text{ at } t]\;F_0\,\rho^{\,n_k}$$

$n_k$ counts how many times achievement event $k$ has already occurred in this life. Repeating the same thing stops paying, so the agent cannot farm easy achievements, and reward moves on to harder ones by itself.

*Option (open):* also restore a small amount of food/drink on an achievement, so achievements are literally food.

### 3.5 Childhood provisioning and weaning (decided)

During childhood, food and drink are topped up unconditionally every $N_{\text{sub}}$ steps, and the subsidy fades:

$$s_t = s_0\,e^{-t/T_{\text{wean}}}$$

Rules:

1. The subsidy is unconditional. It never depends on behavior, or the agent learns dependence.
2. Weaning is gradual.
3. $T_{\text{wean}}$ is an experimental variable (H4).

Implementation: keep continuous accumulators in the wrapper and add whole units to the game state when they cross 1, capped at the maximum.

### 3.6 Metabolic costs (organism track)

Everything costs. Costs are expressed in the same units as food and energy.

| Cost | When it is charged |
|---|---|
| $c_{\text{basal}}$ | every step (the main pressure variable, swept in H1) |
| $c_{\text{think}}$ | per imagined planning step and per world-model loop iteration |
| $c_{\text{write}}$ | per fast-memory write |
| $c_{\text{rank}}$ | per rank component added to fast memory |
| $c_{\text{learn}}$ | per step, scaled by the arousal learning-rate multiplier (a simplification, because SGD runs in batches) |

Implementation: accumulate the extra deficit in continuous counters in the wrapper and subtract whole units from food or energy when a counter crosses 1. Thinking and memory drain energy; basal cost drains food and drink.

### 3.7 Failure integrator

A leaky integrate-and-fire unit over failure events:

$$u_{t+1} = u_t\,e^{-1/\tau_{\text{fail}}} + f_t, \qquad \text{spike if } u \ge u_{\text{thresh}} \Rightarrow u \leftarrow 0$$

- $f_t$ (default): 1 when health drops, plus 1 when valence falls below a threshold.
- Refractory period after a spike.
- **What a spike does (default):** forces replanning and briefly raises exploration temperature. Cost leniency after a spike is an ablation, not the default, because a safety net that pays for failure can teach failure.
- The agent does not see $u$.

### 3.8 Life structure

In Crafter one world is one life. The life ends at death.

1. **Pretraining** (evolution, before birth). Not used in the first stages.
2. **Childhood.** The first part of each life is provisioned (Section 3.5).
3. **Adulthood.** Full pressure.
4. **Death.** Terminal value, large TD error, slow weights updated. The fast memory is lost. The next life starts in a new world with updated slow weights and empty fast memory.

---

## 4. Architecture

### 4.1 Diagram

```mermaid
flowchart TB
    V[Local view<br/>no inventory] --> P[Perception<br/>frozen]
    B[Body stats] --> M[Modulation<br/>valence, arousal]
    A[Last action + view shift] --> T[Torus<br/>position or day phase]
    subgraph WM[World model, looped K times]
        TEM[TEM attention] <--> H[PFC state h]
        H <--> FM[Fast memory<br/>delta rule]
    end
    P --> TEM
    M --> H
    T --> FM
    TEM --> PM[Priority map]
    H --> VAL[Values<br/>local + global]
    VAL --> PL[Planning<br/>chains, replan]
    FM --> PL
    PL --> ACT[Action, 1 of 17]
    ACT --> A
    PM -. gain .-> P
```

```mermaid
flowchart LR
    PT[Pretraining<br/>evolution] --> CH[Childhood<br/>food provided]
    CH --> AD[Adulthood<br/>full pressure]
    AD --> DE[Death<br/>health = 0]
    DE -- next life: updated slow weights, empty fast memory --> CH
```

### 4.2 Modules

Sizes are starting points for a single L40S.

| Module | Input | Output | Starting size | Learns by |
|---|---|---|---|---|
| Perception | local view (symbolic one-hot per cell, or pixel patches via a fixed codebook) | one token per cell, dim 128 | 3-layer CNN, 64 channels | pretrained, then frozen |
| Interoception | body stats | body vector, dim 4 | none | none |
| Modulation | body, $\lambda$, surprise, failure spike | valence $v_t$, arousal $u_t$, meta-parameter multipliers | small MLP | SGD (scalars) |
| Velocity encoder | last action, shift in local view | torus displacement | MLP | SGD |
| Torus | displacement | phase $\theta \in T^2$, features $\phi(\theta)$ dim 16 (4 harmonics) | fixed rotation dynamics | fixed, plus learned scale per mapping |
| Router | candidate variable scores | active mapping | posterior bookkeeping | Bayesian update |
| Fast memory | $\phi(\theta)$, attended content | read-out, dim 128 | low-rank, rank 8 to 32 | delta rule (local) |
| World model block | cell tokens + $\phi$ token + memory token + $h$ token + body token + action token | next-state predictions, updated $h$ | 1 transformer block, dim 256, 4 heads, looped $K=4$ | SGD |
| PFC state $h$ | world model output | $h_t$, dim 256 | gated recurrent unit with learned input gate | SGD |
| Priority map | cell tokens, $h$, uncertainty, raw view change | softmax over cells | small MLP | SGD + auxiliary target |
| Value heads | $h$, $\phi$, body | $V_{\text{loc}}$, $V_{\text{glob}}$ | MLP | TD |
| Policy | $h$, $\phi$, body | distribution over 17 actions | MLP | PPO / planning |

Total: roughly 5-10M parameters.

### 4.3 Perception (decided: frozen)

- Local view, translation-equivariant encoder.
- Development: symbolic observation. Headline: pixels, with patches mapped to a codebook that is fixed once created, so downstream targets never move.
- Organism track: inventory and body stats are removed from the observation. Body stats are delivered through interoception. Inventory is withheld by default (the agent must remember what it carries); inventory as an input is an ablation. *(verify how to slice these out of the Craftax symbolic vector for the version in use)*

### 4.4 Torus (decided: one torus)

- $\theta \in T^2$, update by rotation: $\theta_{t+1} = \theta_t + W_{j^*}\,\Delta_t \pmod{2\pi}$.
- Features: $\phi(\theta) = [\cos n\theta, \sin n\theta]_{n=1..4}$ for both angles, dimension 16.
- **Velocity comes from the observed shift in the view, not the action alone**, because movement is often blocked by walls, water and creatures.
- **Mapping 1: own world position.** One period = 64 cells per axis. The world is 64 x 64, so the torus covers it exactly with no wrapping.
- **Mapping 2 (candidate): day/night phase.**
- A mapping $j$ = (variable, velocity encoder, alignment, scale, fast-memory component).

**Router:**

$$j^* = \arg\max_j \Big[\mathbb{E}[s_j] - \lambda_t\,c_{\text{switch}}\,\mathbb{1}(j \neq j_{\text{current}})\Big], \qquad s_j = C_j H_j U_j$$

- $C$ (path-integrability): fraction of the variable's change explained by a state-independent function of action, plus a loop-closure residual.
- $H$ (hiddenness): $1 - R^2$ of decoding the variable from the current frame alone.
- $U$ (relevance): drop in prediction or value error when the variable is added, given what is already tracked.
- Topology check with persistent homology: loops go on the torus, clusters go to content.
- Scores are posteriors. Probing a candidate is driven by value of information at price $\lambda_t$. Commit only when the posterior is confidently above threshold.
- Candidates come from symbolic attributes and from directions discovered in latent space.

### 4.5 Fast memory (decided: in the weights)

In the binding layer:

$$W = W_s + W_f, \qquad W_f = \sum_{k=1}^{r} u_k v_k^\top$$

**Gate:**

$$S_t = D_{\mathrm{KL}}\big[q(\theta \mid \text{history}_t)\,\|\,q(\theta \mid \text{history}_{t-1})\big], \qquad \Delta V_t = V(\text{actual}) - V(\text{predicted})$$

$$m_t = a_t\,S_t\,(\alpha + \beta\,|\Delta V_t|)$$

**Write (delta rule), only if $m_t > \lambda_t\,c_{\text{write}}$:**

$$W_f \leftarrow \lambda_{\text{decay}}\,W_f + \eta_{\text{eff}}\,m_t\,\big(x_t - W\phi(\theta_t)\big)\,\phi(\theta_t)^\top$$

**Read:** $\hat x = W\,\phi(\hat\theta)$.

- Rank starts at 8, grows to at most 32 on interference (replay probes show recent bindings degrading) or saturation, at cost $\lambda_t c_{\text{rank}}$. Components that have faded are pruned.
- Norm of $W_f$ bounded relative to $W_s$.
- One fast component per life. Lost at death.
- The delta rule writes only what was not already predicted, which fits the surprise gate and avoids the saturation of plain Hebbian writes.

### 4.6 World model with the PFC merged in

- One weight-tied block looped $K$ times per step. Deep supervision on every loop iteration. Halting priced at $\lambda_t$, with a minimum of 1 iteration.
- $h$ is the world model's persistent recurrent state, carried across real and imagined steps. Gated updates, so each frame does not overwrite the plan.
- Predicts: next cell tokens, change in body, achievement events.
- Never predicts pixels.

### 4.7 Priority map

- Inputs: expected surprise, expected value relevance, top-down bias from $h$, bottom-up raw change in the view.
- Outputs: gain on perception ($\tilde x = a \odot x$) and weights on memory reads and writes.
- Auxiliary target: predict where prediction error will occur next.

### 4.8 Planning

- Chains of up to 8 imagined steps, 16 sampled chains (default). Tree search is an open alternative.
- Chain value: $Q = \sum_{k=1}^{L}\gamma^k w_k\big(-D(\hat b_k)\big) + \gamma^L w_L V(\text{end})$, where $w_k$ discounts by predicted uncertainty.
- Extend a chain only while $\mathbb{E}[\Delta V] > \lambda_t\,(c_{\text{think}} + c_{\text{basal}}\tau_{\text{think}})$, with at least 1 step.
- **Warmup:** planning is off until world-model prediction error is below a threshold.
- Rollouts use block teacher forcing to reduce drift.
- Commit the best chain in $h$. Replan when surprise exceeds a threshold or the failure integrator spikes.

---

## 5. Modulation (emotion)

Computed every step from the body:

$$v_t = D(b_{t-1}) - D(b_t) \qquad \text{(valence)}$$

$$u_t = \sigma\big(c_1\lambda_t + c_2 S_t + c_3\,\text{spike}_t\big) \qquad \text{(arousal)}$$

| Meta-parameter | Set by | Formula (default) | Meaning |
|---|---|---|---|
| Memory write gain | arousal | $\eta_{\text{eff}} = \eta\,(1 + b_w u_t)$ | intense moments stored more strongly |
| SGD learning-rate multiplier | arousal | $1 + b_l u_t$ | learn faster when it matters |
| Exploration temperature | price | $\tau_0 / (1 + \lambda_t/\lambda_{\text{ref}})$ | explore when fed, exploit when hungry |
| Discount | valence | $\gamma_t = \gamma_0 - g_\gamma\,\mathrm{relu}(-v_t)$ | shorter horizon when things are going badly |
| Attention sharpness | arousal | softmax temperature $\tau_a / (1 + b_a u_t)$ | narrow focus under stress |
| Replay priority | arousal at encoding | $m_t\,(1 + b_r u_t)$ | intense memories replayed more |

This is where the inverted U comes from: moderate arousal speeds learning, while extreme arousal collapses exploration and shortens the horizon.

---

## 6. Learning

### 6.1 Losses (SGD)

| Loss | Target | Notes |
|---|---|---|
| World model | InfoNCE on next cell tokens | hard negatives from one action away; loop-closure pairs as positives for $\phi(\theta)$ |
| Body prediction | change in body | MSE |
| Achievement prediction | achievement events | BCE |
| Deep supervision | all of the above at every loop iteration | |
| Local value | TD($\lambda$), $\gamma_{\text{loc}} = 0.9$ | on $-D(b)$ |
| Global value | TD($\lambda$), $\gamma_{\text{glob}} = 0.997$ | on $r^{\text{glob}}$ |
| Policy | PPO on real data (Stages 1-2); Dyna with warmup, real + imagined (Stage 3 on) | |
| Priority map auxiliary | location of next prediction error | |
| Plasticity scalars | $\alpha, \beta, \eta, \lambda_{\text{decay}}, b_w, b_l, c_{1..3}$ | backpropagated through fast writes within a truncated window $T_{\text{trunc}}$ (open, start at 32) |

### 6.2 Local rule

Delta-rule writes into $W_f$ every step, gated by $m_t$ (Section 4.5).

### 6.3 How local and global learning interact

1. Timescales: the local rule runs every step; SGD runs in batches, and hardest at death.
2. SGD shapes the codes the memory binds, not the memory's contents.
3. Replay, prioritized by $m$, feeds SGD.
4. Memory writes and SGD are both priced at $\lambda_t$ (organism track).
5. At death: terminal value, large TD error, slow-weight update; fast memory lost.

### 6.4 Consolidation during sleep (change from earlier design)

Crafter has a sleep action. Sleep is the consolidation slot: during sleep, replay high-$m$ fast-memory entries and distill them into the slow weights (train $W_s$ to reproduce $W_s + W_f$ on replayed inputs). The earlier plan to extract a subspace shared across many contexts is parked, because in Crafter there is one context per life and the fast memory does not survive death.

---

## 7. All parameters

Every constant lives here. "Learned" means trained by SGD; "swept" means it is an experimental variable; "fixed" means set once and reported.

### 7.1 Body and reward

| Parameter | Meaning | Default | Status |
|---|---|---|---|
| $p$ | drive exponent | 2 | fixed |
| $w_k$ | weight per body variable | 1 each | fixed |
| $\omega_0,\ \lambda_{\text{ref}}$ | achievement weight and price scale | 1.0, median $\lambda$ from Stage 1 | fixed |
| $\kappa_0$ | curiosity weight when fed | 0.1 | fixed |
| $F_0$ | first-time achievement reward | 1.0 | fixed |
| $\rho$ | habituation per repeat | 0.7 | swept (small) |
| $\gamma$ for death value | discount | 0.99 | fixed |

### 7.2 Development

| Parameter | Meaning | Default | Status |
|---|---|---|---|
| $s_0$ | initial subsidy per top-up | enough to offset basal cost | fixed |
| $N_{\text{sub}}$ | steps between top-ups | 50 | fixed |
| $T_{\text{wean}}$ | weaning time constant | swept | **swept** (H4) |

### 7.3 Costs (organism track)

| Parameter | Default | Status |
|---|---|---|
| $c_{\text{basal}}$ | 6 levels from 0 upward | **swept** (H1) |
| $c_{\text{think}}$ | well below one action's worth | fixed |
| $c_{\text{write}}$ | small | fixed |
| $c_{\text{rank}}$ | larger than a write | fixed |
| $c_{\text{switch}}$ | torus mapping switch | fixed |
| $c_{\text{learn}}$ | per-step learning overhead | fixed |

### 7.4 Decay parameters

| Parameter | Meaning | Default | Status |
|---|---|---|---|
| $\lambda_{\text{decay}}$ | fast-memory decay per step | 0.995 | learned |
| $\tau_{\text{fail}}$ | failure-integrator leak | 200 steps | fixed |
| rank-pruning threshold | removes faded components | 0.01 x largest singular value | fixed |
| replay-priority decay | per replay | 0.99 | fixed |

### 7.5 Boost and gate parameters

| Parameter | Meaning | Default | Status |
|---|---|---|---|
| $\eta$ | base write rate | 0.1 | learned |
| $\alpha,\ \beta$ | gate baseline and value weight | 0.2, 1.0 | learned |
| $b_w,\ b_l,\ b_a,\ b_r$ | arousal boosts (write, learning rate, attention, replay) | 1.0, 0.5, 0.5, 1.0 | learned |
| $c_1, c_2, c_3$ | arousal drivers (price, surprise, spike) | 1, 1, 2 | learned |
| $g_\gamma$ | discount drop under negative valence | 0.05 | fixed |

### 7.6 Architecture and planning

| Parameter | Default | Status |
|---|---|---|
| $K$ (world-model loops) | 4 | fixed |
| chain length (max) / number of chains | 8 / 16 | fixed |
| planning warmup threshold | set from Stage 3 learning curve | fixed |
| surprise replanning threshold | 95th percentile of surprise in childhood | fixed |
| $u_{\text{thresh}}$, refractory | 3, 100 steps | fixed |
| harmonics | 4 | fixed |
| fast-memory rank | 8 to 32 | dynamic |
| $T_{\text{trunc}}$ | 32 | open |

**Warning sign to monitor:** if $\alpha$ is pushed toward zero during training, the memory gate is closing itself off (the value function can only learn from what the gate lets in).

---

## 8. Build stages and acceptance tests

Each stage is a complete agent at its level. A stage is done when its acceptance tests pass and its results are logged. Do not start a stage until the previous one passes.

### Stage 0: environment and wrappers

Build:
- Craftax-Classic symbolic environment.
- Organism wrapper: body extraction, drives, price, reward, habituation, subsidy, metabolic cost accumulators, failure integrator, death value.
- Observation wrapper: remove inventory and body stats from the view.
- Logging (Section 10).

Tests:
- Crafter score function reproduces the reference implementation on stored success rates.
- Conservation: with all costs on and no food, the body drains at exactly the specified rates.
- Subsidy: top-ups arrive on schedule, decay as $s_0 e^{-t/T_{\text{wean}}}$, never exceed caps, never depend on actions.
- Habituation: the $n$-th repeat of an achievement pays $F_0\rho^{n}$.
- Death: the terminal value is applied exactly once per life.
- Failure integrator: isolated events never spike; clustered events do; refractory period holds.

### Stage 1: baseline (standard track)

Build: CNN + GRU policy, PPO, standard reward.

Tests:
- Score at 1M steps over 5+ seeds, in the range of published model-free baselines. Record it; it is the number everything else is compared against.
- Tune it as hard as the later models will be tuned (tuned PPO has beaten model-based agents on Crafter before).

### Stage 2: the body (organism track, no new architecture)

Build: the Stage 1 network with the organism wrappers, both objectives, provisioned childhood.

Experiments:
- Pressure sweep: 6 levels of $c_{\text{basal}}$ x 5 seeds.
- Dense-reward control (same reward density, no death, no pricing).
- Childhood on/off; $T_{\text{wean}}$ sweep.

Pass: H1 shape (preregistered effect size). This stage tests the central thesis before any new architecture exists.

### Stage 3: world model and planning

Build: looped world model with $h$, contrastive training, chain planning with warmup and surprise replanning.

Tests:
- World-model prediction error falls; multi-step rollouts stay accurate over 8 steps.
- Planning switches on only after warmup.
- Improvement over Stage 2 at matched environment steps.
- Chain length varies with $\lambda$ (H7).

### Stage 4: map and memory

Build: torus with position mapping, velocity encoder, fast memory with delta rule and gate, sleep consolidation. Router with day-phase candidate.

Tests:
- Path integration: decoded position from $\theta$ matches true position (read from game state) within a stated error; error stays bounded over long walks.
- Loop closure: returning to a location by a different path returns $\theta$ to the same value.
- Memory used: disabling fast memory hurts predictions at revisited locations. If it does not, the memory is not doing anything.
- Router picks the true hidden variable in controlled checks.
- Persistent homology on $\phi$ activity shows the expected topology.

### Stage 5: modulation and attention

Build: valence and arousal, meta-parameter modulation, priority map.

Tests: H2 (modulation vs off vs fixed-at-average across the pressure sweep); memory writes fall when starving (H7).

### Stage 6: extensions

- Complexity ladder: repeat the key comparisons on full Craftax (H4, H6).
- Standard-track headline with pixels (H8).
- Later: a second agent in a custom multi-agent variant.

---

## 9. Experiment matrix

| Experiment | Arms | Seeds | Hypothesis |
|---|---|---|---|
| Pressure sweep | 6 levels of $c_{\text{basal}}$ | 5 | H1 |
| Modulation | on / off / fixed-at-average, at each pressure | 5 | H2 |
| Stakes | full organism vs dense-reward-no-death | 5 | H3 |
| Childhood | none vs provisioned; $T_{\text{wean}}$ sweep; Classic vs full Craftax | 5 | H4 |
| Structure ablations | remove each of: torus, fast memory, priority map, planning, modulation | 5 | H5 |
| Synergy | torus x fast memory x pricing (2 x 2 x 2) | 5 | interaction |
| Complexity | architecture vs baseline on Classic and full Craftax | 5 | H6 |
| Headline | standard track, pixels, 1M steps | 10 | H8 |
| Inventory | withheld vs given as input | 5 | ablation |
| Gate | combined vs surprise-only vs value-only | 5 | gate design |

---

## 10. Instrumentation

Log per step (sampled) or per life:

- Body: all four variables, $D$, $\lambda$, valence, arousal.
- Reward components: local, global, curiosity.
- Achievements: unlock times, repeats, habituated value.
- Lifespan and cause of death.
- Subsidy delivered.
- Failure integrator: $u$, spikes.
- Planning: chain lengths, number of replans, warmup state.
- World model: prediction error per loop iteration and per rollout step.
- Torus: decoded vs true position error, loop-closure error, active mapping, router scores.
- Memory: writes per step, gate values, rank, norm of $W_f$, $\alpha$ over training.
- Attention: entropy of the priority map.
- Plasticity: learning speed on fresh worlds early vs late in training (cheap check for loss of plasticity).
- Behavior: fraction of time on achievement-seeking vs survival actions, as a function of $\lambda$.

---

## 11. Issues register

| # | Issue | Severity | Mitigation | Status |
|---|---|---|---|---|
| 1 | Survival alone may not produce achievements | critical | two objectives, habituating achievement reward | designed |
| 2 | Comparability with published results | critical | two tracks, pretraining disclosure | designed |
| 3 | Planning with an immature world model | critical | warmup gate | designed |
| 4 | On-screen inventory used as scratchpad | critical | remove from view (organism track) | designed |
| 5 | Thinking collapses under pricing | critical | minimum 1 step; childhood keeps $\lambda$ low | designed |
| 6 | Too many parameters | serious | Section 7 register; few swept, rest learned or fixed | ongoing |
| 7 | Pressure effect could be reward density only | serious | dense-reward control (H3) | designed |
| 8 | Self-reinforcing loops (value-gated memory, self-confirming attention) | serious | $\alpha$ baseline, bottom-up attention term; monitor | designed |
| 9 | Rollout drift | serious | uncertainty discount, block teacher forcing, replanning | designed |
| 10 | Router instability | serious | posteriors, switching cost | designed |
| 11 | Parallel environments are a hidden population | serious | disclose; per-env bodies and memories | designed |
| 12 | Food/achievement farming | manageable | habituation | designed |
| 13 | Exploitable leniency after failure | manageable | leniency is an ablation, not default; agent can't see $u$ | designed |
| 14 | Fast-weight instability | manageable | delta rule, norm bound | designed |
| 15 | Credit assignment through nested loops | manageable | truncation; build loops in stage order | designed |
| 16 | Memory ignored by the world model | manageable | removal test at revisits | designed |
| 17 | Loss of plasticity over training | watch | logged only (Section 10) | watch |
| 18 | Blocked movement breaks naive path integration | manageable | velocity from view shift, not action | designed |

---

## 12. Prior work and what went wrong

| Work | Close to us in | What went wrong or what it teaches | What we do |
|---|---|---|---|
| Yoshida et al. 2024; Horibe et al. 2024 (homeostatic and "mortal" agents) | homeostatic reward, recurrent agents, implicit world models emerging from survival | the world model is implicit and unstructured; can't be inspected; Horibe is a workshop proposal. Homeostatic drive-reduction reward behaves like shaping | explicit structure; negative-drive-level reward with death value |
| Dedieu et al. 2025 (transformer world model, Craftax SOTA) | model-based RL on Crafter | stable tokenizer targets help; imagined data only after the model is good; block teacher forcing cuts drift; strong model-free baseline first | frozen perception; warmup; block teacher forcing; Stage 1 baseline |
| Stanić et al. 2022 (Crafter investigation) | Crafter baselines | memory-less agents used the on-screen inventory as memory; tuned PPO beat DreamerV2 | remove inventory; tune the baseline |
| Active inference agents; dark-room problem | interpretation of homeostasis | a surprise-minimizing agent can hide somewhere predictable; mostly small tasks | implement in RL; basal cost makes hiding starve |
| TEM; grid cells in deep RL; Schaeffer et al. 2022 | torus and structural code | slow training on small worlds; grid-like units emerge only under specific choices, so emergence is weak evidence | test predictions, not emergence |
| Fast weights; Schlag et al. 2021 | weight-based fast memory | plain Hebbian writes saturate and interfere | delta rule |
| ACT, PonderNet | priced halting | sensitive to compute penalty; collapses to minimal compute | minimum thinking; childhood |
| Option-critic and learned options | abstract action tokens | options degenerate to single actions or one option everywhere | explicit criteria for options, learned from replay later |
| Dohare et al. 2024 | long single lives | continual training loses plasticity | log it |
| HRM vs TRM | biologically motivated architecture | the biological parts did not survive ablation | removal test for every component |
| Gopnik 2020 | provisioned childhood | long protected childhood as the solution to explore/exploit | childhood provisioning (H4) |
| Doya 2002; Aston-Jones and Cohen 2005; McGaugh 2004 | emotion as meta-parameters | framework for neuromodulators as learning parameters; arousal strengthens memory | modulation module |

---

## 13. Decisions log

**Decided:**
- Crafter via Craftax-Classic; local view.
- Two tracks; pretraining disclosed; early stages have no pretraining.
- Reward = negative drive level + price-weighted achievement reward + price-weighted curiosity; death value.
- Habituating achievement reward.
- Provisioned childhood with unconditional, gradually weaned subsidy.
- Perception frozen.
- One torus, mappings chosen by utility; position is the first mapping.
- Fast memory in the weights, delta rule, one component per life, lost at death.
- PFC merged into the world model; planning by predicted chains; surprise-triggered replanning; chain length limited by the price.
- Implicit soft attention (priority map), no explicit gaze.
- Modulation (valence, arousal) sets meta-parameters.
- No population search, no cultural channel; death updates slow weights.
- Plasticity: logged, not designed around.

**Reversed (do not reintroduce):** CompressARC-based design; static two-box partition; separate PFC controller; multiple torus modules; key-value memory store; resetting memory per game; egocentric-vs-allocentric for ARC (now moot, Crafter is local view); gaze as action; drive-reduction reward; plain Hebbian writes; cross-context subspace assimilation (parked for Crafter).

---

## 14. Open decisions

1. Search: sampled chains (default) or tree search.
2. Truncation window for gradients through fast writes (start at 32).
3. Which layers get fast components (default: binding layer only).
4. Achievements also restore a little food/drink, or reward only.
5. What a failure spike does beyond replanning (leniency as ablation).
6. Inventory withheld (default) or given as input.
7. Symbolic vs pixels for the organism track long term.
8. Pretraining environments for later stages (must not be Crafter-derived).

## 15. Parked

Second agent and social interaction (after Stage 6); naturalness in animals and networks; cultural inheritance; learning the full gate form; text actions; cross-context assimilation.

---

## 16. Code layout and core functions

```
organism/
  envs/
    craftax_wrappers.py    # body extraction, view stripping, costs, subsidy, habituation, death value
    failure.py             # leaky integrate-and-fire failure unit
  body/
    drive.py               # D(b), price, reward, omega, kappa
    modulation.py          # valence, arousal, meta-parameter multipliers
  models/
    perception.py          # CNN encoder / fixed codebook
    torus.py               # phase update, Fourier features, velocity encoder, router
    fast_memory.py         # low-rank W_f, gate, delta-rule write, read, rank control
    world_model.py         # looped block, h state, heads
    priority.py            # priority map
    heads.py               # local/global values, policy
  planning/
    chains.py              # sampled chains, VOC stopping, replanning
  train/
    ppo.py                 # Stages 1-2
    dyna.py                # Stage 3 on, with warmup
    consolidation.py       # sleep replay and distillation
  eval/
    crafter_score.py
    diagnostics.py         # path integration, loop closure, memory ablation, homology
  configs/                 # one file per stage and sweep
  tests/                   # Stage 0 acceptance tests
```

Core functions (sketches, JAX-style):

```python
def drive(b, b_star, w, p=2.0):
    return jnp.sum(w * (b_star - b) ** p)

def price(b, b_star, w, p=2.0):
    grad = jax.grad(drive)(b, b_star, w, p)
    return jnp.linalg.norm(grad)

def reward(b, lam, r_glob, curiosity, cfg):
    omega = cfg.omega0 / (1.0 + lam / cfg.lam_ref)
    kappa = cfg.kappa0 / (1.0 + lam / cfg.lam_ref)
    return -drive(b, cfg.b_star, cfg.w, cfg.p) + omega * r_glob + kappa * curiosity

def habituated_achievement_reward(events, counts, F0, rho):
    # events: 0/1 per achievement at this step; counts: repeats so far this life
    r = jnp.sum(events * F0 * rho ** counts)
    return r, counts + events

def subsidy(t, s0, T_wean):
    return s0 * jnp.exp(-t / T_wean)          # applied every N_sub steps, unconditionally

def failure_step(u, f, tau, thresh, refractory_left):
    u = u * jnp.exp(-1.0 / tau) + f
    spike = (u >= thresh) & (refractory_left == 0)
    u = jnp.where(spike, 0.0, u)
    return u, spike

def torus_step(theta, delta, W):
    return jnp.mod(theta + W @ delta, 2 * jnp.pi)

def fourier(theta, n_harm=4):
    n = jnp.arange(1, n_harm + 1)
    ang = theta[:, None] * n[None, :]          # (2, n_harm)
    return jnp.concatenate([jnp.cos(ang).ravel(), jnp.sin(ang).ravel()])

def gate(attn, surprise, dV, alpha, beta):
    return attn * surprise * (alpha + beta * jnp.abs(dV))

def delta_write(Wf, Ws, x, phi, m, eta_eff, decay, lam, c_write):
    do_write = m > lam * c_write
    err = x - (Ws + Wf) @ phi
    Wf_new = decay * Wf + eta_eff * m * jnp.outer(err, phi)
    return jnp.where(do_write, Wf_new, decay * Wf)

def modulation(D_prev, D_now, lam, surprise, spike, c):
    valence = D_prev - D_now
    arousal = jax.nn.sigmoid(c[0] * lam + c[1] * surprise + c[2] * spike)
    return valence, arousal
```

`delta_write` above uses a full-rank $W_f$ for clarity; the real version keeps $W_f$ low-rank and handles rank growth and pruning.

---

## 17. References

- Aston-Jones, G. & Cohen, J. D. (2005). An integrative theory of locus coeruleus-norepinephrine function: adaptive gain and optimal performance.
- Dedieu, A., Ortiz, J., et al. (2025). Improving Transformer World Models for Data-Efficient RL. ICML.
- Dohare, S., et al. (2024). Loss of plasticity in deep continual learning. Nature.
- Doya, K. (2002). Metalearning and neuromodulation. Neural Networks.
- Gardner, R. J., et al. (2022). Toroidal topology of population activity in grid cells. Nature.
- Gopnik, A. (2020). Childhood as a solution to explore-exploit tensions. Phil. Trans. R. Soc. B.
- Hafner, D. (2021). Benchmarking the Spectrum of Agent Capabilities (Crafter).
- Horibe, K., et al. (2024). Emergence of Implicit World Models from Mortal Agents. NeurIPS workshop.
- Keramati, M. & Gutkin, B. (2014). Homeostatic reinforcement learning for integrating reward collection and physiological stability. eLife.
- Matthews, M., et al. (2024). Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning. ICML.
- Mattar, M. G. & Daw, N. D. (2018). Prioritized memory access explains planning and hippocampal replay. Nature Neuroscience.
- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences.
- Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations.
- Schaeffer, R., Khona, M. & Fiete, I. (2022). No free lunch from deep learning in neuroscience.
- Schlag, I., Irie, K. & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers.
- Stanić, A., et al. (2022). Learning to generalize with object-centric agents in the open world survival game Crafter.
- Whittington, J. C. R., et al. (2020). The Tolman-Eichenbaum Machine.
- Yoshida, N., Daikoku, T., Nagai, Y. & Kuniyoshi, Y. (2024). Emergence of integrated behaviors through direct optimization for homeostasis. Neural Networks.
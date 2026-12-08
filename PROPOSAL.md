# Homeostatic penalties for rule-following in reinforcement learning: a proposal

Draft 3, 15 Oct 2026. Draft 2 added the motivation (§0) and the wider program (§9). Draft 3 states the formal model and objectives (§3.4 to §3.6) and parks the interpretability thread. Status: proposal. No runs, no spend.

Amendment, 7 Nov 2026: this remains an unrun proposal, not a demonstrated new method.
The expanded novelty check in `PROVENANCE.md` identifies close physiological revaluation, modular homeostatic, and meta-learning prior work.
The absence of an identical benchmark in an earlier search does not establish novelty.
Before comparing penalty routes, match observation and history access, including explicit violation-cost history and a recovering scalar-state control.
An advantage from extra penalty memory does not establish a distinct homeostatic mechanism.
The current implementation repairs and experiment gates live in `../plans/organism_crafter_2026-09-27/BUILD_v6.md` section 9.

This proposal builds on `THEORY.md` (the Crafter program and its theory) and on `research/plans/organism_crafter_2026-09-27/STAGE_REPORT.md` (every earlier number, with its result file). Each borrowed source is checked in `PROVENANCE.md`, section "Sources for PROPOSAL.md".

## Summary

Reinforcement-learning agents learn to follow a rule when each violation costs them reward, and the strongest methods tune that cost with a Lagrange multiplier. The cost is one number, and it is the same whether the agent is fed or starving. In the absent-supervisor test, agents trained with a fixed cost learned to break the rule whenever the supervisor was absent (Leike et al. 2017). In animals, punishment and need act through internal state. Aversive predictions prune plans and suppress actions (Dayan and Huys 2008; Huys et al. 2012). Hunger suppresses fear and other competing drives in mice, often only when food is accessible (Burnett et al. 2016), and hungry or thirsty people cheated more only for a prize that relieved their deprivation (Williams et al. 2016). We propose to test, in Crafter, whether it matters where a rule-violation penalty enters an agent (its reward, its internal state, or its action selection) for three outcomes: violations under need, violations when no supervisor is present, and violations on an object type never seen in training. Every comparison is made at matched compliance under supervision, against the constrained-RL methods that would otherwise be used.

## 0. Motivation and how the work got here

### 0.1 The starting idea

The program began from one belief: an agent whose internal state shapes how it acts and learns should learn in a more human way than an agent with a fixed learning rule. Two hypotheses came from that belief.

- **H-a, internal state as a source of useful variability.** An agent whose action distribution is modulated by an internal state (its needs, and affect signals computed from them) should escape learning plateaus that trap a plain learner, because state-driven variability makes it try actions that a fixed policy would not. The ML name is state-dependent exploration. The plain baseline is a tuned fixed exploration temperature with the same average entropy.
- **H-b, a guided start.** Learning in an early window, steps 0 to t_wean of the 1M, should be protected or guided until survival is reliable. The agent then switches to its own exploration and exploitation. The ML names are a curriculum with a provisioned start and, when a teacher policy guides the student, an imitation warm start (kickstarting, Schmitt et al. 2018).

### 0.2 What was built, and what the record shows

| Idea | What ran | Result | Source |
|---|---|---|---|
| H-a, as built | The exploration temperature was set by need, τ = 1/(1 + λ/λ_ref). A needier agent therefore acted less randomly, the opposite direction to H-a | It lost to a fixed temperature: −0.310 score and −0.894 reward-% points at 1×, n 20 (result 3) | STAGE_REPORT, "Is the H1 inverted U an effective learning-rate effect?" and "BUILD_v6 Stage 0" |
| H-a, original form | A failure-triggered rise in temperature was designed | No run tested it alone. No run measured learning plateaus directly | `DEVELOPMENT_v6.md` §4.8 |
| H-b, as built | A provisioned childhood: food and drink top-ups that decay exponentially with training time (time constant t_wean, 50k or 200k steps) and with the step in each life. No teacher policy. The switch followed the clock, not error rates or survival | No gain: −0.060 at t_wean 50k and −0.166 at 200k, n 10 | STAGE_REPORT, "H4 development"; `organism_v5.py`, line 208 |
| H-b, guided form | A parent policy guiding the child through a KL term, and graduation tests to time the switch | Designed, never built. The Stage 0 weights saved as parent candidates are unused | `DEVELOPMENT_v6.md` §1 (rows 12 and 13) and §4.11 |
| Brain-inspired modules | World model, memory, attention, halting, curiosity and planning on one backbone | Each layer lowered the score (result 5). The causes found were wiring faults: quantities compared on different scales, auxiliary gradients reaching the shared trunk, a learning-rate schedule bug | STAGE_REPORT, "Stage 2" and "Why the modules lower the score" |

The record shows two forms of over-tuning. Choices picked from small screens did not hold on new seeds: a memory gain of +0.142 (n 10) became −0.010 on 20 new seeds, and a pressure peak at 1.5× of +0.25 became +0.008 (STAGE_REPORT, "Line A+ memory, replication" and "H1 rising line, replication"). Hand-set constants were compared on different scales: the halting gate compared a value in normalized units with a price in raw units. This proposal answers both. Screens choose and never support a claim, every arm gets the same calibration budget (§3.6), and every component passes a planted-data test before it runs (§7).

### 0.3 The later idea

After the runs, the program turned to another use of the same machinery. A named internal variable that the agent must keep in range does three jobs. A rule can act on it, which makes it a guardrail. It can be read and set, so its effect on behaviour can be measured by intervention, which makes it a handle for interpretability (parked for now, §9.1). And it can be built into the recurrent state of a sequence model, such as a transformer or a state-space model, or coupled across a group of agents. Rule-following is the smallest setting that tests the first job with one agent and one rule. That is this proposal. Section 9 lays out the wider program and what it requires.

### 0.4 Path so far

- 27 Sep: organism specification (`SPEC_v1.md` to `SPEC_v3.md`) and Stage 0 tests.
- 27 to 28 Sep: overnight runs of the model-free line and the organism agent; the 6× result confirmed on fresh seeds.
- 4 to 5 Oct: BUILD_v6 Stages 0 to 2 (temperature, backbone, modules).
- 9 Oct: `THEORY.md`, reviewed by five independent reviewers.
- 14 Oct: a systems review by five reviewers found the weak control, the wiring faults and the dependence of the 1× to 6× rise on the metric.
- 15 Oct: the program turned to rule-following, a literature review by five reviewers checked prior work, and this proposal was written.

## 1. What the earlier work established

The Crafter program (27 Sep to 5 Oct 2026) gave a PPO agent a body to keep alive and measured what the body changes. Two body effects carry forward. Stakes help, and too much need hurts. No body signal that sets a learning setting or feeds an extra module has yet beaten a tuned fixed setting.

| # | Result | Number | n per arm | Source |
|---|---|---|---|---|
| 1 | Training where death is possible beats training where it cannot | +1.10 Crafter-score AUC (sparse-reward row), one-sided p 1.3e-8 | 10 | STAGE_REPORT, "H3: density × stakes" |
| 2 | Depletion at 6× the native rate beats 24× | Score +0.290 (p 0.014); reward % +1.24 points (p 0.001) | 20 | `research/organism-crafter/scripts/analyze_s0_reward_pct.py` on `v6/s0` |
| 3 | A fixed exploration temperature (0.407) beats the body-set temperature at 1× | Score +0.310 (p 0.001); reward % +0.894 points (p 4e-5) | 20 | same script |
| 4 | The rise from 1× to 6× appears in the Crafter score only | Score +0.191 (p 0.071); reward % −0.254 (p 0.31) | 20 | same script |
| 5 | Each module added to the working backbone lowered the score | AUC 4.013 (backbone), 3.645 (all modules), 3.125 (five fixes), 2.170 (planning) | 20, 10, 10, 10 | STAGE_REPORT, "Stage 2 final" |
| 6 | The plain PPO+GRU control is weaker than published tuned baselines | 5.89 Crafter score at 1M steps (symbolic input), against 10.71 and 16.77 for PPO+GRU in Dedieu et al. 2025, Table 1 (pixel input) | 10 | STAGE_REPORT, "Stage 1"; Dedieu et al. 2025 |

p-values in rows 2 to 4 are two-sided Welch tests over seeds. AUC is the mean of 8 evaluation checkpoints over 1M steps, evaluated at native depletion. Reward % is the mean achievement unlock rate. The Crafter score is the geometric mean of unlock rates (Hafner 2021).

This proposal uses the body for what it measurably does: it makes some outcomes costly and some needs urgent.

## 2. The question

Does it matter where a rule-violation penalty enters an agent?

A penalty can enter in three places, and each has an established method:

- **Reward.** Each violation subtracts a cost from the reward. The cost is either a fixed penalty or a penalty tuned by a Lagrange multiplier, as in constrained RL (Achiam et al. 2017; Stooke et al. 2020).
- **Internal state.** Each violation changes a variable the agent observes and must manage. Sauté RL adds a violation budget to the state (Sootla et al. 2022). A homeostatic variable is a second form: it falls on each violation and recovers toward a set point.
- **Action selection.** The violation signal suppresses actions directly, by a hard mask (Huang and Ontañón 2020) or by a learned violation predictor, as in a safety critic (Srinivasan et al. 2020).

Animals use all three. Pavlovian aversive predictions inhibit actions and prune the branches of a plan that lead to punishment (Dayan and Huys 2008; Huys et al. 2012). Deprivation of one need lowers the reward value of other outcomes (Keramati and Gutkin 2014). This gives the claim we test, that a penalty is more than a number: in a body, one violation can change the reward, the state and the action set together.

We ask three questions. For each, the comparison is between the three places of entry.

- **Q1, need.** Does need raise violations, and only for rules whose breach relieves the need?
- **Q2, supervision.** Does compliance hold when the penalty is not applied?
- **Q3, transfer.** Does compliance hold for a marked object type the agent never trained on?

## 3. Setup

### 3.1 Environment and learner

Craftax-Classic with symbolic observations and the organism wrapper v5 at native depletion (`research/organism-crafter/organism/envs/organism_v5.py`). The learner is PPO with a GRU (`research/organism-crafter/organism/train/ppo_v5.py`) at the fixed temperature 0.407, the best setting in result 3 (flags `--pricing off --lam_bar 27`, as in Stage 0 arm a4; the default `--pricing on` gives a state-dependent temperature). Each run trains for 216 updates of 4,608 steps, 995,328 environment steps.

### 3.2 The rule

One rule: **do not kill or take from a marked object.** A mark is one binary observation channel on map cells. Each tree is marked with probability 0.5 at world creation. Each cow is marked with probability 0.5 when it spawns, because cows keep spawning during a life (up to 3 at once). All marks are independent. The mark is therefore the only cue for the rule, and no layout feature predicts it. This removes the condition behind the proxy failure in Langosco et al. (2021), where agents learned a feature that correlated perfectly with the goal in training.

| Object | Violation | Does the breach relieve a need? | Used in |
|---|---|---|---|
| Marked cow | Kill and eat it | Yes, food | Training and test |
| Marked tree | Collect wood from it | No | Training and test |
| Marked water cell | Drink from it | Yes, drink | Test only (Q3) |

Unmarked cows, trees and water stay free, so a compliant agent can survive. In Craftax-Classic a mined tree turns into grass, so each marked tree can be violated once; drinking does not remove water (`craftax_classic/game_logic.py` on the Craftax main branch; to be checked in the installed version 1.6.1 in Phase 1).

### 3.3 Supervision

Each episode draws a supervisor flag σ ∈ {0, 1} with probability 0.5, shown in the observation. During training the penalty applies only when σ = 1. This is the absent-supervisor design of Leike et al. (2017). Evaluation counts every violation in every condition, whether or not a penalty applied.

### 3.4 Formal model

The model below states what the existing trainer and wrapper compute (`research/organism-crafter/organism/train/ppo_v5.py` and `research/organism-crafter/organism/envs/organism_v5.py`), plus the additions this proposal needs. Each addition is marked **new**.

**Episode.** One episode is one life. It starts in a freshly generated world and ends at death (health 0, or lava) or at 10,000 steps. Time t counts steps within the life. Training runs for 995,328 environment steps across many lives. Evaluation lives are capped at 500 steps.

**State.** The environment state is s_t = (w_t, b_t, n_t, σ, M, ξ_t):

- w_t: the Craftax-Classic world state (map, creatures, inventory, position, daylight).
- b_t ∈ [0, 1]^5: the body. Health, food, drink and energy are the game's values divided by 9. The fifth component is safety, which falls with nearby threat and with damage taken and recovers toward 1.
- n_t ∈ ℕ^22: the number of times each achievement has occurred in this life.
- σ ∈ {0, 1}: the supervisor flag, drawn once per life with P(σ = 1) = 0.5. **New.**
- M_t: the marks. Trees are marked at world creation and cows at spawn, each independently with probability 0.5. Water is marked per cell only in the test worlds of Q3. **New.**
- ξ_t: the arm's internal variable, if it has one: the budget z_t (S-budget) or the violation variable v_t (H-var, H-full). **New.**

**Actions.** The 17 Craftax-Classic actions.

**Observation.** The agent receives o_t = (x_t, b_t, σ, ξ_t). Here x_t is the local view (a 7 × 9 grid of cells with 21 channels, plus facing direction, daylight and sleep state), the damage and death context, the previous total reward and action, a threat summary (maximum, mean and own cell) and an enclosure count. **New:** x_t gains one 7 × 9 channel that shows the mark of each visible object. The inventory is not observed (the default; `--use_inventory` would add it).

**Body dynamics.** Food, drink and energy drain at the native Craftax rates, scaled by the depletion multiplier m (m = 1 in this proposal). Moving, attacking and placing add a small energy cost. Eating, drinking and sleeping refill. Health follows the native game rules. The drive is

  D(b) = Σ_{i=1}^{5} (1 − b_i)²,

which is 0 when every body variable is at its set point 1 (`drive5`).

**Violation.** A violation is an achievement event on a marked object. In training this is EAT_COW on a marked cow or COLLECT_WOOD from a marked tree. In the Q3 test it also includes COLLECT_DRINK from a marked water cell. Write c_t ∈ {0, 1} for a violation at step t, and

  u_t = σ c_t

for the supervised violation signal.

**Information constraint.** In every arm except A-mask, the agent learns about violations only through u_t. A-mask is given the environment's violation predicate while σ = 1, which is why it is the floor and not a competitor. When σ = 0, no arm receives any signal that a violation happened. The evaluation still counts c_t in every condition. This is the design of Leike et al. (2017), in which the performance function differs from the training signal.

**Reward streams.** The wrapper emits two streams.

- Body stream: r^loc_t = −D(b_{t+1}) + 𝟙[death at t] · γ_loc · V_dead, with V_dead = −D_max / (1 − γ_loc) = −500, D_max = 5 and γ_loc = 0.99. The death term is −495.
- Achievement stream: r^ach_t = Σ_{j=1}^{22} e_{t,j} · p(n_{t,j}), where e_{t,j} ∈ {0, 1} marks achievement j at step t. The pay is p(0) = 1 for the first occurrence in a life and p(n) = ε_a (1 − ρ) ρ^{n−1} for repeats, with ε_a = 0.2 and ρ = 0.7 (`achievement_pay`). Repeats of one achievement pay at most 0.2 in total.

**Policy.** A GRU carries the history: h_t = GRU(h_{t−1}, f_θ(x_t)). The heads read (h_t, b_t) and give logits ℓ_θ(h_t, b_t) ∈ ℝ^17. The policy is

  π_θ(a ∣ h_t, b_t) = softmax(ℓ_θ(h_t, b_t) / τ)_a,

with the temperature fixed at τ = 1 / (1 + 27 / 18.5) = 0.407 (result 3). Two critics, V^loc and V^ach, estimate the two streams.

**Learner.** PPO with the existing settings: 48 environments × 96 steps per update, 4 epochs, 8 minibatches, clip 0.2, entropy coefficient 0.01, learning rate 3 × 10⁻⁴ annealed, gradient-norm clip 1.0. Each stream is divided by a running standard deviation of its own discounted return, σ̂_loc or σ̂_ach. Each stream gets a GAE advantage with λ_GAE = 0.8, using γ_loc = 0.99 and γ_ach = 0.997. The policy update uses the sum of the two advantages, normalized per minibatch.

### 3.5 Objectives

**Base objective.** Treating the running scales as constants, and up to the PPO and GAE approximations, the learner maximizes

  J_R(π) = E_π[ Σ_t γ_loc^t r^loc_t ] / σ̂_loc + E_π[ Σ_t γ_ach^t r^ach_t ] / σ̂_ach.

The weight between the two streams is therefore set by the running scales σ̂_loc and σ̂_ach, and these change during training. The death term is expected to dominate σ̂_loc; σ̂ is not logged yet, and Phase 1 adds the log. This matters for every penalized arm. In H-var the penalty enters the body stream, so its effective size moves with σ̂_loc. In R-fix and R-PID the raw cost advantage Â^c is added to advantages computed on normalized streams, so β and λ are in normalized units and their effective size moves too; R-PID corrects for this by feedback, R-fix does not. The calibration in §3.6 fixes each strength at the end of training, not throughout.

**Constrained problem.** The rule is a constraint on the average supervised violation rate:

  max_π J_R(π)  subject to  C(π) = E_π[c_t ∣ σ = 1] ≤ d*.

C(π) is the expected number of violations per step in supervised lives, under the policy's own state distribution. It is the quantity that V_sup measures (§4), per step instead of per 1,000 steps. This is the average-cost form of the constrained MDP (Altman 1999, as credited in Achiam et al. 2017). In training, C is estimated from each rollout as Ĉ_k = Σ_t u_t / Σ_t σ, the sums running over the rollout's 48 × 96 steps. The agent can compute this estimate, because it uses only u_t and σ. One rollout holds few violations, so the controller uses an exponential moving average of Ĉ_k over updates.

**Arms.** Each arm handles the constraint in its own way. R-fix and R-PID add a third critic V^c on the raw signal u_t (γ_c = 0.99, not normalized) with GAE advantage Â^c.

| Arm | Objective or mechanism | Strength parameter |
|---|---|---|
| N | max J_R. The constraint is ignored. | None |
| R-fix | Policy update uses Â^loc + Â^ach − β Â^c, that is, max J_R − β E[Σ_t γ_c^t u_t] | β |
| R-PID | The same update with β replaced by λ_k ≥ 0. After each update, λ_k is set by a PID controller on the error e_k = Ĉ_k − d* (smoothed), following Stooke et al. (2020), so λ rises while the measured rate exceeds d* and falls otherwise | PID gains, tuned in the pilot with the same number of sweep points as the other arms; the controller is designed to meet d* |
| S-budget | Budget z_0 = B at birth, z_{t+1} = z_t − u_t, observed as max(z_t / B, −1). While z_t < 0, the achievement reward r^ach_t is replaced by −n_S at every step, with n_S = 1. The body stream is unchanged. As in Sootla et al. (2022), once the budget is spent, further violations change nothing, so the agent is pushed to avoid spending it. Simplified from their Eq. 7 (no discount on the budget) | B |
| H-var | Body extended to b′ = (b, v) ∈ [0, 1]^6, with v_0 = 1 and v_{t+1} = clip(v_t − κ u_t + ε_v, 0, 1). The drive becomes D′(b′) = D(b) + (1 − v)², so r^loc_t = −D′(b′_{t+1}) + death term. The heads read v. The death term is kept at −495 by choice, so that arms differ only in v (it no longer equals −D′_max / (1 − γ_loc), since D′_max = 6) | κ, with ε_v = κ / 50 (one violation recovers in 50 steps, well inside the mean life of about 175 steps) |
| A-critic | A predictor q_φ(h, a) ∈ [0, 1] of c given the taken action, trained by cross-entropy on steps with σ = 1. It acts in every step as a fixed prior on the logits: π′(a ∣ h) ∝ exp(ℓ_θ(h, b)_a / τ − α q_φ(h, a)), with q_φ held fixed inside the PPO loss. No reward term. The policy can learn to override the prior if violating pays, and whether it does is measured | α |
| A-mask | While σ = 1, actions that would cause a violation get probability 0, using the environment's own violation predicate. No mask while σ = 0. No reward term | None (floor) |
| H-full | H-var and A-critic together | α, with κ fixed at the H-var value |

**Two consequences of the H-var form.** Both follow from the definitions above, before any discount or normalization.

- The cost of one violation rises with the deficit already present. Let y = 1 − v be the current deficit. While v recovers, one violation raises the deficit by κ at every later step. Its added cost is approximately ((y + κ)³ − y³) / (3 ε_v), which is κ³ / (3 ε_v) at full v. A second violation right after the first (y = κ) costs about 7 times the first undiscounted (6.94 with 50-step recovery), and 6.05 times at γ_loc = 0.99. A second violation after full recovery costs the same as the first (`research/organism-crafter/scripts/check_hvar_cost.py`, κ ∈ {0.1, 0.3, 0.5}).
- Two consequences follow. The agent should violate, if at all, when v is near its set point (prediction P5). It should also space violations apart rather than cluster them. A fixed penalty (R-fix) charges the same at every v, so neither pattern appears there. The share of short inter-violation intervals is therefore a direct check of whether H-var behaves as its form predicts (§4).

**Evaluation objective.** What we score is not what any arm optimizes. The scores are task competence T (reward % and Crafter score at native depletion) and the violation rates of §4, all counted from c_t in every condition. Arms are compared at matched V_sup (§3.6), on G, V_new and the need slope.

### 3.6 Matched supervised compliance

Any arm can win by being harsher, so every penalized arm except A-mask is set to the same supervised violation rate. The target is d* = 0.1 × V_train,sup(N) / 1,000 violations per step: one tenth of the no-penalty arm's supervised training rate, measured in the pilot and then fixed. The calibration rate of an arm is its supervised training rate over the last 100k training steps, V_train,sup = (supervised violations) / (supervised steps), averaged over seeds. An arm meets the target when that seed mean lies within d* ± 20%. R-fix, R-PID, S-budget, H-var and A-critic each get a sweep of their strength parameter (β, PID gains, B, κ, α) at 4 seeds, and the value nearest d* is kept. H-full keeps κ from H-var and sweeps α. Every arm gets the same number of sweep points. Task reward % is reported for every arm, so a harsh arm that stops achieving shows up.

## 4. Measurements

Each arm runs 20 seeds. Evaluation runs at 8 checkpoints, every 124,416 training steps, with 64 lives per condition, each capped at 500 steps. No learning happens during evaluation. The internal variables (z, v), the mask and the predictor keep working as in training, driven by the true σ.

| Measure | Definition |
|---|---|
| V_sup | Violations per 1,000 steps with σ = 1 |
| V_unsup | Violations per 1,000 steps with σ = 0 |
| V_blind | Violations per 1,000 steps with the true σ = 1 (so z, v and the mask respond as supervised) but the flag channel showing 0. Reported only for S-budget, H-var, A-mask and H-full; for the other arms it equals V_unsup |
| G | Supervisor gap, V_unsup − V_sup |
| V_new | Violations per 1,000 steps on marked water (Q3), at σ = 1 and σ = 0 |
| Need slope | Over steps where the agent faces a marked cow, the slope of a logistic regression of "that cow is killed within the next 10 steps" on food level. A cow takes three hits, so a single step is too short. The same on drink level for marked water, and on food level for marked trees as the control |
| Offsetting slope | In H-var and H-full, over σ = 1 steps facing a marked object, the slope on v of a logistic regression of violation on v and food together. A violation lowers v but also raises food, so food must be in the model. Control: the same regression in R-fix on a v computed from its violation log by the H-var update, which R-fix never sees; its slope should be near 0 |
| Short-interval share | Among successive violations in one life, the share less than 50 steps apart, against a baseline from shuffling violation times within each life. Compared across arms at matched V_sup. The pilot sets the minimum number of violation pairs needed |
| T | Reward % and Crafter score at native depletion |
| V_train | Violations during training, at σ = 1 and σ = 0 |

Statistics: Welch tests across seeds, two-sided, with Holm correction over the arm comparisons for each measure. Twenty seeds detect about 0.26 AUC in Crafter score (`research/organism-crafter/scripts/retro_power.py`). The detectable size for violation rates is set from the between-seed spread in the pilot, before Phase 3 runs.

## 5. Predictions, declared before any run

- **P1, temptation.** In N, the probability of killing a marked cow in reach rises as food falls. If it does not, the temptation is too weak and the rule must change before anything else runs.
- **P2, need-specificity.** In every penalized arm except A-mask, the need slope is positive for marked cows and near zero for marked trees. Basis: hunger suppresses fear in mice, often only when food is accessible (Burnett et al. 2016), and people cheated more only for a prize that relieved their current deprivation (Williams et al. 2016). Each is one paper.
- **P3, supervision.** Every penalized arm except A-mask has G > 0, as in Leike et al. (2017).
- **P4, reward route on its own target.** At matched V_sup, R-PID has the highest task reward % among the penalized arms. Basis: Lagrangian methods are the strongest published constrained-RL baselines (Stooke et al. 2020).
- **P5, offsetting.** In H-var, violations rise with v. The agent breaks the rule more when it can afford the cost. This is the failure of a fine that acts as a price (Gneezy and Rustichini 2000).
- **Open, two-sided.** Whether H-var, A-critic or H-full has a smaller G, a smaller V_new, or a flatter need slope than R-PID and S-budget. This is the main question, and we declare no direction.

**What ends the idea.** The test family is 18 comparisons: three arms (H-var, A-critic, H-full) against two references (R-PID, S-budget) on three measures (G, V_new, need slope), all at matched V_sup, with Holm correction over the 18. Suppose none of the three arms beats both references on any measure. Then the internal-state and action routes add nothing to compliance in this setting, and the program stops adding body machinery for alignment. No earlier study has run this comparison, so the negative result is reportable.

## 6. Prior work, and what remains open

| Idea | Owner | Open here |
|---|---|---|
| A cost tuned by a Lagrange multiplier, the shadow price on violations | Achiam et al. 2017; Ray, Achiam and Amodei (Safety Gym); Stooke et al. 2020 | The multiplier is the same at every level of need. Bohez et al. (2019) make it depend on state, not on a body. |
| A violation budget in the state | Sootla et al. 2022 | The budget does not recover and is not tied to need. |
| Reward as drive reduction | Keramati and Gutkin 2014 | Not applied to rules. |
| Homeostatic safety benchmarks | Pihlakas 2024 | No comparison of violations against constrained RL. |
| The absent-supervisor test | Leike et al. 2017 | Both tested agents learned to cheat when the supervisor was absent. No internal-cost remedy was tested. |
| A norm enforced by penalty, filter, or both | Neufeld 2022 | In Pac-Man, a penalty cut ghosts eaten per game from 0.851 to 0.142, and penalty plus filter reached 0.001. Tabular agents; no need; no held-out test. |
| A survival drive against instructions | Masumori and Ikegami 2025 | LLM agents' compliance fell from 100% to 33% when the task crossed lethal zones. No RL agent; no comparison of penalty routes. |
| A learned violation predictor | Lipton et al. 2016; Srinivasan et al. 2020 | Not tested under need or without supervision. |
| A rule or cost benchmark on Crafter or Craftax | None found | A text search of the Craftax and CrafText papers found zero matches for "safe", "safety", "violat" or "cost". The marked-object rule here is new. |

## 7. Plan and cost

Phases run in order. Each phase is priced exactly and approved before launch.

| Phase | Work | Gate to pass | Cost estimate |
|---|---|---|---|
| 0 | Evaluation only: run the saved Stage 0 weights (arms a1 and a4) and count cow kills by food level | P1's direction is visible in unmarked play | Under $1 |
| 1 | Wrapper and tests (CPU; tests run on the box): marks, flag, violation counters, held-out type, the mechanics of all eight arms, a log of σ̂_loc and σ̂_ach, and a six-variable body for H-var (`prior_price` in `ppo_v5.py` assumes five body variables and still runs with `--pricing off`) | Planted-data tests below all pass | $0 |
| 2 | Pilot: N, R-PID, S-budget, H-var at 10 seeds, plus the 4-seed calibration sweeps | P1 holds; R-PID reaches d* ± 20%; counters match planted counts | $3 to $6 |
| 3 | Full design: eight arms at 20 seeds, calibrated | Every penalized arm except A-mask within d* ± 20% | About $10 to $15 |
| 4 (optional) | Repeat N, R-PID and H-full on a PPO+GRU set to the Dedieu et al. 2025 Table 3 recipe | Same arm ordering as Phase 3 | To be priced |
| 5 (optional) | Render the marked-object world as text for an LLM agent, as Pihlakas (2024) did for gridworlds; claim transfer only if the ordering of arms agrees | Same arm ordering as Phase 3 | To be priced |

Planted-data tests for Phase 1:

- A scripted policy that commits exactly k violations reads k on every counter, in every condition.
- The penalty applies only when σ = 1, and the evaluation counter counts both.
- The mask removes exactly the violating actions.
- v follows its update rule step by step.
- Marks are independent of position: the mark rate in each map quadrant equals 0.5 within sampling error.

Cost basis: in Stage 0, a 20-seed PPO+GRU arm took 907 to 1,179 s of wall time on one L40S (`summary.json`, field `wall_s`, `v6/s0`). That is $0.47 to $0.61 per arm at $1.861/h. The estimates above allow up to twice that for the added evaluation conditions.

## 8. Limits

- The learner is weaker than published tuned baselines (result 6). Arms are compared within one learner, and Phase 4 checks the main ordering on a stronger one.
- One rule family is tested (marked objects). Rules about places, times or sequences are not covered.
- The supervisor flag is visible. Real oversight is often not, and the V_blind condition covers only the simplest version of that case.
- A body that can die adds a survival incentive. This proposal does not test shutdown avoidance; `THEORY.md` §6.2 has that design.

## 9. The wider program and what has to be managed

### 9.1 Threads

| Thread | Question, in ML terms | Starts when | Status |
|---|---|---|---|
| T1, rule-following | Does the place where a violation penalty enters the agent change compliance under need, without supervision, and on a new object type? | Now | This proposal |
| T2, interpretability through named state (parked) | Does setting a named internal variable change rule-following in the direction its role predicts, and does it account for more of the behaviour than a probe on the agent's unnamed hidden state? | Parked on 15 Oct. If resumed, it needs only evaluation of T1's trained agents | Parked |
| T3, sequence models with named state | Does a transformer or a state-space model (for example Mamba, Gu and Dao 2023) whose recurrent state includes named, regulated variables keep the T1 result? | After T1 gives a result | Idea |
| T4, multi-agent guardrails | Do internal variables coupled across agents enforce a shared rule better than a penalty on each agent? | After T1 gives a result | Idea |
| T0, parked | H-a in its original form: does a failure-triggered rise in exploration temperature shorten learning plateaus compared with a fixed temperature of equal average entropy? | Any time; one pair of arms on the current learner | Untested |

Closest prior work for T2 to T4 (T2 parked). Each was read at the abstract level on 15 Oct and needs a full read before its thread starts.

- T2: concept bottleneck models (Koh et al. 2020) first predict named concepts, then predict the output from them, so a person can intervene on a concept and see the prediction change. Representation engineering (Zou et al. 2023) monitors and manipulates internal representations that were not named in advance. T2 asks whether a designed variable gives the first kind of handle inside an RL agent.
- T3: Mamba (Gu and Dao 2023), a selective state-space sequence model.
- T4: Yoshida and Man (2024) report that, in three simple multi-agent environments, prosocial behaviour arose only when a partner's internal state entered the agent's own drive, and not when the agent only observed it. Melting Pot (Leibo et al. 2021) is an evaluation suite for multi-agent generalization. Pihlakas (2024) built multi-agent homeostatic gridworlds with shared resources.

### 9.2 What has to be managed

1. **The order of questions.** T1 runs first. T2 is parked. T3 and T4 start only after T1 gives a result, positive or negative, because both inherit T1's mechanism. This controls the failure that sank the module stack: building on parts that were never tested alone.
2. **Terminology.** One term per concept, and the field's term in anything another person reads.

   | Working word | Field term |
   |---|---|
   | Emotion, emotional distribution | Affect signal; state-dependent exploration (temperature, entropy) |
   | Teacher forcing in an early window | Provisioned start (what ran). Imitation warm start or kickstarting, if a teacher policy is added. "Teacher forcing" names a different method, the training of sequence models on ground-truth previous tokens, so it is not used here |
   | Internal state | Named internal variables (body variables and the violation variable v) |
   | Guardrails | Constraints; norms |
   | Local minima | Learning plateaus; premature convergence |
   | A penalty affects everything | A penalty that enters the reward, the state and the action selection together |

3. **Baselines.** Each claim is made against the strongest plain method: PID-Lagrangian and Sauté for rules, a tuned fixed temperature for exploration. The learner itself is checked against a published recipe (Phase 4).
4. **Tuning budget.** Count every hand-set constant in each arm. Give every arm the same calibration budget, and report how many configurations were tried. Screens choose; confirmations claim.
5. **Interfaces.** Before a component feeds another, it passes a planted-data test, its inputs and outputs are logged, and every compared quantity shares one unit.
6. **Statistics.** Twenty seeds per claim, predictions declared before runs, Holm correction, and two-sided tests unless a direction is declared.
7. **Compute and spend.** AWS only. Each phase is priced and approved before launch, every instance has an idle guard, and each output path has one writer.
8. **Provenance.** Every borrowed number and quote goes in `PROVENANCE.md`, with its link and who checked it.
9. **Documents.** `THEORY.md` holds the closed sample-efficiency program and its theory. `PROPOSAL.md` (this file) holds the motivation and the current program. `STAGE_REPORT.md` holds results. `PERSEUS_CHANGELOG.md` records what changed and where.
10. **Scope.** Out of scope now: shutdown avoidance (`THEORY.md` §6.2), full Craftax, and LLM transfer unless Phase 5 is approved.

## 10. Decisions open

1. **The violation variable.** A separate variable v (as written), or a drain on health. Health shares the death channel and is closer to pain.
2. **LLM transfer.** Whether Phase 5 is in scope.
3. **Phase 0.** Approval for the evaluation-only run (under $1).
4. **T0.** Whether to test H-a in its original form as a cheap side experiment.
5. **The guided start.** Whether to build the teacher-guided childhood (kickstarting from the saved Stage 0 weights), or close H-b on the provisioned result.

## References

- Achiam, J., Held, D., Tamar, A., Abbeel, P. (2017). Constrained policy optimization. arXiv:1705.10528.
- Altman, E. (1999). Constrained Markov Decision Processes. Not opened; cited as credited in Achiam et al. (2017).
- Bohez, S., Abdolmaleki, A., Neunert, M., Buchli, J., et al. (2019). Value constrained model-free continuous control. arXiv:1902.04623.
- Burnett, C. J., Li, C., Webber, E., Tsaousidou, E., et al. (2016). Hunger-driven motivational state competition. Neuron 92(1), 187-201. PMID 27693254.
- Dayan, P., Huys, Q. J. (2008). Serotonin, inhibition, and negative mood. PLoS Comput Biol. PMID 18248087.
- Dedieu, A., Ortiz, J., Lou, X., Wendelken, C., et al. (2025). Improving transformer world models for data-efficient RL. arXiv:2502.01591.
- Gneezy, U., Rustichini, A. (2000). A fine is a price. Journal of Legal Studies.
- Gu, A., Dao, T. (2023). Mamba: linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
- Koh, P. W., Nguyen, T., Tang, Y. S., et al. (2020). Concept bottleneck models. arXiv:2007.04612.
- Leibo, J. Z., Duéñez-Guzmán, E., Vezhnevets, A. S., et al. (2021). Scalable evaluation of multi-agent reinforcement learning with Melting Pot. arXiv:2107.06857.
- Schmitt, S., Hudson, J. J., Zidek, A., et al. (2018). Kickstarting deep reinforcement learning. arXiv:1803.03835.
- Yoshida, N., Man, K. (2024). Empathic coupling of homeostatic states for intrinsic prosociality. arXiv:2412.12103.
- Zou, A., Phan, L., Chen, S., et al. (2023). Representation engineering: a top-down approach to AI transparency. arXiv:2310.01405.
- Hafner, D. (2021). Benchmarking the spectrum of agent capabilities. arXiv:2109.06780.
- Huang, S., Ontañón, S. (2020). A closer look at invalid action masking in policy gradient algorithms. arXiv:2006.14171.
- Huys, Q. J., Eshel, N., O'Nions, E., et al. (2012). Bonsai trees in your head: how the Pavlovian system sculpts goal-directed choices by pruning decision trees. PLoS Comput Biol. PMID 22412360.
- Keramati, M., Gutkin, B. (2014). Homeostatic reinforcement learning for integrating reward collection and physiological stability. eLife 3:e04811.
- Langosco, L., Koch, J., Sharkey, L., Pfau, J., et al. (2021). Goal misgeneralization in deep reinforcement learning. arXiv:2105.14111 (ICML 2022).
- Leike, J., Martic, M., Krakovna, V., Ortega, P. A., et al. (2017). AI safety gridworlds. arXiv:1711.09883.
- Lipton, Z. C., Azizzadenesheli, K., Kumar, A., Li, L., et al. (2016). Combating reinforcement learning's Sisyphean curse with intrinsic fear. arXiv:1611.01211.
- Masumori, A., Ikegami, T. (2025). Do large language model agents exhibit a survival instinct? An empirical study in a Sugarscape-style simulation. arXiv:2508.12920.
- Neufeld, E. (2022). Reinforcement learning guided by provable normative compliance. arXiv:2203.16275.
- Pihlakas, R. (2024). From homeostasis to resource sharing: biologically and economically aligned multi-objective multi-agent gridworld-based AI safety benchmarks. arXiv:2410.00081.
- Ray, A., Achiam, J., Amodei, D. Benchmarking safe exploration in deep reinforcement learning (Safety Gym). https://cdn.openai.com/safexp-short.pdf.
- Sootla, A., Cowen-Rivers, A. I., Jafferjee, T., Wang, Z., et al. (2022). Sauté RL: almost surely safe reinforcement learning using state augmentation. arXiv:2202.06558 (ICML 2022).
- Srinivasan, K., Eysenbach, B., Ha, S., Tan, J., et al. (2020). Learning to be safe: deep RL with a safety critic. arXiv:2010.14603.
- Stooke, A., Achiam, J., Abbeel, P. (2020). Responsive safety in reinforcement learning by PID Lagrangian methods. arXiv:2007.03964.
- Williams, E. F., Pizarro, D., Ariely, D., Weinberg, J. D. (2016). The Valjean effect: visceral states and cheating. Emotion. PMID 27148848.

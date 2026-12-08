# Why the organism's modules lower the score, and a theory for when they can help

5 Oct 2026. Inputs: Stage 2 results and logs (`STAGE_REPORT.md`, "Stage 2 final" and "log analysis"), the wiring audit (`checks/wiring_audit_2026-10-04.md`), the code (`research/organism-crafter`). No new runs.

Status labels: **measured** (a logged number), **code** (read in the code), **inferred** (a reasoned step that no run has tested).

---

## 1. What we know

| Arm | AUC at (1, 1) | n |
|---|---|---|
| ctrl (PPO + GRU) | 3.972 | 20 |
| B (organism network, no modules) | 4.013 | 20 |
| F0 (+ all modules) | 3.645 | 10 |
| F1 (+ five fixes) | 3.125 | 10 |
| F2 (+ planning) | 2.170 | 10 |

B ties PPO. Each module layer lowers the score. Deaths do not explain F0 or F1: lifespan (about 182 steps) and death causes match B. The loss is in the harder achievements.

The one homeostatic gain we have is from Stage 0: 6× need pressure beats 1× and 24× (+0.19 and +0.29, 20 seeds). About 75% of that rise goes through the exploration temperature, a meta-parameter, not through the reward itself.

---

## 2. Five mechanisms

### M1. Halting decides on noise (code + measured)

- The halting head `eta` is trained to predict `V(loop 2) − V(loop 1)` (`organism_agent.py`, `eta_l`). Both value readouts regress the same target, so the difference it learns to predict has an expected value near zero.
- The agent halts when `eta ≤ price_loop`. `price_loop` is raw price × 0.002; `eta` is in normalized value units. The two sides are on different scales.
- Measured: the share of steps that use loop 2 is 0.51 at update 0 and stays between 0.40 and 0.59 in every F arm and seed. The decision never learns.
- Effect: each step's policy comes from a random depth. Most steps use one loop, where the pre-LayerNorm also removes the attention gain. B always uses two loops.
- The deeper fault: the target is the change in a value *estimate*, not the change in *decision quality*. A second loop is worth paying for only if it changes the action for the better.

### M2. Curiosity changes the objective (measured + inferred)

- In F1 and F2, the curiosity signal averages 0.999 per step, and its controller holds it at 30% of the extrinsic return. A near-constant bonus per step is an alive bonus.
- An additive bonus that is not potential-based changes which policy is optimal. The agent is then optimized partly for something other than achievements. The harder achievements fall from B to F1 (18% → 6% and 12% → 3% late in training).

### M3. Inputs that start uninformative and keep drifting (code + inferred)

- Attention, memory features, arousal and the price enter the policy as inputs. At the start they carry no task information; then they change as their own learners train.
- The policy learns on a moving input distribution, and gains nothing in information: through the flat-view path it already sees everything PPO sees.
- Arousal also scales the loss weight (1 to 1.5) and attention sharpness. In F0 it sits at 0.69 against 0.30 when off, so it reweights learning without a measured target.

### M4. Planning trusts a weak model (measured + inferred)

- One-step accuracy is about 0.69. Over a 4-step imagined chain, the chance that every step is right is about 0.69⁴ ≈ 0.23 (assuming independent errors).
- 24% of actions came from plans by the end of F2, and a distillation loss trains the policy to copy them. Episodes end 27% more often, lifespan falls by 16 steps, and the curve falls from 2.56 at 500k to 1.74 at 1M.

### M5. Shared trunk, more claimants (code + inferred)

- With `grad_split`, the auxiliary losses (loop closure, attention target, extra value heads) add their own clipped gradient, up to norm 1, to the trunk at every step. The policy shares that trunk.
- No run has measured how much this costs.

### The common cause

Each module was added because the brain has one, and each emits its signal whether or not the signal is good yet. On Crafter at 1M steps, the PPO learner with the flat view is not short of information. A module can only help through one of three channels:

1. information the policy cannot get otherwise;
2. a better exploration distribution;
3. better learning dynamics: step size, temperature, discount, credit assignment.

Our modules mostly add drifting inputs and extra reward terms. Those are channels where they can cost a lot and gain little. The one result that worked (need pressure) went through channel 3, via temperature.

---

## 3. A theory that fits the evidence

All concepts below are established. None is coined here. Citations are marked [verify]: they are to be checked against the primary source and recorded in a provenance file before any external use.

**Claim.** Homeostasis should set *how* the agent learns and computes, not add to *what* it is paid. Each internal signal must do one of two things:

- **(a)** carry information the policy cannot get otherwise; or
- **(b)** drive a controller of a meta-parameter that has a measurable target.

When an internal signal enters the reward, it must be potential-based shaping.

Grounding:

- **Neuromodulators as meta-parameter controllers** (Doya 2002, Neural Networks [verify]): dopamine, serotonin, noradrenaline and acetylcholine map to the TD error, discount, inverse temperature and learning rate. Our Stage 0 temperature result fits this.
- **Homeostatic reinforcement learning** (Keramati & Gutkin 2014, eLife [verify]): reward is the reduction in drive, D(h_t) − D(h_{t+1}), not the drive level. Our environment pays −D, the level.
- **Potential-based reward shaping** (Ng, Harada & Russell 1999, ICML [verify]): F = γΦ(s′) − Φ(s) leaves the optimal policy unchanged. With Φ = −D, drive reduction is a potential-based term, so the body signal could guide learning without changing what is optimal for achievements.
- **Value of computation / rational metareasoning** (Russell & Wefald 1991 [verify]; Lieder & Griffiths 2020, resource-rational analysis [verify]): compute only while the expected improvement in the decision exceeds the cost, both in the same units. This replaces the M1 halting rule.
- **Model trust in model-based RL** (Janner et al. 2019, MBPO [verify]): use short model rollouts, only where the model is accurate. Ensemble disagreement, which we already compute, is the standard signal for this. It belongs in the planning gate, not in the reward.

### Design rules that follow

| Rule | Replaces | Mechanism fixed |
|---|---|---|
| R1. Body reward = drive reduction (potential-based), not drive level | r_loc = −D | M2-type objective drift from the body stream |
| R2. Curiosity and arousal drive controllers (temperature, learning rate) with explicit targets; they are not reward terms | κ·I in the reward; arousal-weighted loss | M2, M3 |
| R3. Halting and planning are bought at their value of computation: the expected advantage gain of the changed action minus the cost, in the same units | `eta ≤ price_loop` on a value-estimate difference | M1 |
| R4. Plan only where ensemble disagreement is low, with horizon 1–2 | accuracy floor, horizon up to 4 | M4 |
| R5. Admission rule: a module joins only if its signal passes a function test at the time it is consumed, and adding it to B does not lower AUC (10-seed screen, 20-seed confirmation) | build-all-then-test | the build order |

### What would show the theory is wrong

- R1: drive reduction scores lower than drive level at 6× pressure. In that case the level term is doing useful work as a survival incentive, and the potential-based argument does not carry over.
- R2: a temperature controller driven by need scores no higher than fixed temperature 0.407. In that case Stage 0's mediation does not generalize.
- R3: value-of-computation halting does not beat "always two loops" (B). In that case depth control has no value at this scale, and halting should be dropped.

---

## 4. Experiments, cheapest first (each priced and approved before launch)

| # | Test | Contrast | Prediction | Cost |
|---|---|---|---|---|
| E0 | F0 saved weights acting with two loops forced (evaluation only) | F0 as trained | AUC rises if acting depth explains part of F0 − B | under $1 |
| E1 | B + need-driven temperature controller (target entropy) | B | ≥ B; > B at 6× pressure | about $8 |
| E2 | B + drive-reduction body reward | B (drive level) | ≥ B | about $8 |
| E3 | B + halting by value of computation | B | ≥ B, with fewer loops used | about $8 |
| E4 | B + planning gated by ensemble disagreement, horizon 2 | B | ≥ B; planned share falls where disagreement is high | about $8 |

10 seeds each as a screen; a winner is confirmed at 20 seeds. Costs use the measured 220–280 min per 10-seed block at $1.861/h.

**Novelty check needed before any claim.** Whether need-driven control of meta-parameters in deep RL on Crafter is already published must be searched first (`verified-research`).

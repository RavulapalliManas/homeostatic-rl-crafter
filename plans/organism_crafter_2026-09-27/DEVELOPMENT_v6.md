# Development as the build order: wiring the life cycle into the organism

29 Sep 2026. Status: design proposal for Manas's review. Nothing here is built or run.

Inputs: `SPEC_v1.md` to `SPEC_v5.md`, `SYSTEM_MAP.md` (module map and broken links L1–L16), `STAGE_REPORT.md` (results). Literature sources are in section 9, each verified against its primary page (`checks/provenance_development_v6.md`).

---

## 0. The idea

The organism is interdependent by design. Planning needs an accurate world model. Memory needs attention that finds what matters. The price needs a precise value function. A learner that starts from random weights trains all of them at once, so every consumer starts on unreliable input.

Development is the order that makes each part's input reliable before its consumer switches on. Pretraining is the first stage of that order. SPEC_v1 already said so: the organism "is pretrained to adulthood (the evolution stage), goes through a provisioned childhood where food is supplied, and then lives under full survival pressure until it dies" (v1 §0, §3.8).

The overnight results show the cost of skipping it. The organism was born naive into Crafter. Its world model reached planning's accuracy gate only while it damaged the policy through the shared block (−0.46 AUC). Isolated, it did not reach the gate (acc_1 0.69–0.73 against 0.8). Planning, the part everything feeds, never ran (SYSTEM_MAP L1, L2).

So "everything works together" becomes a precise claim: **the parts work together when they are built in dependency order, and development is that order.** That claim is testable (section 6).

---

## 1. What v5 left out

Each row is a mechanism from Manas's earlier specs that v5 dropped, weakened, or never built.

| # | Mechanism | First specified | In v5 | In code | What its absence cost |
|---|---|---|---|---|---|
| 1 | Evolution stage: pretraining to adulthood, outside Crafter, outside the 1M budget, disclosed | v1 §0, §2.4, §3.8 | §14, as self-evolution | Not built | The organism is born with random perception, world model and attention |
| 2 | Perception pretrained, then frozen | v1 §4.2–4.3 | Trains inside the budget, frozen at 200k | Yes | The freeze closes a critical period before perception has learned: −0.22 AUC (p 0.023) |
| 3 | Replay, prioritized by arousal at encoding, m(1 + b_r u) | v1 §5, v2, v3 §7 | Dropped | No | No offline learning of any kind |
| 4 | Sleep as the consolidation slot | v1 §6.4, v2 §7.4, v3 §7.4 | Dropped | No | Sleep takes 11% of steps at 1×, 30% at 6×, 47% at 24× (Line A, `summary.json` `sleep_frac`) and is unused for learning |
| 5 | Dyna: policy trained on imagined experience after warmup | v1 §6.1 | Replaced by planning at acting time plus distillation | Planning only, never on | Imagination helps only on steps where planning acts |
| 6 | Arousal as a learning-rate multiplier (1 + b_l u) | v1 §5 | Became a per-sample loss weight μ | μ | μ reweights samples inside a normalized batch; it does not change the step size |
| 7 | Failure spike briefly raises exploration temperature | v1 §3.7 | Dropped | No | A run of failures does not change behaviour except through arousal |
| 8 | Expected value relevance as a priority-map input and target | v1 §4.7 | Target is prediction error only | Error only | Attention tracks moving things and ignores need: water 1.04× uniform (SYSTEM_MAP L3) |
| 9 | "The agent must remember what it carries" (inventory withheld) | v1 §4.3 | Inventory withheld | No mechanism stores it | Nothing tells the organism what it holds (SYSTEM_MAP L9) |
| 10 | Death as the strongest learning event ("slow weights updated hardest at death") | v1 §3.8, §6.3 | Terminal value only | Terminal value only | The steps that led to death get no extra weight |
| 11 | Planning warmup on prediction error; priced chain extension | v1 §4.8 | acc_1 gate; acc_k ≈ acc_1^k | Partial | Depth is not grounded in multi-step accuracy |
| 12 | Nurturers: lineage, protection, guidance, observation, follow gate | v4 §12 | §12 | Not built | No social scaffold in childhood |
| 13 | Two-clock development, reward and curiosity ramps, graduation measures | v4 §13 | §13 | Line A only; graduation never computed | H4 was tested only where no consumer could use a safe childhood |

---

## 2. The life cycle

```
EVOLUTION (pretraining; outside Crafter; outside the 1M budget; disclosed)
  E1 sensorimotor → E2 attention and memory → E3 planning → E4 open-ended selection of the adult
        │ carried: slow weights (perception closed), calibrated price gate; memory empty
        ▼
BIRTH in Crafter (1M-step budget starts)
  every life:     INFANCY (life clock t_ℓ < T_inf; protected, provisioned)
  lineage early:  CHILDHOOD (global clock t < T_wean; nurturers guide; subsidy fades)
  after weaning:  ADULTHOOD (full pressure; learned price; priced planning)
  every night:    SLEEP (consolidation: replay, offline planning, distillation)
  end of life:    DEATH (terminal value; death replay; death context to the next life; memory lost)
  generations:    LINEAGE (survivor and achiever of generation g nurture generation g+1)
```

v1 §2.4 already decides the budget question. The 1M-step budget counts Crafter steps from birth. Pretraining is reported separately, and it must not be Crafter or built from knowledge of Crafter's achievement structure. Nurturer observation steps count toward the lineage budget (v5 §12.1, §12.6).

---

## 3. Stage cards

Each card fixes the world, the drive, which modules learn, which consumers are active, and the gate out. Gates are function metrics from SYSTEM_MAP §2, not score thresholds. Every threshold below is a default to be fixed before the run, per SPEC §17.9.

### E1. Sensorimotor

| | |
|---|---|
| World | Small grid worlds with walls, static objects and moving objects. Object type IDs are relabeled at random in every world (section 5.1) |
| Drive | Reward-free. Learning-progress curiosity is the only reward: κ set so the curiosity return is the main return (now it is about 0.0008 per step, SYSTEM_MAP L8) |
| Learns | Perception, isolated world model, loop-closure embedding |
| Active consumers | Curiosity |
| Gate out | World-model acc_1 ≥ 0.9 and acc_4 ≥ 0.7 on held-out E1 worlds |
| At the gate | Perception's critical period closes: learning rate to 0 (or ×0.1) |

### E2. Attention and memory

| | |
|---|---|
| World | Foraging worlds larger than the view, with a body: water and food at fixed places, threats, day and night, a sleep mechanic. Relabeled type IDs |
| Drive | Homeostatic reward −D at low pressure, plus curiosity (ramping down) |
| Learns | Priority map (new target, section 4.2), world model, value heads, policy |
| Active consumers | Memory (writes and reads), arousal, sleep consolidation |
| Gate out | Return-to-resource speed η^rr on held-out worlds at least 2× a random-walk baseline; attention on need-relevant cells rises with need (H13 sign positive) |

### E3. Planning

| | |
|---|---|
| World | E2 worlds plus layouts where planning pays: detours, dead ends, multi-step recipes that are not Crafter's |
| Drive | Homeostatic reward at rising pressure |
| Learns | All modules except perception |
| Active consumers | Planning (gate acc_1 ≥ 0.8), offline planning during sleep, learned price once its gate passes |
| Gate out | Planned steps beat unplanned ones in realized advantage on held-out worlds; the learned-price gate (ε_V) is calibrated here |

### E4. Open-ended selection of the adult (v5 §14)

| | |
|---|---|
| World | Archive of worlds from the families of E1–E3, sampled by learning potential; mutation of one parameter, chosen by the lineage's death causes |
| Selection | The adult is the checkpoint that learns fastest on a held-out set of worlds |

### Birth, infancy and childhood (Crafter)

| | |
|---|---|
| Carried in | Slow weights from E4; perception closed; memory empty; death context "first life" |
| Infancy (each life) | Protection and provisioning scaled by ι(t_ℓ) and A(t) (v4 §13). Highest world-model learning rate, to adapt to Crafter's objects. Planning switches on when Crafter acc_1 passes the gate |
| Childhood (lineage) | Nurturers from the previous generation: protection above a threat threshold, guidance by KL toward the followed nurturer, observation in copy worlds (v4 §12). Subsidy fades with T_wean |
| Gate out (graduation, v4 §13.4) | acc_1 and acc_8 in Crafter; path-integration error; probe R² for remembered resources; explored area; survival for one life with the subsidy off |

A data warning bears on this card. In Line A, which has no world model or planning, provisioning cost 0.06 and 0.17 AUC. Low pressure (0.25×) was also the slowest learner of all pressures tested. A safe childhood lowers pressure, so it can only pay back through the parts that use safe exploration: the world model, memory and planning. **Prediction: childhood helps only when planning is active.** The Line A null for H4 is what this predicts.

### Adulthood

| | |
|---|---|
| Pressure | Full, set from the H1 result (peak near 6× in Line A). Two open confounds apply: temperature (1/τ rises with pressure) and sleep. The share of deaths that happen asleep is 5.6% at 1×, 14.8% at 6× and 62.4% at 24× (Line A seeds 10–29, `summary.json` `asleep_deaths`/`deaths`) |
| Active | Learned price, priced planning depth, sleep consolidation, death replay |

---

## 4. Architecture changes

Each item names its source, what it consumes, what consumes it, and its function test.

### 4.1 World model in its own block (from the overnight fix)
The prediction pass runs in a second block on stop-gradient inputs (`--wm_sep`). This changes SPEC_v5 §9.2 ("the same parameters in both passes"). Measured: removes the 0.46 AUC cost (+0.37, p 0.011).

### 4.2 Priority target with value relevance (restores v1 §4.7)
$$y^a_t(x) \propto \frac{\ell^{(K)}_{t+1}(x)}{\sum_{x'}\ell^{(K)}_{t+1}(x')} + c_v\,\frac{\rho_t(x)}{\sum_{x'}\rho_t(x')}, \qquad \rho_t(x) = \Big\|\frac{\partial\,[V^{\text{loc}} + V^{\text{ext}}]}{\partial \tilde E_t(x)}\Big\|_2$$
The first term keeps "where prediction fails". The second adds "where the value depends on what is there", which moves with need because V_loc reads the body. It costs one backward pass per step. Function test: on a planted world where one static cell sets the value, attention on it rises with the matching need.

### 4.3 Episodic replay buffer (restores v1 §5, §6.3)
Per environment, a ring buffer of the current life's transitions with priority p = m_t(1 + b_r u_t), where m_t is the largest memory write gain at step t (v1's gate value). Memory bound: 162 bytes per transition without the other-action views. That is 0.148 GiB for 20 seeds × 48 environments × 1,024 slots. With the other-action views for contrastive negatives it is 2,304 bytes and 2.109 GiB, so replayed items use in-batch negatives only.

### 4.4 Sleep consolidation (restores v1 §6.4)
While the organism sleeps, its environment's share of each update goes to replay instead of fresh experience:
1. World-model and value losses on replayed transitions, sampled by priority.
2. Offline planning: run the planner from replayed states and distill its first action into the policy. This is Dyna's use of a model (v1 §6.1) and reuses the existing `plan_chains` code.

Function test: world-model loss on replayed items falls across a night, and held-out acc_1 does not fall.

### 4.5 Death replay (restores v1 §3.8, §6.3)
The last T_d = 32 steps before a death enter the buffer at top priority and are replayed at the next update. Function test: repeat deaths by the same cause fall faster than without it.

### 4.6 Plasticity schedule: critical periods (replaces the single freeze)
Each module gets a learning-rate multiplier per stage. Perception: 1 in E1, 0 after E1's gate. World model: high in E and in infancy, lower in adulthood. Policy: 0 in E1 (reward-free), full after. The schedule is logged per update.

### 4.7 Arousal as a learning-rate multiplier (restores v1 §5)
Scale each update's step by the batch-mean (1 + b_l u), per module. μ as a per-sample weight is dropped, or kept as a separate, named mechanism.

### 4.8 Failure spike raises temperature (restores v1 §3.7)
For T_spk steps after a spike, τ ← τ(1 + b_spk).

### 4.9 Knowing what it carries (v1 §4.3 intent, no mechanism so far)
- a. Cheapest test first: inventory restored as an interoceptive input, on Line A. v1 lists this as an ablation.
- b. A possession integrator: accumulate collect, place and craft events into an inventory estimate, the same way path integration accumulates moves.

### 4.10 Planning internals (SYSTEM_MAP L7, L13)
Track acc_k for k = 1 to 8. Weight chain steps by acc_k. Implement the valence discount γ_pl.

### 4.11 Nurturers (v4 §12)
Build them for childhood: follow head, protection, guidance, observation.

### 4.12 Logging (SYSTEM_MAP §5)
Log the current stage, the gates passed, and the per-module learning rates. Add the function metrics of every card above.

---

## 5. Open problems this design exposes

### 5.1 Symbols do not transfer
Crafter's 17 block types do not exist in the evolution worlds. Perception trained there cannot know what "water" or "table" means in Crafter. Relabeling object types at random in every evolution world forces the organism to infer what things do within a life. It stops the weights from storing fixed meanings. That within-life inference is what Crafter at birth requires, and it is also the skill an ARC-style task demands. It puts weight on the organism's within-life learner: the prefrontal state h, the world model's adaptation, and the memory. v1's fast weights (delta rule, §4.5) were designed as that learner; v3 replaced them with a lookup table. Whether a within-life learner must come back is open.

### 5.2 Evolution worlds
Candidates are Forage (custom, with a body, needs and sleep), XLand-MiniGrid and NAVIX (v5 §14). The body and pressure mechanics of our wrapper must be ported to them.

### 5.3 ARC-3
Verified against the official sources (`checks/provenance_development_v6.md`, item 16; three facts spot-checked again on 29 Sep):
- The agent sees a 64 × 64 grid, each cell one of 16 colors (technical report, 22 Apr 2026).
- Actions: RESET and seven numbered actions (four directions, one "interact", one click at x, y, one undo); each game exposes a subset (docs, actions page).
- "There are no instructions, no rules, and no stated goals" (launch post, 25 Mar 2026). The report says the agent "is never told the objective nor provided instructions."
- The API returns the frame, a game state (including WIN and GAME_OVER) and levels completed. No per-step reward field was found. That is a negative finding, not a confirmed fact.
- Scoring is RHAE, Relative Human Action Efficiency: per level, (human baseline actions / AI actions)², against the upper-median human.

What this means for the design:
- **ARC-3 has no body.** The need-pressure result, our one confirmed positive, depends on a body with needs. An ARC-3 organism would need an internal analog, for example an action budget felt as a need. That is not designed yet.
- **ARC-3 scores within-game learning speed.** Every action counts against the score. So the within-life learner of section 5.1 is the part ARC-3 rewards most.
- **Each game's meaning is unknown at the start.** Colors carry no fixed meaning across games. This is the same condition that random relabeling of object types creates in the evolution worlds.

### 5.4 Compute
The evolution stages are new compute. They will be priced before any launch.

---

## 6. The central experiment: does order matter?

Claim: the organism's parts work together only when built in dependency order.

| Arm | Evolution stage | Order | Crafter phase |
|---|---|---|---|
| D, developmental | E1 → E4 with gates | Dependency order | Infancy, childhood, adulthood, sleep, death replay |
| S, simultaneous | Same worlds, same steps | All modules learning and active from step 0; no gates | Same |
| R, wrong order | Same worlds, same steps | Planning and memory before the world-model gate | Same |
| N, naive | None | — | Same (the overnight organism plus the new wiring) |
| P_E, PPO pretrained | Same worlds, same steps | — | Plain PPO + GRU |
| P_N, PPO naive | None | — | Plain PPO + GRU (the Line A control, 3.79) |

Predictions, fixed before the runs:
1. **D > S and D > R** on Crafter AUC, one-sided Welch p < 0.05 each.
2. **(D − N) > (P_E − P_N).** Pretraining helps the organism more than it helps a plain agent. Without this interaction, any gain is "pretraining helps", not "development builds the organism".
3. **Stage gates pass in D.** In S, the same function metrics pass later or not at all.

Seeds: 20 per arm. That detects about 0.26 AUC at 80% power (`scripts/retro_power.py`, Line A SD 0.29).

---

## 7. Build order

Each step is tested on planted data before any GPU run.

1. Logging (4.12), isolated world model as a spec change (4.1), plasticity schedule (4.6), acc_k (4.10).
2. Replay buffer, sleep consolidation, death replay (4.3–4.5). Tests: priority sampling on a planted buffer; consolidation lowers world-model loss on replayed items.
3. Priority target with value relevance (4.2). Test: the planted static-cell world.
4. Forage worlds in JAX with body, needs, sleep and type relabeling (5.2).
5. Evolution trainer with gates (E1–E4).
6. Crafter stages with nurturers (4.11), then the experiment in section 6.

Cheap runs that inform the design now, each about one GPU-hour on Line A: the inventory-input test (4.9a), and the fixed-temperature test for H1.

---

## 8. Decisions for Manas

1. Is this life cycle the one you meant (evolution → infancy → childhood → adulthood, with sleep and death inside each life)? Or were there other stages?
2. Is random relabeling of object types in the evolution worlds acceptable? It is the design choice that makes transfer possible, and it changes what the organism must learn.
3. Is ARC-3 the final target? If so, the evolution worlds should use its interface (section 5.3), and the organism needs an internal analog of the body's needs.

---

## 9. Sources

All 16 were checked against primary or author-hosted pages. Full quotes and access limits: `checks/provenance_development_v6.md`. Where the source is weaker than a plain reading of the one-line description, the scope is stated.

| # | Source | Used for | Verdict | Link |
|---|---|---|---|---|
| 1 | Sutton 1990, Dyna (ICML) | Learning from "hypothetical experience" generated by a learned model | Verified | http://incompleteideas.net/papers/sutton-90.pdf |
| 2 | McClelland, McNaughton, O'Reilly 1995 (Psychological Review) | Fast hippocampal plus slow neocortical learning with interleaved replay. A theoretical account | Verified | https://pubmed.ncbi.nlm.nih.gov/7624455/ |
| 3 | Wilson and McNaughton 1994 (Science) | Waking place-cell co-activity is reactivated in later sleep | Verified | https://doi.org/10.1126/science.8036517 |
| 4 | Schaul et al. 2016 (ICLR) | Replay probability rises with absolute TD error | Verified | https://arxiv.org/abs/1511.05952 |
| 5 | Mattar and Daw 2018 (Nature Neuroscience) | They propose a normative theory: replay priority = gain × need | Verified | https://pubmed.ncbi.nlm.nih.gov/30349103/ |
| 6 | Hensch 2005 (Nature Reviews Neuroscience) | Critical-period plasticity; plasticity can be reactivated in adults. Window closure is inferred; full text not read | Verified, scoped | https://www.nature.com/articles/nrn1787 |
| 7 | Achille, Rovere, Soatto 2019 (ICLR) | A blur deficit lasting through the first 40–60 epochs leaves a lasting impairment (up to 3× error). Deficits that keep low-level statistics, such as flipping, do not | Verified, claim rescoped | https://arxiv.org/abs/1711.08856 |
| 8 | Elman 1993 (Cognition) | Training succeeded only when networks began with limited memory and matured, in the regimens tested; the paper also notes conditions where starting small fails | Verified, scoped | https://pubmed.ncbi.nlm.nih.gov/8403835/ |
| 9 | Oudeyer, Kaplan, Hafner 2007 (IEEE TEC) | Learning-progress intrinsic motivation; "stage-like organization" emerged in two experiments | Verified, scoped | https://doi.org/10.1109/TEVC.2006.890271 |
| 10 | Dennis et al. 2020 (NeurIPS) | Unsupervised environment design | Verified | https://arxiv.org/abs/2012.02096 |
| 11 | Jiang, Grefenstette, Rocktäschel 2021 (ICML) | Prioritized level replay by learning potential | Verified | https://proceedings.mlr.press/v139/jiang21b.html |
| 12 | Laskin et al. 2021 (NeurIPS Datasets and Benchmarks) | "Reward-free pre-training and downstream task adaptation" | Verified | https://arxiv.org/abs/2110.15191 |
| 13 | Doya 2002 (Neural Networks) | Stated as hypotheses: dopamine = TD error, serotonin = discount, noradrenaline = inverse temperature, acetylcholine = learning rate | Verified | https://pubmed.ncbi.nlm.nih.gov/12371507/ |
| 14 | Nikulin et al. 2024, XLand-MiniGrid (NeurIPS Datasets and Benchmarks) | JAX grid worlds with sampled rule sets | Verified | https://arxiv.org/abs/2312.12044 |
| 15 | Pignatelli et al. 2025, NAVIX (NeurIPS Datasets and Benchmarks) | MiniGrid in JAX | Verified | https://arxiv.org/abs/2407.19396 |
| 16 | ARC-AGI-3 (ARC Prize Foundation) | Interface and scoring (section 5.3) | 5 facts verified; per-step reward not found | https://docs.arcprize.org/ |

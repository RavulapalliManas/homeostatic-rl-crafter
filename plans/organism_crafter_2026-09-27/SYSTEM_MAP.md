# Organism system map: SPEC_v5 as built, run and measured

29 Sep 2026. Purpose: show how every part of the organism feeds every other part, which links carried a signal overnight, and which did not. The broken links are the candidate missing features.

Sources. Design: `SPEC_v5.md` (section numbers below). Code: `research/organism-crafter/organism/` (Line B agent `train/organism_agent.py`, network `models/organism_net.py`, wrapper `envs/organism_v5.py`). Results: `STAGE_REPORT.md`. Module metrics: `scripts/system_map_metrics.py`, which reads `v5/lineB/{full,nofreeze,wmsep_nofreeze}/summary.json` on S3. These are the values at the last logged update, mean of 5 seeds. The per-update logs (`logs.npz`) are on the stopped instances and were not used.

Arm names. **full**: all modules, world model sharing the policy's block, perception frozen at 200k. **isolated**: all modules, world model in its own block with no gradient into the policy (`wm_sep`), no freeze. **bare**: transformer and prefrontal GRU only, plain PPO. Control: model-free PPO + GRU (Line A), AUC 3.79.

---

## 1. How the parts connect

```
Environment wrapper (need and predation pressure, exact damage attribution)
 └─> Body b = (health, food, drink, energy, safety), threat field Θ, damage context, death context
      ├─> Drive D ──> local reward r_loc = −D ──> value head V_loc
      │          └─> prior price Λ0 ──> λ ──> temperature τ, arousal u, activity prices, planning depth bins
      └─> body token, priority-map input, arousal input

Observation ─> Perception E ─> Priority map a ─> weighted cell tokens ─> Looped block, encode pass
                                    │                                       ├─> prefrontal token ─> policy π, V_loc, V_ext, halting η̂
                                    │                                       └─> prefrontal state h (next step)
                                    └─> memory write candidates (top 4 cells)

Looped block, prediction pass = world model ─> surprise S ─> arousal u, memory write gate, plan commitment
                                            ─> curiosity I ─> extrinsic reward
                                            ─> priority-map training target
                                            ─> planning (imagined steps; enabled when one-step accuracy ≥ 0.8)

Path integration p ─> place code ─> place token; memory keys; loop-closure loss; imagined positions
Memory ─> 5 memory tokens (nearest water, food, table, stone, threat); reads during planning
Value heads ─> advantages; learned price (gated); halting target; memory gate δ; planning tail value

Planning  ─> action, plan buffer, distillation into π          [built; never on in a scored run]
Nurturers ─> protection, guidance, follow gate                 [not built]
```

In the design, planning is the consumer that turns the world model, memory, position and price into action. In every scored overnight run, planning was off.

---

## 2. Module cards

Status key: **Built** (in code), **Active** (carried a signal in scored runs), **Measured** (a function metric was logged).

### 2.1 Environment wrapper and pressures (§1.3)
| | |
|---|---|
| Inputs | Game step, action, m_need, m_pred, activity costs |
| Outputs | Body statistics after pressure; damage split into needs and creature (zombie or arrow); cause of death |
| Training signal | None (fixed) |
| Consumers | Body, damage context, death context, all diagnostics |
| Function metric | Attribution agrees with the game; event detectors exact |
| Status | Built, active, measured. Event detectors: 0 mismatches in 37,077 steps (§5.4). Need pressure: inverted U in learning speed, peak near 6×, confirmed on seeds 30–49 (6× vs 1× +0.31, p 0.0007; 6× vs 24× +0.30, p 0.002). Predation pressure slows learning (m_pred 0.5 vs 1: +0.34, p 0.024, n 10) |

### 2.2 Body, threat field, safety (§3.1–3.3)
| | |
|---|---|
| Inputs | Health, food, drink, energy; visible zombies and skeletons; darkness; enclosure; hits |
| Outputs | Body b in [0,1]^5; threat field Θ over 63 cells |
| Training signal | None |
| Consumers | Drive, prior price, value heads, body token, priority map, arousal, threat token, planning (imagined body) |
| Function metric | Safety falls in the open at night and near hostiles |
| Status | Built, active. Mean safety 0.61 (full). By design, darkness drives safety to 0 in the open |

### 2.3 Drive and local reward (§3.4, §5.1)
| | |
|---|---|
| Inputs | Body b |
| Outputs | Drive D; local reward r_loc = −D; valence v = D(b_{t−1}) − D(b_t) |
| Training signal | None |
| Consumers | V_loc target, prior price, failure integrator (through v), planning chain value |
| Status | Built, active. Dense local reward helps only when death is possible: +0.51 with death, 0.00 without (H3 table) |

### 2.4 Damage context and death context (§3.7–3.8)
| | |
|---|---|
| Consumers | Body token |
| Status | Built, active. No detectable effect in Line A: removing damage context −0.12 (p 0.38); removing death context +0.14 (p 0.22) |

### 2.5 Prior price and λ (§4.2–4.3)
| | |
|---|---|
| Inputs | Body b |
| Outputs | Price per body component Λ0; scalar λ |
| Training signal | None (drive gradient) |
| Consumers | Temperature τ, arousal, prices of extra loops, imagined steps, memory writes and slots, planning depth bins, body token, priority map |
| Status | Built, active. Mean λ 36, which is 1.95 λ_ref (full). λ couples pressure to temperature: 1/τ is 2.46 at 1×, 4.0 at 6× and 4.68 at 24× (Line A, `scripts/pressure_temperature.py`) |

### 2.6 Learned price (§4.1–4.2)
| | |
|---|---|
| Inputs | V_loc with the body moved by one unit |
| Outputs | Learned price Λlrn, blended in by ζ |
| Training signal | Value loss; gate opens when the value-loss average falls below ε_V |
| Consumers | Same as the prior price, once ζ > 0 |
| Function metric | ζ > 0 |
| Status | Built, **not active**. ε_V was never set from the Line A pilot; `eps_V = 0` disabled it, and ζ = 0 in every Line B arm. The earlier v3 gate (signal-to-noise) peaked at 0.77 against a bar of 1 over 5M steps |

### 2.7 Achievement reward and curiosity (§5.1)
| | |
|---|---|
| Inputs | Exact achievement events; world-model contrastive loss (fast and slow averages) |
| Outputs | r_ach with decaying repeat pay; learning-progress bonus I |
| Consumers | V_ext |
| Function metric | None defined for curiosity |
| Status | Built, active. The curiosity term κ0·I is about 0.0008 per step (full) and 0.0013 (isolated). A first achievement pays 1.0. Curiosity has no add-one run |

### 2.8 Value heads (§5.2, §9.3)
| | |
|---|---|
| Inputs | Prefrontal token, body |
| Outputs | V_loc and V_ext at every loop |
| Training signal | λ-return targets with return normalization |
| Consumers | Advantages, learned price, halting target, memory gate δ, planning tail value |
| Status | Built, active. Normalized value loss 0.096 (full) |

### 2.9 Surprise (§6.1)
| | |
|---|---|
| Inputs | Per-step world-model contrastive loss and its moving average |
| Outputs | S = loss / average |
| Consumers | Arousal, memory write gate, plan commitment |
| Status | Built, active. Mean S 1.02 (full), close to 1 by construction because S is a ratio to its own average. Its spread, which carries the signal, was not logged |

### 2.10 Valence and failure integrator (§6.2, §6.4)
| | |
|---|---|
| Outputs | Failure events; spike |
| Consumers | Arousal; forced replanning; planning discount γ_pl |
| Status | Partly built. Spikes feed arousal. The planning discount γ_pl is **not implemented** (planning uses γ_loc). Spike rate not logged |

### 2.11 Arousal and meta-parameters (§6.2–6.3)
| | |
|---|---|
| Inputs | λ/λ_ref, surprise, spike, 1 − safety |
| Outputs | Memory write gain g_w, per-sample loss weight μ, attention sharpness ς |
| Consumers | Memory gate, total loss, priority map |
| Status | Built, active. Mean arousal 0.64 (full). Add-one on bare, where only μ can act: −0.05 (p 0.76) |

### 2.12 Perception (§7.1)
| | |
|---|---|
| Outputs | Cell embeddings E (63 × d) |
| Training signal | Policy and world-model gradients until 200k steps, then frozen |
| Status | Built, active. The freeze costs 0.22 AUC (full 2.47 vs nofreeze 2.69, p 0.023) |

### 2.13 Priority map (§7.2)
| | |
|---|---|
| Inputs | E, h, body, price, Θ, frame change, sharpness |
| Outputs | Attention a over 63 cells |
| Training signal | Cross-entropy toward the world model's per-cell prediction loss (§9.7): where the next prediction fails |
| Consumers | Cell-token gain (½ + 63a/2); memory write candidates (top 4) and write gain |
| Function metric | Attention enrichment on need-relevant cells (H13) |
| Status | Built, active, measured (`v5/lineB/full/diagnostics.json`). Attention per threat cell 2.69× uniform; per water cell 1.04×. Entropy 3.78 against 4.14 for uniform. Attention falls as need rises: partial r −0.18 (threat vs 1 − safety), −0.26 (water vs thirst), negative in 5 of 5 seeds. Add-one on bare: +0.15 (p 0.36) |

### 2.14 Path integration, place code, loop closure (§8.1–8.2, §9.7)
| | |
|---|---|
| Inputs | Consecutive views, previous action |
| Outputs | Position p, place code q(θ); loop-closure embedding |
| Training signal | None for p (view-shift matching); contrastive loop-closure loss on the place token |
| Consumers | Place token, memory keys, imagined positions in planning |
| Status | Built, active, measured. Mean position error 0.007 cells (L1 distance to the true relative position, over environments at the last update; the spec defines the L2 distance). Add-one on bare: −0.05 (p 0.72) |

### 2.15 Memory (§8.3–8.7)
| | |
|---|---|
| Inputs | Top-4 attended cells; write gain g_w · a · S · (0.2 + \|δ_loc\|); cell contents; write and slot prices |
| Outputs | Nearest-by-content reads for water, food, table, stone, threat → 5 memory tokens; reads during planning |
| Training signal | None. The store is rule-based; the policy learns to use reads only through PPO |
| Consumers | Memory tokens → policy and values; planning |
| Function metric | Return-to-resource speed η^rr; recall accuracy |
| Status | Built, active. 31 of 256 slots in use at the last update (full); 2.48 writes per step, 87% of them overwrite an existing slot. Add-one on bare +0.05 (p 0.73). Rule memory on Line A over 30 seeds: +0.04 (p 0.30). **η^rr and the content of writes were not logged** |

### 2.16 Looped block, encode pass, prefrontal state, policy (§9.1–9.3, §9.5)
| | |
|---|---|
| Inputs | 73 tokens: 63 cells, place, body, threat, previous action, prefrontal, 5 memory |
| Outputs | Prefrontal token → policy, values, halting; gated GRU state h |
| Training signal | PPO, value loss; in the spec also the world-model loss, because the block is shared (§9.2) |
| Status | Built, active. Bare backbone 3.32 against 3.79 for the MLP-GRU control (p 0.0003). The block is pre-norm with no final LayerNorm before the heads; this is untested as a cause |

### 2.17 World model: prediction pass (§9.3, §9.7)
| | |
|---|---|
| Inputs | Encode output with the action token replaced by a_t |
| Outputs | Next cell tokens Ê, body change Δb̂, achievement probabilities ŷ |
| Training signal | Per-cell contrastive loss with other-action negatives, body loss, achievement loss |
| Consumers | Surprise, curiosity, priority target, planning (gate and imagined steps), nurturer follow gate (not built) |
| Function metric | One-step accuracy acc_1 (planning needs ≥ 0.8); acc_k for longer rollouts |
| Status | Built, active, measured. **Shared block (as specified): acc_1 0.84, but it costs 0.46 AUC (p 0.0004).** Isolated: no AUC cost (+0.37 over shared, p 0.011), but acc_1 is 0.73 with modules and 0.69 bare, below planning's 0.8 gate. acc_k for k > 1 is not tracked; planning uses acc_1^k |

### 2.18 Halting (§9.4)
| | |
|---|---|
| Training signal | η̂ toward the value gain of one more loop |
| Consumers | Loop count L → which loop's policy and values act; loop charge |
| Status | Built, active. Second loop used on 38% of steps (full). Add-one on bare: −0.11 (p 0.35) |

### 2.19 Planning (§10)
| | |
|---|---|
| Inputs | Prediction pass, value heads, drive, predicted achievements with repeat pay, memory reads, position, τ, price of thinking, depth bandit, surprise and spikes for commitment, γ_pl |
| Outputs | Action and plan buffer; distillation loss on planned steps |
| Status | Built behind a flag, **not active**. Off in every scored arm; it ran only in smoke and timing runs. γ_pl not implemented; acc_k approximated by acc_1^k |

### 2.20 Nurturers (§12), development (§13), self-evolution (§14)
| | |
|---|---|
| Status | Nurturers: **not built** (no follow head, protection, guidance or observation). Development: built in Line A only; H4 not supported there (weaning at 50k −0.06, at 200k −0.17). Not built in Line B; graduation measures not computed. Self-evolution: not built |

---

## 3. Broken links

Types: **NS** no training signal for the function a hypothesis needs. **NA** built but never active. **NB** not built. **CF** fixing one link breaks another. **NO** no input carries the information. **NL** no function metric logged.

| # | Link (producer → consumer) | Type | Evidence | Blocks |
|---|---|---|---|---|
| L1 | World model → planning | NA, CF | Planning off in every scored arm. The isolated world model reaches acc_1 0.69–0.73, below the 0.8 gate | The design's payoff; H5 via planning |
| L2 | World-model loss → policy trunk (shared block, §9.2) | CF | −0.46 AUC (p 0.0004); isolation removes the cost | Line B score |
| L3 | Need → priority map | NS | The target is prediction error only. Threat 2.69×, water 1.04×; partial r negative in 5 of 5 seeds | H13; memory of static resources (L4) |
| L4 | Priority map and surprise → memory writes of static resources | NS, NL | Candidates are the top-attended cells; gain scales with surprise. Water is static and predictable. Write content not logged | H5; planning's memory reads |
| L5 | Memory → behaviour | NL | η^rr never measured; memory add-ones null at n 5 and 30 | H5 |
| L6 | Value heads → learned price | NA | ε_V never set; ζ = 0 everywhere | H2, H7 |
| L7 | Valence → planning discount γ_pl | NB | Not in code | Emotion's effect on planning |
| L8 | World model → curiosity → reward | active, inert | κ0·I ≈ 0.0008 per step against 1.0 per first achievement | Exploration drive; pretraining |
| L9 | Inventory → organism | NO | Removed by view stripping (§1.3). Crafting depends on it. Effect untested | Crafting achievements |
| L10 | Perception after 200k | CF | Freeze costs 0.22 (p 0.023) | Line B score |
| L11 | Price → temperature | CF | 1/τ rises 2.46 → 4.0 → 4.68 across 1×, 6×, 24× | Attribution of the H1 result |
| L12 | Surprise, arousal, spikes → anything | NL | Only means logged; S ≈ 1 by construction | Emotion hypotheses |
| L13 | Rollout accuracy acc_k, k > 1 → planning | NB, NL | Only acc_1 tracked | Planning depth |
| L14 | Nurturers → student | NB | Not built | H11, H12 |
| L15 | Development → Line B organism | NB | Line A only | H4 on the organism |
| L16 | Backbone → policy | untested | Bare 0.47 below the control. No final LayerNorm; the policy reads one prefrontal token | Everything built on the backbone |

---

## 4. Candidate missing features, ranked

Ranking rule: first, links on the path to planning, the payoff consumer. Then measured cost. Then cost to fix.

1. **Planning is never on, and fixing the world model keeps it off (L1, L13).** The isolated world model has no AUC cost but sits at acc_1 0.69–0.73, below the 0.8 gate. Options: reach the gate before RL (pretraining the world model), recalibrate the gate, or track acc_k and gate on imagined value. This is where pretraining enters the chain.
2. **The shared block (L2).** SPEC_v5 §9.2 uses the same block parameters for both passes. The isolated version (`--wm_sep`) is the tested fix. It is a spec change.
3. **Need-blind attention (L3, L4).** The priority map learns where predictions fail, so it tracks moving things and ignores water. Candidate fix: add a need- or value-weighted term to the priority target. Log what memory writes, by content.
4. **Inventory is not observable (L9).** No input tells the organism what it holds. This is the cheapest test: rerun the Line A control with the inventory restored.
5. **The learned price is never calibrated (L6).** Set ε_V from the Line A pilot, or replace the gate with disagreement across value heads.
6. **Perception freeze (L10).** Drop it, or make it follow pretraining.
7. **Price–temperature coupling (L11).** Fixed-temperature arms at 6× and 24× separate need from step size.
8. **Planning internals (L7, L13).** Implement γ_pl and per-k rollout accuracy.
9. **Curiosity scale (L8).** At about 0.0008 per step it cannot drive exploration. Needed if curiosity drives reward-free pretraining.
10. **Backbone gap (L16).** Untested candidates: a final LayerNorm, and heads that read pooled cells as well as the prefrontal token.

Not ranked, because they are not built: nurturers (L14), development on the organism (L15), self-evolution.

---

## 5. Logging gaps to close before any new run

1. Per update: approximate KL, clip fraction, entropy, temperature, gradient norm per module and per loss, every loss term (Line A logs none of the first two).
2. Per module: attention enrichment by content type; memory writes by content type and η^rr; acc_k for k = 1 to 8; spread of surprise and arousal; spike rate; planned fraction, chosen depth and plan-buffer length.
3. Identity: config, git hash, parameter count per module, seed list.
4. Storage: all `logs.npz`, `evals.npz` and parameter checkpoints to S3. The overnight runs uploaded `summary.json` only.

---

## 6. What the map implies for order

The chain runs: backbone → world model → priority map and memory → planning → learned price → nurturers. Each part is only useful once its consumer is active. Two consequences:

- **Pretraining has a precise job:** bring the isolated world model to planning's accuracy gate, and fill memory with useful content, before reward-driven learning starts. Its exploration driver cannot be the current curiosity term (L8).
- **The first scored test of the design is planning on top of a working world model,** not any single module on its own.

Open decisions before the staged plan: whether pretraining steps count inside the 1M budget; whether ARC-3 is the final target, and which of its properties the testbed must share.

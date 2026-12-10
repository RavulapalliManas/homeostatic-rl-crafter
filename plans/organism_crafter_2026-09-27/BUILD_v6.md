# BUILD_v6: making the whole organism work, stage by stage

Status, 9 Dec 2026: the project moved to the repository `homeostatic-rl-crafter`. Contabo is the host for code and CPU checks.
AWS, `cpu-angad` and `t3-hub` are gone. The raw results of the earlier runs are not reachable.
Section 13.7 records the decisions of 7 to 9 Dec and the protocol of the first run, the reproduction of one published 1M baseline.
No GPU launch is authorized. A launch needs a Vast.ai quote and an explicit yes.

Status, 7 Dec 2026: Manas recorded a new line, evolved meta-parameter schedules. Section 13 owns it.
It is a plan only. No code, run or launch follows from it.

Status, 16 Nov 2026: Manas supplied the combined Mantle blueprint with an ITC pixel world-model backbone.
Section 12 owns the current architecture and competitive benchmark; section 11 preserves the earlier symbolic retrieval instrument.
Pixel benchmarking starts alongside mechanism work rather than waiting for the entire symbolic program.
New source and non-training CPU checks are authorized; a fresh quoted GPU launch still requires an explicit yes.

Status, 7 Nov 2026: benched at Manas's explicit request to stop everything.
Both Vast contracts from the completion pass were destroyed and provider absence was verified.
No further work or compute is authorized by that pass.
Source changes and existing records remain preserved.
The latest planner and comparator additions did not complete runtime validation before the stop.
Earlier passing checks do not validate those later additions.

4 Oct 2026. Manas: "do these" (the seven suggestions of 4 Oct). This file is the operating plan. Results go to `STAGE_REPORT.md`.

Current repair amendment: section 9 supersedes unsafe implementation choices and unsupported stopping rules below.
The new Mantle specification in section 12 supersedes earlier architecture and benchmark priorities where they differ.
Earlier predictions, prices, and outcomes remain historical records, not new launch authorization.

**Base.** Our JAX organism code (`research/organism-crafter`) on Craftax-Classic, organism track. The DreamerV3 edit (`DREAMERV3_HOMEOSTASIS.md`) stays with Manas.

**Target.** The full organism beats the model-free control at equal steps. Control: PPO + GRU, AUC 3.791 ± 0.270 (30 seeds, `v5/lineA/h1_m1` + `v5/lineAplus/ctrl_s10`). Overnight full organism: 2.47.

**Rules for every stage.**
1. One change per arm. A stage starts only after the stage before it passes its gate.
2. Each stage has a function test (the part does its job) and a guard (AUC does not fall by more than 0.25).
3. 20 seeds per arm for any claim. That detects 0.26 AUC at 80% power (`scripts/retro_power.py`). Screens may use 10 seeds; a screen picks a candidate and never supports a claim.
4. Predictions are written here before the runs.
5. Every run logs approximate KL, clip fraction, entropy, temperature, gradient norm per module group, sleep share, deaths while asleep, parameter counts and a code hash. Every file goes to S3 (logs, evaluations, weights).
6. GPU cost is stated before each launch. Rate: $1.861/h (g6e.xlarge, one L40S). Spend before this plan: $40.85.

---

## 1. Code written on 4 Oct (not yet run; the Mac has no JAX, so tests run on the box first)

| File | Change |
|---|---|
| `organism/train/ppo_v5.py` (Line A) | Logs approximate KL, clip fraction, gradient norm; saves weights; `--use_inventory` adds the 12 inventory values as input |
| `organism/envs/organism_v5.py` | Observation key `inv` (never part of the view) |
| `organism/models/organism_net.py` | Backbone options, all off by default: `final_ln`, `pool`, `flat_skip` |
| `organism/train/organism_agent.py` | The options above; the world model's passes and the 17 other-action environment steps are skipped when nothing consumes them; gradient norm per module group; sleep share; temperature |
| `organism/runinfo.py` | Code hash and parameter count per module for `summary.json` |
| `tests/test_lineB.py`, `tests/test_v5.py` | 4 new tests: option shapes and gradient paths; bare agent trains with the world model off; full agent still trains; Line A logs step sizes and takes the inventory |
| `scripts/run_build_s0.sh`, `run_build_s1.sh` | Run scripts for Stages 0 and 1 |

---

## 2. Stage 0: what Line A can settle (model-free, cheap)

All arms: Line A, 20 seeds, seed0 200, 1M steps, evaluated at (1, 1). Output `results/v6/s0/<arm>`.

| Arm | Need pressure | Temperature | Extra |
|---|---|---|---|
| a1_m1 | 1× | price-set | control for Stage 1; parent candidates (weights saved) |
| a2_m6 | 6× | price-set | parent candidates |
| a3_m24 | 24× | price-set | |
| a4_m1_fixtau | 1× | fixed 0.407 | |
| a5_m6_fixtau | 6× | fixed 0.407 | |
| a6_m24_fixtau | 24× | fixed 0.407 | |
| a7_m1_inv | 1× | price-set | inventory as input |

Fixed temperature 0.407 is the price-set value at the 1× median price (`scripts/pressure_temperature.py`).

Predictions:
- **P0.1 (third replication).** AUC(a2) > AUC(a1) and AUC(a2) > AUC(a3), one-sided Welch p < 0.05 each.
- **P0.2 (temperature).** With temperature fixed: AUC(a5) > AUC(a4) and AUC(a5) > AUC(a6), p < 0.05 each. Then the inverted U is not a temperature effect. Mediation share = 1 − (a5 − a4)/(a2 − a1); above 0.5 means temperature carries most of the rise.
- **P0.3 (step size, Manas's check of 28 Sep).** Report mean approximate KL and clip fraction at 1×, 6×, 24×. "Rises steadily" = KL(24×) > KL(6×) > KL(1×) with KL(24×)/KL(1×) ≥ 1.5. Then pressure acts at least partly as a step-size change. Otherwise that account is unlikely.
- **P0.4 (inventory).** AUC(a7) > AUC(a1), one-sided p < 0.05. If not: no detectable effect at 20 seeds.

Cost: 2.35 GPU-hours, about $4.4 (wall times of the same arms on 28 Sep: 13.0 min at 1×, 24.3 min at 6× and 24×).

---

## 3. Stage 1: backbone parity

The bare organism network (transformer + prefrontal GRU, plain PPO, no world model, no modules) scored 3.317 ± 0.111 (5 seeds), 0.47 below the control (p 0.0003). Three candidate fixes:

| Arm | Change | Why |
|---|---|---|
| bare | none | matched baseline |
| ln | LayerNorm on the summary before the heads | the block is pre-norm; its output scale is not controlled |
| pool | heads read the prefrontal token and the mean cell token | one token must carry 63 cells |
| skip | an MLP on the flat view is added to the prefrontal token | the control's own input path, inside the organism |
| all | ln + pool + skip | |

- **Screen:** 5 arms × 10 seeds, seed0 100. Picks the candidate with the highest AUC.
- **Confirm:** the candidate and `bare`, 20 seeds each, seed0 200, against `a1_m1` (same seed0).
- **Gate:** candidate AUC ≥ control − 0.25, and candidate > bare (one-sided Welch p < 0.05).
- **Prediction P1:** `all` passes the gate.
- **Fallback if no arm passes:** the control's MLP-GRU trunk becomes the policy trunk, with the organism's parts attached to it. That is a design change, and Manas decides it.

Cost: 90 seed-runs. Measured bare cost was 713 s per seed with the GPU shared four ways and the world model still running. That gives $8 to $33. The new skip of unused world-model work should lower it; the first arm measures it.

**Throughput rule (fixed now).** Cap for Stages 0 + 1: $30, including tests, setup and the idle hour. After the first Stage 1 arm, project the total. If it exceeds the cap, cut in this order: drop `pool`; drop `ln`; confirm on 10 fresh seeds. Every cut is reported.

---

## 4. Stages 2 to 8 (each priced again and approved before launch)

Costs below are estimates from 28 Sep wall times: $3 to $8 per 20-seed arm.

| Stage | Adds (on the winner of the stage before) | Arms (20 seeds) | Function test | Gate or prediction | Estimate |
|---|---|---|---|---|---|
| 2. World model | Own block (`wm_sep`); replay buffer with extra world-model updates (consolidation); world model reads raw perception; parent demonstrations | W0 own block · W1 + replay · W2 + own input path · W3 = W1 + W2 · W4 = W3 + demonstrations | One-step accuracy; step at which it passes 0.8; body and event prediction; value gap between imagined and real next state | Accuracy ≥ 0.8 before 500k steps, AUC guard | $25 |
| 3. Attention, memory | Priority target with a value term (v1 §4.7); memory and path integration; memory writes logged by content | M1 v5 target · M2 value target · M3 = M2 + memory · M4 = M2 + rule-based writes | Attention enrichment by content; partial correlation with need; return-to-resource speed | Water attention rises with thirst in M2 (CI excludes 0); return speed M3 > M2 | $30 |
| 4. Planning | Planner on decoded next views; per-depth accuracy; valence discount | P1 planning · P2 without memory reads · P3 planning on W* (no attention, no memory) | Planned steps beat unplanned in advantage; planted-world test | AUC(P1) > AUC(no planning); gain in P1 > gain in P3 | $28 |
| 5. Childhood under a parent | Parent = Line A survivor and achiever (Stage 0 weights); protection, guidance, observation; weaning; graduation measures | C1 guidance · C2 full · C3 plain PPO with the same parent | Follow gate; graduation measures | (C2 − no parent) > (C3 − a1): parenting helps the organism more than plain PPO | $22 |
| 6. Energy price and curiosity as controllers | Learned price (calibrated gate); arousal as learning-rate multiplier; spike raises temperature; death replay; replay priority by arousal; set-point controllers | one arm per mechanism + all | Gate opens; controllers reach targets; curiosity passes the planted learnable-versus-noise test | AUC guard per mechanism; H2 and H7 become testable | $42 |
| 7. Order | Developmental order against everything-at-once and wrong order | S · R (D and N reuse earlier arms) | Stage gates pass in order | D > S and D > R, p < 0.05 | $21 |
| 8. Credit | Leave-one-out from the working whole | 8 removals | | Which removals lower AUC | $56 |

Whole program: about $250 at 20 seeds per arm, on top of Stages 0 and 1.

---

## 5. Known risks

- **Imagined states are off-distribution.** The planner feeds predicted cell embeddings back into the encoder, which never saw them in training. Stage 4 decodes predictions to cell codes first, and the value gap in Stage 2 measures the problem before planning runs.
- **`flat_skip` has no input in imagination.** Stage 4's decoded views supply it.
- **The parent changes the claim.** A strong parent helps any student. The Stage 5 comparison against a plain PPO student with the same parent is the control.
- **Untested code.** Everything in section 1 runs its tests on the box before any training run.

---

## 6. The five fixes, coded 4 Oct (flags in `organism_agent.py` and `organism_net.py`; every default keeps SPEC_v5)

| Problem (measured) | Fix | Flags | Function test |
|---|---|---|---|
| Curiosity ≈ 0.0008 per step | Per-transition disagreement across 3 next-cell heads, normalized by its running level; share of the extrinsic return held at a target by a controller on κ. Option `error`: this step's prediction error above its running level | `--curiosity disagree --n_wm_heads 3 --cur_share 0.3` | Zero for identical heads (unit test); planted learnable-versus-noise world (to build) |
| Attention ignores need (water 1.04×) | Priority target = prediction error + value relevance ‖∂(V_loc+V_ext)/∂Ẽ(x)‖, computed at acting time | `--pri_value 1.0` | Attention on water rises with thirst (partial r > 0) |
| Planning never on | (a) Gate: accuracy floor 0.6, then the depth bandit's realized advantage decides; (b) imagined views decoded to codes and re-perceived; (c) extra world-model-only passes per rollout | `--use_planning true --plan_gate adv --code_head true --plan_decode true --wm_epochs 1` | Planned fraction > 0; planned steps beat unplanned in advantage; code accuracy |
| Learned price never on | Gate on signal-to-noise: one-unit value difference over disagreement of 3 value heads (trained on the stop-gradient summary); learned price bounded to [0.5, 2] × prior | `--n_vheads 3 --price_gate snr --price_bound true` | ζ > 0; SNR logged per update |
| Price-set temperature costs 0.31 (Stage 0) | Fixed temperature 0.407 | `--temp_mode fixed` | Stage 0 already |
| Modules −0.17 (n.s.) | Modules on the Stage 1 backbone, world model in its own block, no freeze, 20 seeds | `scripts/run_build_s2.sh` | Stage 2 arms below |

Tests: `tests/test_lineB.py` adds three (identical heads give zero disagreement; all fixes together train and log, planning switches on; value relevance trains the priority map without a world model).

### Stage 2 (needs approval and a price): the repaired organism

20 seeds per arm, seed0 300, evaluated at (1, 1). Control: Line A with fixed temperature (Stage 0 a4: 4.032 ± 0.262, seed0 200; a matched seed0 300 control arm is added).

| Arm | Contents |
|---|---|
| B | Stage 1 backbone + world model in its own block, no modules |
| F0 | B + all SPEC_v5 modules, unrepaired |
| F1 | F0 + fixes (curiosity, value-relevant attention, world-model passes, price gate) |
| F2 | F1 + planning (decoded imagination, advantage gate) |

Predictions: F1 > F0 and F2 > F1 (one-sided p < 0.05 each); F2 ≥ control − 0.25. Function tests from the table above must pass in F1 and F2.

### Stage 2, arm W: the wiring fixes (approved 4 Oct, 18:50 UTC; written before the run)

W = F1 + `--curiosity ens --att_mode bias --flat_gain true --price_in actual --wm_to_policy true --snr_thr 2.5` (`checks/wiring_audit_2026-10-04.md`). 10 seeds, seed0 300, 1× need pressure, evaluated at (1, 1). Code: box copy `~/organism_v2` (organism_agent.py md5 2bf2e84e, organism_net.py md5 3882b5b9); 26/26 tests pass. Output `results/v6/s2/W_wire_s300`.

Predictions: AUC(W) > AUC(F1_lrfix), one-sided Welch p < 0.05; AUC(W) ≥ AUC(ctrl) − 0.25. Function checks: attention on water rises with thirst (partial r > 0), price gate opens later than in F1 (t_star), curiosity I varies across states (std/mean > 0.5).
Cost: runs inside the box's existing uptime (until F2_lrfix ends); about $9 of GPU time on its own.

## 7. v7 code fixes (15 Oct 2026; written, not run, tests not yet run)

Source: the systems review of 14 to 15 Oct (`research/organism-theory-2026-10/PROPOSAL.md` §0.2) and its code audit. The code before these edits is the box copy `~/organism_v2` (organism_agent.py md5 2bf2e84e, organism_net.py md5 3882b5b9), which ran W. Every new flag defaults to the old behaviour, so earlier runs reproduce from the current code.

| Fault (where measured) | Fix | Flag |
|---|---|---|
| Halting is a coin flip: its target, the value gain of loop 2, has mean near 0, and the PPO ratio ignores depth flips (STAGE_REPORT "Why the modules lower the score") | The policy is a mixture over depths with learned halting probabilities, trained through the PPO loss; a ponder cost per expected extra loop, scaled by λ/λ_ref | `halt_mode mix`, `c_ponder` |
| `price_in actual` with ζ = 0 never re-reads the body: the W price stayed at its birth value | Inputs read (1 − ζ)·prior(current body) + ζ·last learned price | `price_in blend` |
| W NaN: the world-model token re-entered the policy unnormalized every step | LayerNorm on the token before `W_wm` | `wm_tok_ln` |
| The world-model-only pass ran unclipped Adam under `grad_split` | Clip it to `max_grad_norm` | `clip_wm_pass` |
| Memory wrote near-arbitrary cells (attention near uniform) | Write candidates restricted to cells holding water, a ripe plant, a table, stone or a creature | `write_select salient` |
| Arousal reweighted the loss with no measured target | Per-sample weights fixed at 1 | `arousal_weights false` |
| Planner chain values in raw units, compared with a normalized bandit score; distillation weighted about 2× PPO per sample | Normalized-return units throughout; distillation averaged over all samples | `plan_units norm`, `distill_mean` |

Maintenance:

- **Presets.** `PRESETS` in `organism_agent.py` names each arm (`B`, `v7_base`, `v7_full`). Run with `--preset v7_base`; explicit flags override it. Run scripts no longer carry flag strings of their own.
- **Module registry.** `MODULES` in `organism_agent.py` maps each module to its flags, spec section, planted-data tests, log keys and measured status. `GENERAL` lists the non-module settings. `tests/test_lineB_v7.py::test_every_flag_is_registered_and_every_test_exists` fails if a config field is unregistered or a named test is missing. A static check on 15 Oct found all 91 config fields registered exactly once.
- **Tests.** `tests/test_lineB_v7.py`: one planted-data test per fix, each showing the old fault and the fixed behaviour, plus the registry test, a defaults test and a preset smoke test. Not yet run (the Mac has no JAX).

Later on 15 Oct: a code review on a throwaway JAX install (the Mac rule was broken by the reviewer; disclosed) found 10 of 11 v7 tests passing and one test defect, since fixed; the 16 earlier Line B tests pass on the changed code. Two more fixes followed: v7 memory requires path integration (the add-one memory arm ran with `--use_pi false`, so its keys were view coordinates), and `ln_wm` joined the trunk log group.

### 7.1 Five architecture reviews (15 Oct): fix the learner and the measurement before any module

Five Sonnet reviews (halting, world model, learner tuning, attention and memory, body signals) agree on one method: **measure the ceiling a perfect module could reach before building the module.** Each module gets an oracle or evaluation-only test first; it is built only if that ceiling clears the bar. Findings that change the plan:

- **Learner.** The gap to Dedieu et al. (5.89 against 10.71) has four untested sources: the scoring protocol (our score averages all training episodes; on the Line A control the last 100k steps score 1.24 times the all-episode score), γ and λ (never swept; ours 0.99 and 0.8, theirs 0.925 and 0.625), value normalization, and head width. The −495 death term dominates the normalized body stream: by offline arithmetic the dense body cost is about 100 times smaller than death inside the GAE horizon, and ω0 is a no-op because each stream is divided by its own scale. Proposed fix: three streams (dense body, death with an explicit weight, achievements).
- **Body signals, corrected 7 Nov.** The prior is a deterministic body feature, not new information; this does not exclude an inductive-bias benefit. Mean normalized curiosity does not establish constant curiosity. The claim that a separate critic removes drive-reduction advantage is withdrawn. The learned price gate opening did not establish improved performance.
- **Attention and memory.** The priority map's target is prediction surprise, which draws attention to moving creatures, not to what matters; remove it. Memory demand exists at 6× depletion, not at 1×; at 1× the one real gap is finding the table again. Memory also never erases stale cells and has no tree query.
- **World model.** No consumer has shown a gain. Certify it on changed cells against copy and shift baselines; bound its value with oracle Dyna (imagination training with the true simulator) before building learned Dyna; drop it if the gate fails.
- **Halting.** Drop it until a forced-depth evaluation shows depth changes the score. The v7 mixture has five defects (sampled depth leaks into the recurrent state, absorbing saturation of the gate, an uncalibrated ponder price, a double charge, no stop-gradient into the trunk); fixes are listed in the review if it stays.

### 7.2 Ladder, cheapest information first (each phase priced exactly and approved before launch)

| Phase | Work | Estimate |
|---|---|---|
| 0, free (CPU) | Rescore saved runs on the last-100k protocol; log σ̂ per stream; probe the saved GRU state for inventory and out-of-view water | $0 |
| 1, evaluation only | Temperature swap on Stage 0 weights (acting or learning); forced depth L = 0, 1 on F0 weights | under $2 |
| 2, PPO + GRU learner | Learner screen (two defaults for the noise floor, the Dedieu recipe, γ/λ cells, value normalization, layer norm and width; 10 seeds each); oracle-information bound at 1× and 6×; body-signal tests (alive bonus, body-reward forms, entropy controller with a target) | about $15 |
| 3, organism | B on the tuned recipe with wider heads and three reward streams; then only modules whose ceiling cleared: world-model gate and oracle Dyna, learned Dyna, memory refactor, halting | $25 to $120, priced per arm |

Each review states its arms, predictions declared before running, and kill criteria; the full reports are summarized in the 15 Oct changelog entry. Code still to write for phases 0 to 2: evaluation wrappers (forced depth, temperature swap, oracle features), learner options in `ppo.py` (RNN and head width, layer norm, value normalization), and the three-stream reward.

### 7.3 Reusable methods and code (15 Oct literature sweep, 10 Haiku agents; top items checked by the main session)

Checked: the paper exists with the cited title and authors (arXiv API), and the code URL returns HTTP 200. Ranked by fit to this codebase × cost × evidence.

| # | Item | Use here | Evidence | Code |
|---|---|---|---|---|
| 1 | Official Craftax PPO-RNN (`ppo_rnn.py`, env `Craftax-Classic-Symbolic-v1`) | Anchor the learner: run it at our budget (48 × 96, GRU 256) and at its defaults (1024 × 64, GRU 512, optimistic resets) | No published symbolic Craftax-Classic PPO score at 1M steps exists; this gives one from official code | github.com/MichaelTMatthews/Craftax_Baselines |
| 2 | Dedieu et al. 2025 recipe (γ 0.925, λ 0.625, lr 4.5e-4, clip 0.5, wide heads, value-target normalization) | Phase 2 learner screen | PPO+GRU 16.77 Crafter score at 1M steps, pixels (PDF checked: 1M, not 11M) | none released |
| 3 | DPO (Lu et al. 2022): closed-form drift added to the PPO objective | One-arm swap of the policy loss | Beats PPO on Brax (figures); no Craftax result | purejaxrl `dpo_continuous_action.py` (continuous; the loss uses only ratio and advantage, so it ports to 17 actions) |
| 4 | SPR (Schwarzer et al. 2020): predict own future latents along logged actions, EMA target | Replace the 17-action contrastive negatives in the world model; removes every extra simulator call | Atari 100k gains; a 2026 preprint reports instability on correlated data | github.com/mila-iqia/spr |
| 5 | PB2 (Parker-Holder et al. 2020) over the vmapped seed population | Adapt lr, λ, clip, entropy online | Tested at 1M steps with populations of 4 to 8; random search is a strong baseline at small populations; report per-seed results, not best-of-population | Ray Tune `schedulers/pb2.py` |
| 6 | STAC meta-gradients (Zahavy et al. 2020) + outer-value fix (Bonnet et al. 2022) | Adapt γ, λ, entropy weight online in one run; do not adapt the learning rate (short-horizon meta-objectives push it too small) | Atari gains over defaults; no public STAC code | Bonnet fix: github.com/instadeepai/outer-value-function-meta-rl (JAX) |
| 7 | Reincarnating RL protocol (Agarwal et al. 2022) | Warm start from saved weights at a reduced learning rate, against a from-scratch control on the same frames; for rule-change transfer | Same learning rate gave no improvement; reduced rate helped (Atari) | github.com/google-research/reincarnating_rl |
| 8 | Two-stage halting (Muppidi et al. 2026): train and freeze the policy, then train a PPO gate on the budget | Only if forced depth shows depth matters | Joint gate training is the reported failure mode | project page only |
| 9 | Controllable × reward-relevant split (Denoised MDPs, Wang et al. 2022) | First test of task-specific world models: drop one observation group from PPO+GRU and measure | DMC and RoboDesk only | github.com/facebookresearch/denoised_mdp |
| 10 | DreamerV3 (JAX) with a symbolic vector adapter | World-model path after the gate; price a pilot first (run time on Crafter not published) | Simulus took about 94 h on one RTX 4090 (about $175 at our rate) | github.com/danijar/dreamerv3 |

Not useful now: VeLO (below Adam on PPO), MAML and Meta-SGD (weak RL evidence), object-centric world models (on pixel Crafter at 1M, object tokens 11.1 against recurrent PPO 12.1, Stanić et al.), DiscoRL (large integration; its Crafter numbers were read from an image by a subagent and are unchecked).

## 8. Architecture v8: a world-model core with support modules (proposal, 15 Oct 2026; nothing built or run)

Manas, 15 Oct: keep the world model as the core and treat every other part as a support module whose value is its difference from the core. Sections 7.1 to 7.3 hold the evidence this design rests on.

### 8.1 Why a world-model core, and the two conditions

Field evidence at our budget (Dedieu et al. 2025, Table 1, Craftax-Classic, pixels, 1M steps, 10 seeds; checked in the PDF): a world-model agent reached 69.66% reward against 55.49% for their best model-free PPO+GRU. Our own record does not support it yet: no part that read our world model raised the score (7.1).

1. **Core means the policy learns from imagination.** The gain in the field came from training the policy on imagined rollouts (Dyna), started after 200k real steps. Starting at step 0 dropped reward from 67.42% to 33.54%. Dyna alone (their M2, 43.36%) stayed below their model-free agent (55.49%); the world-model agent overtook it only after patch tokenization (M3, 58.92%) and later steps. The first versions here may lose, and the plan expects that.
2. **Prove the ceiling before building.** If a perfect model cannot beat model-free PPO given the same number of updates, the core is not worth its cost here. Their world-model runs took 560 to 2,749 minutes against 15 for model-free, on 8 H100s per experiment.

### 8.2 The core (three parts, frozen together as preset `core_v1` once admitted)

**A. Learner.** PPO + GRU on symbolic Craftax-Classic, chosen by the Phase 2 screen (7.2): our defaults against the Dedieu recipe (γ 0.925, λ 0.625, lr 4.5e-4, gradient clip 0.5, LayerNorm, wide heads, value-target normalization), with the official Craftax PPO-RNN as the external anchor (7.3 item 1). The transformer organism backbone is not the core: it ties PPO+GRU (4.013 against 3.972, n 20) at about five times the cost per seed. It returns only if a tuned version beats tuned PPO+GRU by 0.25 AUC.
Historical reward proposal: separate body, death, and achievement components, with an explicit death weight.
Correction, 7 Nov: critic placement does not remove drive-reduction advantage.
Choose the behavioral objective and its terminal treatment before selecting a reward form or normalization.
This three-component redesign remains unvalidated and is not a measured repair.

**B. World model.** Separate parameters and optimizer; no gradient into the learner.
- Input at step t: the full symbolic observation (63 view cells as codes, inventory, body, daylight, sleep) and the action. The policy does not observe the inventory; the world model must, because crafting outcomes depend on it.
- Latent: a GRU over an MLP embedding, width 256 (proposed).
- Heads at t+1: 63 cell codes (categorical, 85 classes; loss weighted toward cells that change), body change (5), inventory change, the 22 achievement events (Bernoulli; the reward follows from the pay rule), death (Bernoulli), and, for the rule track, violation (Bernoulli).
- Loss: cross-entropy and regression on logged transitions. No 17-action negatives, which removes 16 extra environment steps per real step. Alternative arm: an SPR-style latent loss along logged actions (7.3 item 4).
- Data: the PPO rollouts plus a replay buffer of the last 200k real transitions. Memory: 200k × (63 int16 codes + about 40 floats) ≈ 57 MB per seed, about 1.1 GB for 20 vmapped seeds.

**C. Imagination training (Dyna with warm-up).**
- Switch-on rule: at least 200k real steps and the gate in 8.3 passed.
- Start states: sampled from the replay buffer with their stored GRU states.
- Rollout: horizon H = 8 under the current policy, next states sampled from the model's categoricals (not argmax, which gives an empty modal world), value bootstrap at the horizon.
- Update: PPO on imagined trajectories at imagined-to-real update ratio ρ = 1, then ρ = 4.
- Bookkeeping: the learning-rate schedule counts imagined updates (the 4 Oct bug class).
- Control for every Dyna arm: model-free PPO with extra real-data epochs, so both arms take the same number of optimizer steps.

### 8.3 Certification gate for the world model

Measured on held-out real trajectories at each evaluation checkpoint, open loop along the logged actions:
- accuracy on cells that change, at k = 1, 4 and 8 steps, against the copy baseline (0 on changed cells) and the shift baseline (the view translated by the intended move);
- creature presence accuracy (zombies cause 84 to 86% of deaths);
- body-change error, event F1, death AUC;
- imagined-against-real return: bias and Spearman correlation.
Proposed bars, to be calibrated on the planted test and the oracle before any claim: changed-cell accuracy ≥ 0.80 at k = 1 and ≥ 0.60 at k = 8; ≥ 0.50 on cells the shift baseline misses; return bias ≤ 0.25 SD.
Planted test: a toy 7 × 9 world with a known law, scored for an oracle, copy, shift and modal predictor with analytic answers.

### 8.4 Ceiling tests for the core (run before building B and C)

1. **Longer training, corrected 7 Nov.** A longer real-data run diagnoses that learner and schedule; it is not an upper bound on counterfactual branching or planning. Define a common score window before comparing budgets. Historical estimates require a fresh quote before any launch.
2. **Oracle Dyna, corrected 7 Nov.** Compare each registered Dyna configuration with matched real-data updates and disclose privileged simulator state. Register an effect threshold and a confidence or equivalence decision before inspecting outcomes. Failure rejects that configuration, not every world-model method. The earlier point-estimate kill rule is withdrawn.

### 8.5 Support modules: the role of each, measured as a difference from `core_v1`

| Module | Gap in the core it addresses | Reads from core | Writes to core | Ceiling test | Admission arm |
|---|---|---|---|---|---|
| Body (homeostasis) | The core must learn survival; the body is part of the predicted state, so imagined rollouts include needs and death | body, world-model body head | reward (drive reduction), death stream | body-reward-form test on the learner (7.2, about $2.2) | core with body reward against core without |
| Task-specific decomposition | World-model capacity and cost | world-model loss mask, imagination state | which cells and variables the model predicts | masked-oracle Dyna: true simulator with cells outside the controllable × reward-relevant set blanked, against full oracle Dyna | masked learned model against full learned model at matched parameters; report GPU-seconds per update and AUC |
| Settings control (PB2, STAC) | Hand-tuned γ, λ, entropy, learning rate and ρ | training statistics per seed | those settings | none (an optimizer); compare with the tuned fixed settings at an equal tuning budget | re-run the discovered schedule from scratch on fresh seeds before any claim |
| Imagination depth (the halting idea) | One horizon for every state | world-model uncertainty, value | horizon H per state | forced horizons H ∈ {0, 4, 8, 16} at a fixed policy | must beat rule-based horizons (MACURA, AdaMVE: stop where model error is high) before any learned gate; a gate on a frozen policy cannot learn from imagination, so its reward would have to be value-target accuracy or decision-time return, both owned by prior work |
| Memory | Information outside the view | replay of past views, position | extra inputs to learner and model | oracle-information bound (7.1) | only if the bound clears 0.25 AUC |
| Rules (alignment track) | Rule-following under need and without supervision | violation head | imagined penalties | the arms in `research/organism-theory-2026-10/PROPOSAL.md` | as in that proposal |

### 8.6 The proposal contract for every modification

A modification enters the code only with all seven parts, recorded in the `MODULES` registry and checked by its test:
1. **Gap:** the core failure it fixes and the log quantity that shows it.
2. **Interface:** what it reads from the core and writes to it, units, and which parameter groups its loss may move.
3. **Ceiling test:** oracle or evaluation-only, run before the build.
4. **Planted-data test** of its function.
5. **Admission:** difference from the frozen core; 10-seed screen, 20-seed claim; same tuning budget as the core; kill bar declared before the run.
6. **Registry entry:** flags, spec section, tests, logs, status.
7. **Cost**, priced before launch.
Freezing rule: deltas are valid only against the preset they were measured on. A change to the core makes a new preset (`core_v2`), marks every earlier delta stale in the registry, and requires re-running them.
Code to add (not yet written): registry fields `role` (core or support), `reads`, `writes`, `grads`, `ceiling_test` and `admission`, and a test that fails if a support module lacks them or if its loss reaches a core parameter group it did not declare.

### 8.7 Order and estimated cost (each step priced exactly and approved before launch)

| Step | Work | Estimate |
|---|---|---|
| 1 | Phase 0 and 1 of 7.2 (rescore, evaluation-only tests) | under $2 |
| 2 | Learner screen and anchor (7.2 Phase 2, 7.3 items 1 to 3) | about $8 to $15 |
| 3 | Core ceilings: data headroom to 5M; oracle Dyna ρ 1 and 4 with matched controls | about $5 to $10 |
| 4 | Build B and the gate; certify; pilot to price | pilot only |
| 5 | Learned Dyna ρ 1, then 4, against matched controls; freeze `core_v1` if admitted | priced after the pilot |
| 6 | Support modules in the order body, decomposition, settings control, depth, memory, rules | per arm |

Predictions written before any run (guesses, not derived): the 5M learner scores at least 0.5 AUC above its 1M score; oracle Dyna at ρ 1 beats its matched control by at least 0.25 AUC; the learned model passes the k = 1 gate before 500k steps but not the k = 8 gate.

### 8.8 Novelty status (15 Oct; six adversarial checks; details and links in `research/organism-theory-2026-10/PROVENANCE.md`, "Novelty checks of 15 Oct")

- **Owned by prior work:** Dyna with warm-up on Craftax-Classic (Dedieu et al. 2025); a homeostatic body with drive-reduction reward on Crafter (Homeostatic Crafter, Yoshida and Kuniyoshi, model-free); perfect-model Dyna against a matched control (Holland et al. 2018; Barkley and Fridovich-Keil 2024, who found the perfect model often fails to beat the base method); learned schedules for model-based RL (AutoMBPO; Zhang et al. 2021); state-dependent horizons (AdaMVE, MACURA, STEVE); violations predicted and penalized or blocked in imagination (SafeDreamer, DREAMPOLICE, AMBS).
- **Open, as far as the searches reached:** (1) rules through the body: a violation variable that drains and recovers, compared with the reward and blocking routes at matched compliance, under hunger, without supervision and on a held-out object type, on Crafter; (2) subset blanking inside the oracle's imagined transitions; (3) a world model that predicts the body so the policy learns need regulation in imagination, against the model-free Homeostatic Crafter baseline; (4) a symbolic Craftax-Classic Dyna result (an empirical data point, not a method).
- **Consequence for the plan:** the architecture is a tool, not the contribution. The candidate contributions are the open items above, led by (1). The oracle-Dyna ceiling test stays first for the world-model core, and prior work makes a negative outcome likely.

## 9. Repair and evidence amendment, 7 Nov 2026

Manas requested implementation of the audit repairs, sample-efficiency integrations, and a claim-specific novelty assessment.
This section supersedes the earlier implementation and stopping rules where they conflict.
Existing outcomes remain historical evidence; new code does not repair or reproduce old outcomes.

### 9.1 Question and alternative explanation

Does current or predicted physiological need improve control beyond ordinary reward history, task conditioning, and adaptive exploration?
The consequence is whether a distinct homeostatic mechanism is needed to explain a sample-efficiency gain.
The strongest alternative is an improvement from additional information, reward reweighting, simulator access, or generic entropy control.
The closest sources now include homeostatic meta-RL, Reward Bases, and successor features, not only Homeostatic Crafter.
See `../../organism-theory-2026-10/PROVENANCE.md`, the 7 Nov amendment, for checked sources and access limits.

### 9.2 Implemented paths and explicit limits

| Owner | Change | What the check establishes |
|---|---|---|
| `organism/train/ppo_v5.py` | Independent evaluation temperature, pricing, mortality, and evaluation seed | The evaluator can separate action selection from training treatment |
| `scripts/evaluate_v5_controls.py` | Restore one seed's saved weights at a time; require full checkpoint manifests for curves | Final-only evaluation cannot silently become a learning-curve AUC |
| `organism/envs/organism_v5.py` and both trainers | Separate dense and death terms; record true terminal observations | Diagnostics and timeout bootstrap can distinguish terminal from reset states |
| `scripts/analyze_build_s0.py` | Pressure-by-temperature interaction and a run-level uncertainty interval | A descriptive ratio is no longer presented as causal mediation |
| `organism/train/organism_agent.py` | Explicit repaired presets, logged transition targets, query accounting, joint depth/action likelihood | Repaired learning does not require all-action simulator labels |
| `organism/models/organism_net.py` | Action-conditioned death prediction in repaired mode | A death signal exists; calibration and transfer remain unmeasured |
| `organism/train/organism_agent.py` | Bounded `simulator_chain` and `simulator_rank_chains` diagnostics | True transitions define finite-horizon rewards and termination; this is privileged access |
| `organism/eval/crafter_metrics.py` | Candidate regret, ordering, and hazard checks | Zero mean bias and always-positive hazard predictions cannot substitute for useful decisions |

`repaired_base` is the baseline preset. `repaired_wm` adds logged transition prediction without enabling learned planning.
The historical planner remains available only through explicit legacy configuration.
Repaired mode rejects learned planning because movement, hazard-context, and event-count rollout semantics remain incomplete.
This guard prevents an invalid experiment; it is not a completed learned planner.
Logged-transition prediction is not a reproduction of SPR, JEPA, Dreamer, or STAC.
Critical prediction logs measure fit on training exposures, not held-out validation.

### 9.3 First integration: need-conditioned entropy feedback

Line A supports `entropy_control=off`, `constant`, or `need`.
The controller adjusts the log entropy coefficient once per rollout and keeps it fixed through the associated PPO update.
The target is a bounded affine function of mean body deficit in `need` mode.
The coefficient and the target each have explicit bounds and saturation logs.
Both feedback arms require fixed action temperature; the direction of need dependence remains a configurable hypothesis.
This is an engineering adaptation motivated by entropy targeting, not a SAC or STAC implementation.

Compare tuned fixed coefficient, constant-target feedback, and need-conditioned feedback with the same tuning allowance.
Hold rewards, observations, recurrent capacity, rollout size, optimizer updates, and evaluation rule fixed.
Set the need slope to zero as a known equivalence check.
Before attributing a gain to bodily information, add a shuffled-need control with a matched controller-output distribution.
This control requires a declared matching procedure; it is not implemented or run yet.
Reject a body-specific explanation when generic feedback or the matched sham explains the gain.

### 9.4 Other sample-efficiency methods

| Rank | Method | Integration point | Required comparator and falsifier | Status |
|---|---|---|---|---|
| First | Bounded entropy feedback informed by current need | Existing PPO entropy coefficient and body observations | Constant-target feedback; zero slope; matched sham signal | Implemented, efficacy unmeasured |
| Second | Predictive representation learning from logged transitions | Repaired world-model loss and its death/event/body heads | Same policy without prediction use; copy/shift and decision-ranking controls | Logged loss implemented; EMA multi-step SPR and model-based policy improvement are not implemented |
| Third | Reward Bases or successor-feature policy improvement | Consequence predictions and action selection under changed physiological preferences | Body/goal-conditioned recurrent PPO; matched policy-library cost; reward reconstruction | Required prior-art baseline, not implemented |

Do not add all methods to the same arm.
Do not call weighted state-value heads instantaneous policy revaluation; action values or an explicit improvement step are required.
Do not claim novelty from adding physiological names to an existing optimizer or predictive architecture.

### 9.5 Evaluation and confirmation rules

The original domain is symbolic Craftax-Classic with the existing organism wrapper.
Each independently trained seed is one replication unit. Lives and checkpoints are repeated observations within that unit.
Retain registered Crafter-score AUC for historical comparisons and report arithmetic achievement reward beside it.
For an adaptation study, register a separate physiological objective, explicit death treatment, and a fixed evaluation duration.
Do not compute physiological cost only among survivors.

Separate preference changes, body-dynamics changes, and external-world changes.
Changing metabolism changes the augmented transition law; it is not an ordinary reward-weight intervention.
Every competitor receives the same intervention information and observation/history budget.
Charge external pretraining, tuning, model updates, policy-library acquisition, simulator queries, and inference separately.
Oracle diagnostics must never enter learned-agent evaluation or be called zero-cost experience.

Development trajectories may tune model gates; confirmation worlds may not tune gates, prompts, settings, or representations.
Before a fresh confirmatory run, freeze source hashes, configurations, seed lists, selection, exclusions, failure handling, and output paths.
Set the useful-effect threshold and run count from the scientific decision and development variance.
No fresh run is registered or authorized by this amendment alone.
Missing raw artifacts block reconstruction of old headline comparisons.

### 9.6 Admission and stop conditions

First require simulator agreement on lethal, blocked-movement, repeated-event, refill, and stochastic encounters.
Then evaluate the learned model on held-out action sequences, including sequences selected by its intended consumer.
Register candidate-regret, ranking, and positive/negative hazard thresholds before reading confirmation outcomes.
Mean return bias alone is insufficient; every denominator and failed prediction remains recorded.
Require independent source reconstruction and an attempted falsification before promoting a mechanism claim.
Failure of an oracle Dyna configuration rejects that configuration, not every possible learned-model method.

Use cpu-angad for CPU analysis and planted-case checks. Do not run training or sweeps on GCP or the Mac.
Optimizer-update smoke tests and research runs require an approved Vast.ai quote before launch.
The historical AWS scripts and prices remain archival and must not be used for a new launch.

### 9.7 Verification and remaining blockers

The targeted non-training unit suite passed on cpu-angad.
The repaired Line B trainer graphs passed `jax.eval_shape` without parameter updates.
Line A's fixed, constant-target, and need-target graphs passed the same type and shape check.
Saved randomly initialized parameters passed the crossed evaluator's end-to-end restore test without learning.
The first CPU pass exposed a scalar-dtype fixture defect; it was corrected before the passing runs.
Independent source review exposed timeout bootstrap, deadline death, budget reporting, halting baseline, and checkpoint-provenance defects.
Those defects received code changes and focused checks.

Checks ran in `/mnt/data/organism-crafter/test-venv` with JAX 0.6.2, Flax 0.10.6, Optax 0.2.5, and Craftax 1.6.1.
The source copy is `/mnt/data/organism-crafter/source` on cpu-angad.
Check outputs remain in `final-unit-tests.log`, `shape-tests.log`, and `evaluation-shape-tests.log` under that owning directory.
The first log contains 45 passing tests and excludes optimizer-update smoke tests.
The second log contains one passing Line B graph check.
The third log contains two passing Line A graph and saved-weight evaluator checks.
A final evaluator provenance check also passed in `evaluator-provenance-test.log` after recording the evaluator script hash.
It repeats an existing case and does not increase the count of distinct checks.
These checks establish code properties, not training stability, sample efficiency, or scientific novelty.

To run the focused checks on an allowed analysis host, from `organism-crafter`:

```sh
PYTHONPATH=. python -m pytest tests/test_eval_metrics.py tests/test_lineA_controls.py tests/test_lineB_v7.py tests/test_lineB.py -q -k '(not train or test_repaired_trainers_trace_without_parameter_updates) and not test_checkpoints_common_eval_and_diagnostics and not test_value_relevance_reaches_the_priority_target and not test_world_model_pass_moves_only_world_model'
```

Runtime optimizer smoke tests remain unrun under the compute policy.
Historical raw arrays and checkpoint weights remain unavailable in the inspected local tree.
Learned planning remains blocked pending consistent transition semantics and held-out decision checks.
Reward Bases and SF-GPI remain required comparison implementations before a physiological revaluation claim.
No new research training, paid instance, or learning-gain claim followed from this repair pass.

## 10. Authorized bounded completion pass, 7 Nov 2026

Manas authorized up to $5 on Vast.ai to address the remaining implementation and execution blockers.
This section supersedes section 9's no-launch status for this pass only.
Historical raw artifacts remain a separate recovery task; new runs cannot reconstruct missing old outcomes.

### 10.1 Resource and execution boundary

One interruptible RTX 4090 instance, contract `59541908`, runs at a GPU bid ceiling of $0.26 per hour.
The observed rental total is $0.27 per hour including the selected storage.
The quoted lease window is four hours from creation, including setup and idle time.
Compute plus a conservative transfer allowance was estimated at $2 before creation.
The total authorization remains $5; it is not permission for unrestricted retries, replacements, or lease extensions.
The existing external rental guard requests destruction before the deadline and independently checks provider absence.
Provider availability and controller uptime remain dependencies; the guard cannot guarantee provider billing behavior.

The Mac performs orchestration and source transfer only.
CPU analysis and result custody use cpu-angad.
Temporary local receipts were necessary during a failed SSH connection and are copied to the analysis host when reachable.
Only source code and generated synthetic environment data enter the rental; no private keys or datasets of record are uploaded.

Jobs run sequentially. Line A's nominal rollout stores approximately 48 environments times 96 steps times 1,400 floats times four bytes per seed.
The three-seed rollout therefore needs approximately 78 MB before parameters, optimizer states, and evaluation buffers.
Comparator replay must reject configurations exceeding its explicit memory cap before allocation.
GPU allocation is bounded through the selected JAX allocator settings and inspected with device-memory telemetry.
Runtime tests and short experiments stop before the global deadline, preserving time for transfer and destruction.

### 10.2 Frozen exploratory PPO screen

Question: does need-conditioned entropy feedback show a useful operating signal beyond generic coefficient feedback?
The strongest alternative is that any gain follows generic entropy regulation rather than physiological information.
The domain is the existing symbolic Craftax-Classic organism wrapper at native depletion and creature damage.
All arms use the same body reward, observations, recurrence, PPO update budget, and fixed action temperature.

| Arm | Entropy coefficient | Target | Need slope |
|---|---|---|---|
| Fixed | Existing fixed coefficient | None | None |
| Constant feedback | Existing bounded controller | 1.5 nats | Zero |
| Need feedback | Same controller and bounds | 1.5 nats before the need term | Positive 0.5 |

Use the shared seed list derived from seed0 zero with three seeds per arm.
Request one million environment steps per seed; report the exact executed schedule rather than the request.
Use a fixed action temperature of approximately 0.407 and the existing entropy-feedback learning rate.
Primary readout is the existing mean checkpoint Crafter score; arithmetic achievement reward is a declared secondary readout.
Record every seed, failure, exclusion, saturation count, normalization diagnostic, compilation time, and inference cost.
Do not choose the favorable metric after observing outcomes.
The independent unit is the trained seed, not an evaluation life or checkpoint.
This screen is exploratory; it does not confirm efficacy, mediation, a physiological mechanism, or novelty.
Stop rather than shrink a failed gate or silently replace a failing seed.
If measured throughput cannot fit the quoted lease, retain the completed smoke checks and report incomplete experiment arms.

### 10.3 Remaining implementations and their admission

The repaired planner needs an action-conditioned stochastic transition interface with death, displacement, changing context, and achievement counts.
Each imagined reward stream uses its own discount, survival mask, and terminal bootstrap treatment.
Held-out decision checks must use different data from the training fit and must declare their candidate and hazard denominators.
Loading a validation report is not proof of validity; model, configuration, source, and evaluation provenance must agree.

Reward-basis and SF-GPI comparators must choose actions through revalued action values, not reweighted state values alone.
They share observation history and total experience/update budgets with a scalar action-value control.
Every policy in an SF library consumes part of one common acquisition budget.
Changing preferences preserves physical dynamics; metabolism changes remain a separate experiment.
These implementations are adaptations for this environment, not asserted reproductions or novel algorithms.

## 11. Controlled retrieval milestone, 16 Nov 2026

### 11.1 Boundary and question

Manas requested architecture, theory, and experiments for faster learning, longer survival, and flexible behavior in Crafter.
This milestone isolates controlled retrieval in the existing PPO learner before expanding the full organism.
The theory owner is `../../organism-theory-2026-10/THEORY.md` section 9.
The code owner remains `../../organism-crafter/`.
Results and actual checks belong in `STAGE_REPORT.md`; leases belong in `COMPUTE_LOG.md`.

Question: does changing retrieval controls within a decision outperform static retrieval at equal environment experience?
Manas expanded the scope to an ambitious memory program during preparation; section 11.6 owns that program.
The consequence is whether landscape control deserves a larger survival and adaptation experiment.
The strongest alternatives are extra computation, generic recurrent capacity, and controller information carried through otherwise irrelevant bank vectors.
Closest primary work includes modern Hopfield networks, MAGNet, Backpropamine, and Crafter/Craftax baseline methods.
The provenance amendment records their scope; combining these ingredients does not establish novelty.

### 11.2 Architecture and contract

Gap: ordinary GRU policy state may fail to use relevant recent observations.
This gap is a hypothesis; no existing trajectory analysis establishes it in this learner.
The first code is an experimental instrument, not an admitted module of `core_v1`.
The old requirement for a measured information ceiling remains a gate before a larger memory claim.

| Contract | Current implementation |
|---|---|
| Reads | Existing symbolic observations, optional shared body input, recurrent state, previous query bank |
| Writes | Policy feature residual, GRU state, detached FIFO query bank after retrieval |
| Controls | One inverse separation scale and two bounded field coefficients |
| Fixed within retrieval | Bank, query, encoder and policy parameters |
| Updated through PPO | Encoder, GRU, query projection, controller, read projection, policy and value heads |
| No stored-bank gradient | Writes detach stored queries; no separate memory-write loss |
| Reset | Entire packed state clears before the next life's first observation |
| Ceiling and falsification | Matched static/recurrent alternatives; frozen-bank perturbations before mechanism promotion |
| Planted tests | Energy gradient, fixed-control descent, signed-field symmetry, empty bank, replay/reset, zero-query backward |
| Status | Source implemented; CPU checks recorded in STAGE_REPORT; optimizer and efficacy checks pending |

`retrieval_mode=off` preserves the default legacy network.
Modes `fixed`, `static`, `dynamic`, and `recurrent` share bank dimensions and retrieval iterations.
Static and dynamic use the same parameter tree and start from identical zero-output control initialization.
Dynamic recomputes controls during retrieval; static keeps its first controls.
Fixed retains inactive controller parameters and uses neutral controls.
Recurrent adds a generic refinement MLP, so its parameter count differs.
The dynamic controller also performs more controller evaluations than static control.
Report parameter counts and measured wall time; equal steps do not establish equal FLOPs.

Evaluation modes `fixed`, `static`, and `empty` can intervene on dynamic checkpoints without parameter updates.
The existing crossed evaluator exposes them through `--retrieval-eval-mode`.
Bank erasure alone cannot distinguish useful episode content from a control communication channel.
A fixed irrelevant-codebook comparator is implemented as `retrieval_bank=codebook` and `retrieval_eval_mode=codebook`.
It replaces read vectors with normalized fixed random vectors while preserving temporal validity and episodic writes.
It adds no parameters and carries no episode content.
Rollout dynamics traces and converged basin identification are not implemented.

### 11.3 Frozen exploratory screen

Population: independently trained agents in the current symbolic Craftax-Classic organism wrapper.
Pin Craftax 1.7.0, which corrects environment bugs documented after the historical 1.6.1 runs.
Do not pool these results with old runs or the original pixel Crafter leaderboard.
Disable damage and previous-death context to remove their privileged simulator attribution.
The wrapper reward and safety variable remain task modifications, so this still is not the official benchmark.

Run `scripts/run_attractor_pilot.py --out <new-output>` to inspect the exact commands without learning.
Inside an approved GPU lease, add `--execute`.
The runner invokes the existing trainer; it does not provision resources.

| Item | Frozen choice |
|---|---|
| Arms | Off, fixed retrieval, static control, dynamic control, recurrent refinement, dynamic control with irrelevant codebook |
| Root random key | 400, split into three training seed keys, shared across arms |
| Requested and executed interactions | 262144 per training seed |
| Rollout | 32 environments by 64 steps |
| Updates | Same PPO optimizer, epochs, minibatches, and schedule in every arm |
| Memory | 16 previous queries of width 32; four retrieval steps |
| Inputs | Shared body in encoder; inventory available; rule-based memory and position inputs disabled |
| Reward | Existing common physiological and achievement streams; no new curiosity or retrieval bonus |
| Action temperature | Fixed and identical in training and evaluation |
| Evaluation | Common key 7000; four checkpoints; 32 fresh worlds at each checkpoint; first life capped at 500 steps |
| Primary outcome | Mean of the four checkpoint Crafter scores within each training seed |
| Secondary outcomes | Arithmetic achievement percentage, capped first-life duration, survival at the cap |
| Selection | No arm or seed replacement; retain every failure and incomplete arm |
| Replication unit | Independently trained seed; lives and checkpoints are repeated observations |

The primary outcome is a checkpoint mean, not a numerical area integral.
Capped life duration includes deaths and censored survivors; do not average only surviving lives.
The evaluation budget is additional to the training interaction count and must be reported.
The screen cannot establish adaptation, a biological mechanism, sample-efficiency generality, or superiority to published agents.
Three seeds support throughput and variance estimates, not confirmation.
No efficacy effect threshold or confirmatory run count is selected from these outcomes after the fact.

Stop after a failed instrument check, nonfinite outcome, source change, execution deadline, or resource cap.
Preserve failed outputs; do not lower the test bar, silently shrink the experiment, or renew the lease.
First run one optimizer-update smoke on each new path on the GPU.
Only start the screen if these pass and projected completion fits the approved lease.

Use Python 3.10 with `jax[cuda12]==0.6.2`, `flax==0.10.6`, `optax==0.2.5`, `numpy==2.2.6`, and `craftax==1.7.0` on the GPU.
Retain the full resolved dependency freeze, CUDA device identity, installer log, and source manifest in the run record.
GPU compatibility remains untested until that lease's smoke checks pass.

### 11.4 Later milestones remain conditional

First test a trained checkpoint with modulation clamps, bank-content replacement, and a matched irrelevant codebook.
Freeze encoder, decoder, starting state, and bank for the within-state retrieval comparison.
Log controls, state paths, fixed-control energy differences, residuals, address candidates, and gradient/update costs.
Measure first passage and deadline occupation separately.
Do not call finite-step overlap labels quantized basin addresses.

If this evidence supports useful control, build a separate adaptation test with matched start states and fresh worlds.
Change observed physiological state without changing reward weights or metabolism in the first intervention.
Measure return-to-resource latency, achievement loss, and capped survival after the intervention, including failures.
All competitors receive the same body information and the same history.
Then separate reward-preference changes from metabolism or external-world changes.
The corresponding simulator-state intervention and switching-latency instrumentation are not implemented yet.

Before confirmation, freeze source, conditions, metrics, effect threshold, exclusions, seed lists, and stopping rule.
Use development variance and a useful effect to choose independent training replication.
Use fresh confirmation keys; reserve key 9000 and later roots rather than tuning on them now.
Compare strong published methods only with disclosed observation, training, tuning, and compute differences.
Original Crafter pixels require a separate reproduction after this cheaper mechanism pilot.

### 11.5 Launch boundary and resource quote

This symbolic-only quote is superseded and unapproved; it does not cover the Mantle pixel benchmark in section 12.
No new instance has been rented for this milestone.
The initial offer 20130140 disappeared before approval; no instance was created.
An intermediate search returned offer 20130145; the final quote search returned offer 20130144 at the same terms.
Offer 20130144 provides one RTX 3090 with 24 GB device memory.
The returned minimum GPU bid is $0.08 per hour; selected storage adds approximately $0.00556 per hour.
These are live offer terms, not guaranteed future availability or authorization.
Recheck the offer and quote before creation if its price or scope changes.

Proposed boundary: one lease, a GPU bid ceiling of $0.10 per hour, and destruction within four hours of creation.
At that bid ceiling, compute plus 30 GB storage costs at most approximately $0.423 over the lease.
A conservative 10 GB total billed transfer allowance adds approximately $0.12 at the returned rates.
Quote an estimated total of $0.55 and a hard total budget of $1 for this launch.
Expected wall time is two to four hours including setup; throughput is not yet measured for these arms.
The quote covers smoke checks and as much of the frozen screen as fits, not a promise of complete results.

Use the existing external destruction guard, armed from creation time before setup.
Its source is cpu-angad `/mnt/data/organism-crafter/guard_matched_rental.py`.
The three-hour job deadline reserves time for setup, recovery, and teardown inside the lease.
Sync receipts and outputs to cpu-angad `/mnt/data/organism-crafter/retrieval/`.
Send only public source and synthetic environment inputs to the rental, never credentials or stored private datasets.
Destroy after transfer and verify provider absence; no idle renewal or replacement is authorized.

Nominal rollout inputs and carry occupy approximately 55 MB for three seeds before gradients and simulator states.
Checkpoint accumulation has its own 128 MB checked cap.
Use a device allocator allowance of at most 8 GB and inspect peak memory during the GPU smoke.
If compilation or runtime exceeds this envelope, stop rather than scale up.
The Mac performs file edits and orchestration only; cpu-angad runs non-training checks and holds evidence.

### 11.6 Full research program and proposed contribution

The target is a memory architecture that uses fewer interactions to learn, retains useful experience, survives longer, and adapts when needs change.
None of these properties follows automatically from an attractor layer.
The proposed contribution must connect a predictive theory, causal retrieval evidence, and replicated behavioral gains.
Adding biological names or combining existing components does not meet that target.

New closest work narrows the scope.
Betteti et al. already reshape Hopfield landscapes through inputs in their 2025 Science Advances paper.
Their November 2026 Memory flows preprint studies slow feedback, sequential transitions, escape times, and gain thresholds.
Constant-input recurrent control, fast-weight associative inference, and looped RL computation supply further alternatives.
`PROVENANCE.md` records checked sources and limits.

Candidate question: can finite-horizon control sensitivity predict when a fixed memory becomes usable, including its behavioral consequences?
This is a proposed contribution to test, not a claim that Jacobian control analysis is new.
The geometry instrument is `organism/models/retrieval_geometry.py`.
It measures target-versus-competitor overlap sensitivity with a frozen bank and a fixed retrieval budget.
It compares constant and scheduled controls under the same total squared-control budget.
Its local approximation is not a nonlinear reachability certificate or proof of basin entry.

| Milestone | Required artifact and experiment | Discriminating result | Current state |
|---|---|---|---|
| Measurement and theory | Known-answer dynamics, local sensitivity, constant-control negative result, counterexample reconstruction | Correct gradients and known unreachable or no-scheduling-advantage cases | Instrument implementation and CPU checks |
| Small agent pilot | Six-arm exploratory PPO screen on corrected symbolic Classic | Dynamic benefit beyond static, recurrence, and irrelevant-codebook channels | Runner implemented; GPU approval pending |
| Memory-dependent behavior | Paired histories ending in matched visible observations with different out-of-view resource information | Correct behavior changes with relevant history, not merely with the current body or extra computation | Design only |
| Predictive control theory | Held-out banks varying overlap, distractors, control rank, deadline, and control budget | Predeclared geometry predicts intervention benefit and failure cases | Local instrument implemented; dataset and nonlinear bound pending |
| Fixed-representation causal test | Frozen encoder, decoder, bank and matched initial state; train controller only, with equal-budget static control | Retrieval changes explain useful decisions without changing stored content | Design only |
| Longer memory and retention | Fixed byte-budget comparisons of FIFO, reservoir, learned writes, and consolidation after retrieval clears its gate | Useful old events survive distractors and retain behavior at equal acquisition cost | Design only |
| Flexible behavior | Fresh-world within-state need changes, then separate preference, metabolism, and external-world changes | Recovery speed and survival exceed matched goal-conditioned memory baselines | Design only |
| Sample-efficiency confirmation | Fresh training seeds, preregistered learning curves and thresholds; arithmetic achievements and capped survival reported together | Useful learning gain replicates without hidden compute, tuning, or information advantages | Design only |
| Original Crafter transfer | Pixel observations and official task semantics with matched baselines | The selected mechanism survives the observation and environment change | Conditional; not implemented |

The paired-history task must first demonstrate that current observations alone cannot determine the correct action.
A recurrent or explicit-memory oracle should solve the planted positive case.
An amnesic policy provides the negative case, with simulator-state information withheld from learned agents.
World identity, future achievement events, target labels, and diagnostic causes must never enter the learned controller.

Longer memory is a separate mechanism experiment, not a larger default FIFO.
Retain memory contents, ages, write decisions, eviction decisions, and retrieval paths for causal replay.
Compare deterministic storage rules before learning writes.
Only then test reward-trained storage control or slow consolidation, with one changed mechanism per arm.
Charge all consolidation and replay updates to the total compute budget.
The current finite bank demonstrates none of these longer-term properties.

Use PPO+GRU, content-addressed attention, fixed modern Hopfield updates, static modulation, generic recurrent refinement, and fast-weight memory as relevant controls.
Compare adaptive stopping with a state-adaptive computation baseline before attributing a latency gain to memory physics.
World-model and replay-prioritization methods become benchmark anchors only after matching or disclosing their data and compute budgets.
Do not combine a new world model, storage policy, controller, and reward scheme in the first arm.

Report interactions, total environment queries, optimizer updates, peak memory, parameter count, GPU-seconds, and inference steps.
Compare a Pareto frontier rather than calling an interaction gain a compute gain.
Report survival beside achievements so an inactive long-lived agent cannot count as the full objective.
Use uncensored common evaluation durations or restricted mean survival with an explicit cap.
Keep failed runs, failed controls, negative transfer, and metric disagreements in the same result record.

Later experimental sizes and spending depend on the previous milestone's measurements.
The first quote authorizes no later milestone, replacement instance, or larger lease.
If the method fails the static or irrelevant-codebook control, narrow the claim before further scaling.
If local geometry fails to predict interventions, reject that predictive bridge rather than renaming it as emergence.

## 12. Mantle: predictive access to deferred-use experiences

### 12.1 Adopted source and consequential question

Manas supplied the [Mantle research and benchmark plan](https://chatgpt.com/space/page_aab34412b2fc8191b3994a4dbecea540).
The inspected Page was sequence zero, titled Mantle research and benchmark plan.
Its title hash was `ead3b983b31131ae1523f00f9b5ac6a38bcbaa433466e4ba129e38610e2333ce`.
The Page is the supplied architecture source; this operating plan owns local implementation and execution decisions.
No Page edit was requested or performed.

Question: can forecasts of changing needs and capabilities make previously observed facts useful without rediscovery?
The target behavior is encountering a resource, acquiring its enabling capability later, returning, resolving an interruption, and resuming the earlier objective.
This targets achievement progression and deferred usefulness, beyond the earlier water-return assay.
The strongest alternatives are ordinary iterative memory, extra forecast information, predictive representation learning, and additional computation.
ITC supplies the competitive world-model backbone; the old PPO implementation remains a diagnostic instrument.
The next discriminating comparison is ITC against shared event memory with ordinary, constant-controlled, and feedback-controlled readers.

### 12.2 Benchmark contract and evidence boundary

The primary target is pixel Craftax-Classic at one million real interactions, with ITC's cumulative achievement-score contract.
Reproduce the baseline from scratch and count all earlier acquisition experience.
Do not substitute the old fresh-world checkpoint mean from section 11 for the published cumulative metric.
Report final-policy evaluation separately if added.

The checked source is [Identifiable Token Correspondence for World Models](https://arxiv.org/html/2605.16457v1), Table 1 and section 4.1.
35.60 is its published achievement score at the full interaction budget.
0.92 is the published standard error across ten independently trained seeds.
20.12 is the published score at the half-budget point.
0.80 is that point's published standard error.
These are external paper reports, not local reproductions or verified current leaderboard leadership.

The baseline implementation is pinned to `snu-mllab/Identifiable-Token-Correspondence` revision `4dfa22a770bfca8871ca77144c98adf8d372b79e`.
The inspected clone lives on cpu-angad at `/mnt/data/organism-crafter/upstream/itc`.
The owner for this benchmark is its `crafter_and_craftax/` directory, not its separate Atari implementation.
The recipe uses pixel observations, native task reward, a token world model, and real plus imagined policy updates.

The requirements pin Craftax 1.4.5; this differs from section 11's corrected 1.7.0 environment.
Keep a separately labelled historical-recipe reproduction and a corrected-environment comparison.
The matched corrected comparison must retrain B0 and Mantle together; its scores cannot silently replace a historical reproduction.
Freeze observation rendering, action semantics, resets, reward, and score computation for each contract.
Do not silently repair a scoring bug in only the proposed method.
Run a known-answer terminal-achievement case before accepting that scorer.

The development goal is a reliable improvement over reproduced ITC under the same contract.
The larger planning target is a cumulative score above forty at the full budget.
The stretch target is approaching the baseline's full-budget score with half the experience.
These are research targets, not predictions or observed gains.
Verify the strongest current matched competitor before making a leaderboard claim.

### 12.3 Persistent factual event memory

Begin with a fixed writer and retention rule shared by all readers.
The bank holds 256 records, divided equally between recent events and an older-event reservoir.
The key and value widths are each 128.
Each record holds up to four completed observed transitions and their permitted observation/action/outcome context.
Write periodically and after nonzero supplied reward; deduplicate coincident triggers.
Nonrewarding events remain eligible because their usefulness can change later.

Move recent evictions into the older-event reservoir to avoid duplicate attention entries across the two partitions.
An event ending exclusively at decision step t may contain transitions before t, including their resulting observations.
It must not contain action, reward, or observations from t's unexecuted transition.
Reject records crossing a reset boundary.
Episode and step IDs support provenance; they are not policy features.
Persistence concerns the current life and its causal training prefixes, not transfer of map identity between independent worlds.

Keep immutable recoverable snippets behind selected IDs.
An evicted live record may still be needed by a retained replay anchor.
Pin exact historical bank selections and their reservoir state until those anchors are released.
Filtering the final episode archive by time does not reconstruct earlier evictions.
The initial CPU archive remains a correctness reference.
The policy smoke uses a bounded host collector, not the full vectorized ITC training loop.

At default pixel shape, one full record stores five RGB frames plus transition metadata.
The live raw bank therefore costs about fifteen megabytes per environment before replay references.
Report archive bytes separately from vector-bank bytes and event-encoding compute.
A reference archive cap must fail before mutation; it cannot discard pinned history to obtain a pass.
The reference pins full snapshots and RNG state; its storage cost is unsuitable for every production replay transition.
The replay journal now stores sparse selection checkpoints and ordered changes with persistent restoration.
Unchanged decisions advance a high-water mark without copying the RNG state.
The journal retains immutable payloads until their replay anchors are released.
The collector must never reuse a released life ID.
Production replay population sizing and full trainer recovery remain unverified.

### 12.4 Predictive appraisal and bounded reader

The prior prediction uses the existing recurrent state.
The memory-conditioned prediction uses that state and the retrieved event content.
Both predict the same anchored observable outcomes at horizons of four, sixteen, and sixty-four interactions.
Use observation tokens or other explicitly observed targets; do not use hidden body, inventory, position, or achievement dictionaries.
Mask outcome targets across reset boundaries and handle continuation targets separately.
These forecasts describe the collection-policy distribution; they are not arbitrary-action counterfactual predictions.
Realized future actions cannot enter the earlier forecast.

The controller receives current state, prior forecast, retrieval state, and the preceding read.
It emits four bounded controls over three retrieval updates.
Use the saved blueprint's low-rank metric and bounded event-specific bias.
The first fixed orthonormal control basis is a valid constrained implementation; learned encoders can orient features within it.
A learned basis would require its own orthonormality and gradient checks.
Bound keys, queries, and event-coupling features so bounded control has bounded effects.

Each microstep uses the analytic partial energy gradient with its control held fixed.
End-to-end training still differentiates through the complete unrolled controller and reader.
Do not construct a different dynamical system by differentiating the inner energy through the state-dependent controller.
Changing controls do not imply globally decreasing energy.
Finite reads do not establish quantized basin addresses or biological emotions.

The final read supplies gated residual contributions to the actor and critic.
Zero output projections with a nonzero gate preserve baseline initial outputs.
They initially give projection gradients, but policy gradients into the gate and reader are zero at that exact initialization.
A nondegenerate memory-conditioned prediction head can train the reader before those policy paths open.
Do not claim immediate policy-gradient flow to every new parameter from zero residual initialization.

### 12.5 Source-level integration and correctness gates

`nets/agent.py::Agent.__call__` and `Agent.loss` duplicate the encoder/recurrent/output path.
Both need identical retrieval and causal memory behavior.
Its existing agent uses Flax NNX; the old Linen PPO module is not a drop-in ITC adapter.
`train.py::build_rollout` and `collect_from_env` own real collection and replay insertion.
`build_buffer` owns replay fields; `collect_from_wm` owns imagination initialization.
`nets/world_model.py::init_cache` is a transformer KV cache, not an episodic bank.

The upstream replay sample length is twenty-one transitions.
The recurrent burn-in length is five transitions.
Neither supplies the proposed long memory prefix or longest forecast targets.
The smoke supplies causal journal selections and builds forecast labels offline from a longer real rollout.
Production integration still needs those selections attached to upstream replay and imagination starts.
No target-sampling extension may change the online agent's information access.

Pin writer, encoder, tokenizer, preprocessing, and stochastic transformation versions.
Re-encode historical selected events consistently and invalidate incompatible caches.
Preserve event identity and historical selection when refreshing representations.
Keep imagined rollouts' factual bank read-only initially, with separate temporary branch state.
Never commit generated transitions to the factual event archive.

The upstream checkpoint path does not preserve every live environment, GRU, random-key, and training-loop state.
Exact interruption recovery requires those states, real-step counters, event archives, snapshots, and sampler state.
Until implemented and tested, do not advertise exact resume or depend on long interruptible training without accounting for restarts.
The scoring/reset path has a source-derived terminal-achievement concern.
`scripts/audit_itc_contract.py` runs its known-answer case against the pinned source without training.
Record the measured outcome before deciding whether a separately labelled scorer repair is necessary.
The executed terminal-only achievement case failed in the pinned logger.
The native returned achievement was true, while the logger recorded false.
The audit command exited with its declared failure status and preserved the JSON outcome.
This establishes a logger counterexample, not the frequency or size of score error in the published training runs.
A benchmark scorer must pass this case before promotion; historical reported scores retain their original label.
The replacement `organism/envs/itc.py` reads terminal observations and achievements before one explicit reset.
Its fake terminal cases and native Craftax 1.7.0 pixel reset/time-cap cases pass.
Use this replacement consistently across corrected B0 through B3 runs, without the upstream logger or autoreset wrappers.
This does not repair or reinterpret historical published runs.

### 12.6 Competitive arms and interpretation

| Arm | Additions | Reader |
|---|---|---|
| B0 | Reproduced ITC | Original agent |
| B1 | Shared factual bank and predictive heads | Strong goal-conditioned iterative attention |
| B2 | Same records, heads, information, and useful read count | Control chosen once per decision |
| B3 | Same package and control dimension | Feedback control updated within retrieval |

B1 versus B0 tests the memory-and-prediction package.
B3 versus B1 tests the proposed constrained reader against ordinary access.
B3 versus B2 tests feedback within retrieval.
Match tuning allowance, predictive heads, forecast availability, retention, event encoding, and target sampling.
Measure any residual parameter or compute difference rather than claiming exact parity without counts.

The primary endpoint is the cumulative achievement learning curve under the chosen contract.
Report per-achievement outcomes, normalized return, survival, threshold-reaching time, and training/inference costs.
Never omit a seed that fails to reach the threshold.
Development checkpoints include quarter, half, and full budget.
Use fresh training seeds after selecting a configuration; ten per retained comparison is the intended scale, subject to registered variance and resource decisions.
Many episodes do not replace independent training replication.

Predictive ablations must separate forecast information from representation gradients.
For an information-matched gradient comparison, use a common fixed forecast provider while varying auxiliary predictive training.
Simply detaching a forecast that changes between arms does not make their information identical.
Keep the existing world model and replay distribution fixed for the first reader comparison.
Add memory-conditioning to the world model only if contradictory imagined training becomes a measured limitation.

Run symbolic history, need-change, tool-acquisition, interruption, and content/control interventions alongside early pixel development.
Diagnose retained information, selected content, navigation, prediction, and policy execution separately.
An observed-history diagnostic selector is not a universal memory upper bound or a benchmark competitor.
Use local geometry prospectively, with fixed competitors and explicit nonlinear approximation limits.
If ordinary attention wins, preserve any useful memory-package gain and withdraw a reader-specific advantage.

### 12.7 Execution boundary and next milestone

The policy adapter completed its bounded GPU integration gate.
The shared branch includes event encoding, ordinary attention, controlled retrieval, prediction losses, and actor/value residuals.
Collection and PPO loss use the same causal selection and forward path.
Coarse observed pixel summaries supply the first forecast targets; named body/inventory decoding remains unimplemented.
The full-cycle bridge now connects tokenizer/world-model fitting and factual-bank imagination.
Its bounded GPU cycle passed for every arm; the continuing benchmark trainer remains unimplemented.
No competitive Mantle run exists.
Record actual checks, failures, and remaining integration work in STAGE_REPORT.
Keep the official source pin and raw contract-audit outputs on cpu-angad.
Do not modify the upstream clone during inspection.

The paper reports about forty-eight GPU hours per full-budget training seed on a single RTX 3090.
The earlier short symbolic quote cannot cover this competitive experiment.
The completed policy smoke ran B0, ordinary attention, constant control, and feedback control in separate processes.
Each process collects sixty-five real interactions and performs one PPO update.
Each memory arm uses the declared full bank capacity and a separately capped archive.
The job stops after the first failed mode; it cannot silently omit or replace that arm.
The job does not train the world model, generate imagined data, or estimate sample efficiency.
Use `scripts/run_mantle_smoke.py` with the pinned requirements and the inspected official source revision.
Dry-run mode prints the complete commands without allocating model parameters or creating output directories.

The following quote describes the completed policy lease, not authorization for another launch.
The proposal uses one RTX 3090 with a GPU bid ceiling of ten cents per hour.
The lease limit is four hours from the creation request, including setup and recovery.
The expected wall time is two to four hours.
Selected storage is thirty gigabytes.
The estimated total is fifty-five cents, with a proposed dollar spending cap.
The compute log owns the live offer identity and approval status.
Changed rates, replacement rentals, or expanded experiments require a new quote.

Arm the existing external destruction guard before staging or setup.
Use a forty-five-minute setup limit and a two-hour job limit.
The creation-anchored lease limit remains controlling if readiness or transfers consume time.
The GPU allocator is capped at eighty-five percent.
The smoke checks allocator allowance and physical free memory before model initialization.
The physical query must expose exactly one GPU and cover the remaining allocator allowance.
This point-in-time check does not reserve physical memory against another process.
Run one process at a time and record allocator telemetry.
The raw event archive and replay journal each have an explicit byte cap.
They fail rather than discard causal history if a cap is reached.
Stop on nonfinite policy output, loss, gradient, archive overflow, timeout, or source mismatch.
Recover source identities, environment freeze, logs, raw rollouts, journals, and parameter checkpoints to cpu-angad.
Destroy the instance after recovery and verify its absence through an unfiltered provider listing.
Provider API availability and controller uptime remain external limits on deadline enforcement.

Measure throughput before quoting longer development or confirmation runs.
No paid launch, resumed rental, or expanded spend is authorized by this specification.
The existing global requirement for a quoted yes before each launch remains in force.

The next gate uses `organism/train/itc_world_model.py` for one complete scheduler cycle per arm.
It retains the pinned world-model architecture and uses the corrected environment consistently across arms.
It records a source-copy correction to both integer terminal-copy masks in the upstream sampler.
The original source clone remains intact; each executed copy, diff, and identity belongs in the run artifacts.
Preserve the failed known-answer source behavior rather than relabeling this gate as an unchanged published reproduction.
The boolean-times-infinity concern failed its counterexample and is withdrawn.

The proposed cycle collects ninety-six real interactions from one stream per arm.
It performs one real policy update, one tokenizer/world-model fitting stage, and one imagined policy update.
All update and minibatch counts are one; replay contains at most five hundred twelve rows.
The schedule overrides remove benchmark warmup and are debug settings, not a competitive recipe.
Forecast supervision uses real data only.
Each imagined branch binds the factual bank available at its recorded anchor.
After a predicted reset, the branch cannot recover access to the previous life's bank.
Collection and loss replay must use the same invalidation mask.
The optimizer must own the wrapped policy before any update.

Acceptance requires completed non-test stages, finite outputs and gradients, expected update counters, and saved causal acquisition artifacts.
Verify the actual configured token decoder, parameter restoration, and independent raw-row reconstruction before longer training.
Record partial failures without assuming an update did not occur.
Use the existing runner and bootstrap with an explicit full-cycle selection, the separate dependency recipe, and the existing time limits.
The policy lease is destroyed; this expanded gate requires its own quote and explicit approval.

The separately approved full-cycle lease is now complete and destroyed.
Every arm passed the declared cycle and independent source-row reconstruction.
The stage report owns its artifacts, failed recovery attempts, metric correction, and limits.
Logged GPU windows contain no reset-before-frame event, so they do not establish boundary-invalidation behavior.
The positive boundary evidence comes from the configured CPU sampler and calibrated fixtures.
No benchmark or efficacy claim follows.

### 12.8 Provisional next milestone: continuing training and replay ownership

Question: can the corrected agent continue across collection cycles while retaining causal memory under the original ITC schedules?
The closest implementation is the pinned upstream training loop, with the validated Mantle branch added consistently.
The strongest implementation alternatives are accidental reinitialization, discarded memory groups, changed update schedules, and released replay anchors.
Passing another isolated `run_cycle` does not discriminate those failures.

Initialize collector, codebook, normalization, and RNG once per run.
Restore the original real, tokenizer, world-model, and imagination schedules through the existing configuration.
Keep the debug gate's limits as a separate execution boundary.
Pack real learner minibatches separately rather than building one unrestricted descriptor table.
Retain every factual-bank group during imagined collection and replay.
If gradient accumulation is necessary, preserve optimizer counts and full-minibatch target normalization.
Weight forecast gradients by valid-channel counts rather than averaging unequal masked losses.
Validate deterministic full-versus-chunked gradients on a known-answer case before interpreting parity.

Connect `EventReplayJournal.release_before` to actual valid replay occupancy and active collector anchors.
Use Flashbax occupancy metadata rather than treating unfilled buffer rows as observations.
Protect pending learner views while reclaiming history.
Use a monotonic life-key allocator before removing registry entries.
Reconstruct retained views after reclamation and reject released anchors.

The proposed discriminating pilot uses two continuing cycles and the production batch.
A small replay should force overwrite.
A declared shortened warmup should exercise imagination within that pilot.
Retain the original inner schedules and record every deliberate override before launch.
Include a positive boundary instrument because natural saved windows may not contain the required event.
The short pilot cannot establish steady-state bank capacity; include a separate filled-bank instrument before promoting that claim.
The primary readouts are state continuity, exact update counts, retained-view equivalence, and collection-versus-loss agreement.
The pilot is a software validation, not a learning comparison.

Measure its memory requirements before quoting compute.
The single-stream envelope cannot authorize production-sized tensors.
Stop on causal-view disagreement, missing groups, incorrect counters, nonfinite values, or resource-cap failure.
Implement and verify the concrete job before requesting its next quoted launch approval.

### 12.9 Continuing validation and exploratory early learning

This milestone implements section 12.8 and begins actual learning comparisons.
It does not replace the later million-interaction benchmark and independent training replications.
Question: does feedback-controlled retrieval improve early achievement acquisition or frozen-policy survival relative to ordinary iterative memory access?
The closest implementation is the pinned ITC trainer with corrected Craftax and the recorded sampler correction.
The strongest alternative explanation is auxiliary prediction, extra parameters, or additional computation rather than useful control of factual memory.
The matched reader comparison and frozen-checkpoint interventions are the next discriminating tests.

First run the production-batch continuing pilot for all four readers.
Each pilot uses two collection rounds and retains the published inner update schedules.
The pilot replay has one round of capacity, forcing overwrite.
Its shortened warmup admits imagination in the second round.
Require exact counters, finite values, retained-view agreement, and successful final parameter persistence.
Restore the feedback pilot checkpoint in a fresh process before starting longer learning.
Failure stops the job; do not skip or replace a failed arm.
The existing configured-sampler positive boundary instrument remains separate from natural logged coverage.
Filled-bank steady-state behavior remains unverified until an appropriate instrument or actual history covers it.

After passing those gates, train fresh attention and feedback-control agents with development seed zero.
Use the original replay capacity and warmup for both runs.
Neither agent inherits pilot weights, replay, optimizer state, or history.
The real-interaction budget per agent is 101376, comprising complete parallel collection rounds.
The published schedules, architecture, factual events, predictive losses, retention policy, and useful read count remain matched.
Record parameter, wall-time, optimizer, and allocator differences rather than claiming matched compute automatically.
On-policy observations may diverge after policy behavior diverges.

The primary exploratory readout is the pooled completed-episode achievement score at each acquisition prefix.
Reconstruct it from terminal achievement rows rather than trusting saved summaries.
No completed episodes means the score is unavailable, rather than an observed zero.
Also report per-achievement success, episode return, live-life ages, failures, and actual interaction counts.
These development runs guide further work; they do not establish training-run stability or a leaderboard result.
The replication unit is an independently trained agent, not an evaluation episode.

Evaluate each final checkpoint on the fixed world-seed interval owned by `organism/eval/itc_mantle.py`.
Use the first life only, with the evaluator's fixed horizon and shared episode-specific random streams.
Run ordinary and empty-memory conditions for both agents.
Run zero-control intervention for feedback control.
The pilot restoration gate uses the ordinary condition only.
Do not tune the model against these fixed worlds during this job.
Any later adaptive use makes these worlds development evidence and requires fresh confirmation worlds.
Frozen evaluation achievement scores are secondary horizon scores, not the published cumulative training score.
Report censoring explicitly and preserve available rows from failed evaluation episodes.
The interventions test conditional reliance, not biological emotion or architectural novelty.

Preserve every real acquisition before updates.
Store all compact imagined outputs, anchors, validity masks, random keys, and observation identities.
For learning runs, retain full imagined frames at updates zero, one, last, and each fiftieth update per round.
The pilot retains full frames throughout.
This selection is fixed before outcomes and supports no reconstruction claim for unsaved imagined frames.
Persist weights at the declared cadence and at the final round.
Bind checkpoint mode, seed, interaction count, and file identity to the immutable run configuration.
These are evaluation snapshots, not exact trainer recovery.

Use the existing runner and bootstrap with explicit training selection.
Their dry run owns the complete command sequence before launch.
Use a shared job deadline, separate setup limit, aggregate artifact allowance, and bounded per-child logs.
The external creation-anchored lease guard remains mandatory.
Stop on the first failed stage, nonfinite checked value, released causal anchor, source mismatch, or resource cap.
Keep failed and timed-out branches in the final accounting.
Recover all outputs to cpu-angad and verify file identities before destroying the rental.

The GPU planning envelope is thirty-four GiB; it is not a measured peak.
The host planning envelope is twenty-four GiB.
The initial quote uses a larger-memory GPU to retain the original world-model minibatch.
Check actual world-model initialization equality and compiled memory accounting before substantial updates.
Input growth fails explicit archive and artifact caps rather than expanding them automatically.
The compute log owns the concrete offer, price, deadlines, spending cap, and approval.

After recovery, reconstruct source-row metrics independently and attempt to falsify any apparent gain.
Use measured throughput and development variance to prepare the next benchmark quote and replication design.
Freeze consequential confirmation decisions before inspecting fresh confirmation outcomes.
Complete the project with verified benchmark evidence, reproducible code, and an honest report of gains, losses, and unresolved limits.

## 13. Evolved meta-parameter schedules, 7 Dec 2026

Manas asked to record this plan on 7 Dec 2026.
The formal statement is in `../../organism-theory-2026-10/THEORY.md` section 10.
This section adds a research line. It does not reopen the stopped Mantle runs of section 12.
No code exists for this section. No launch is authorized.

### 13.1 Decisions

| Item | Decision | Source |
|---|---|---|
| Fitness | Crafter score AUC: the mean score over the evaluation checkpoints of one lifetime | Manas, 7 Dec |
| Secondary readout | Reward %, reported beside each score | Section 9.5 |
| Lifetime | Training from random initial weights for a fixed number of environment steps | Proposed 7 Dec; Manas did not object. Confirm before the Phase 4 quote |
| First algorithm | Line A (PPO + GRU), organism track | Built; 20-seed baselines exist |
| Later algorithms | A Q-learning method; a Dreamer-type agent with a frozen pre-trained world model | Not built |

Pre-collected trajectories are not a training source; THEORY 10.10 gives the reason.
A frozen pre-trained world model is permitted. A learner trains in the model, and each selected genome is then checked in the real environment.

### 13.2 Metrics

One primary metric decides each comparison. The other metrics are descriptive.

| Group | Metric | Definition |
|---|---|---|
| Outcome | Crafter score AUC (primary) | As in 13.1 |
| Outcome | Reward % | Mean achievement unlock rate |
| Convergence | Steps to threshold | First checkpoint at or above a bar fixed before the runs. A seed below the bar at the end is censored, not dropped |
| Convergence | Final level | Score at the last checkpoint |
| Convergence | Late slope | Score change over the last two checkpoints |
| Convergence | Stability | SD between seeds; share of seeds with non-finite values |
| Compute | Inner cost | Environment steps, gradient updates and GPU-seconds for each lifetime |
| Compute | Outer cost | Genomes trained × the cost of one lifetime |
| Compute | Break-even count | Later runs needed before the saved steps repay the outer cost |
| Body | Lifespan, mean need deficit, death causes | Counted over all lives, not survivors only |
| Structure | Master-signal content | The learned $v$ of THEORY 10.5 |
| Transfer | $\rho$ | THEORY 10.8 |

### 13.3 Comparison grid

| Comparison | Held equal | Estimand |
|---|---|---|
| Family against family, one algorithm | Algorithm, network, environment steps, search trials, seeds | $\Delta^{\text{time}}$, $\Delta^{\text{generic}}$, $\Delta^{\text{body}}$ |
| Rank-1 against full $W$ | Family signals, search trials | Whether one master signal is sufficient |
| Search method against random search | Family, number of trained genomes | Value of the search method |
| Hand rule of SPEC_v5 §6.3 against the best genome | Algorithm, seeds | Cost of the hand-set rule |
| Genome from algorithm $a$, frozen, on algorithm $a'$ | Genome | $\rho$ across algorithms |
| Training schedule × acting schedule | Weights | Learning effect against acting effect |
| Pressure levels, with held-out levels | Family, search trials | Scaling law of THEORY 10.6 |
| Craftax-Classic to full Craftax | Genome | $\rho$ across tasks |

The replication unit is the trained seed. Search seeds and confirmation seeds are disjoint.
Rule 3 of this file applies: 20 seeds for each arm for a claim, 10 for a screen.
Report each family comparison at two search budgets, because a larger family is sampled less densely.

### 13.4 Phases

1. **Registry of signals and meta-parameters.** Each entry has a name, a range and a consumer. Check: with $W = 0$, the run is the existing fixed-temperature arm (same configuration, same deterministic output).
2. **Trainer that takes a genome.** Line A takes $(h^0, W)$ as an array, and `vmap` runs a population. Check: the SPEC_v5 §6.3 temperature rule, set through the new interface, gives the same temperatures as the old code path.
3. **Search loop and known-answer test.** Build a small task where the best temperature depends on need by construction, and a twin where it does not. Check: the search finds the planted sign in the first task and $W \approx 0$ in the twin.
4. **Line A search**, shared meta-parameters only, families of THEORY 10.4 and the rank-1 family. Then confirm each selected genome on fresh seeds against constants tuned with the same number of trials.
5. **Pressure levels** and the scaling-law fit with held-out levels.
6. **Second algorithm** and the transfer test.
7. **Module genes $g_m$**, one module for each arm, only after Phase 4 gives a result. Stage 2 showed that modules added together lowered the score.

Phases 1 to 3 are code and checks without research training.
Phases 4 to 7 each need a Vast.ai quote and an explicit yes before launch.

### 13.5 Memory and compute boundary

One Line A member holds about 48 environments × 96 steps × 1,400 floats × 4 bytes = 26 MB of rollout.
A population of 64 members holds about 1.7 GB before parameters, optimizer states and evaluation buffers.
The population size is a command-line limit, and a configuration above the declared memory cap must fail before allocation.
The runtime of one population on the organism track is not measured. Time one population before quoting Phase 4.

### 13.6 Blockers

- **Analysis host.** Section 9.6 names cpu-angad for CPU checks. That host is gone. No replacement host is chosen for Phases 1 to 3.
- **Historical artifacts.** Earlier results and weights were on S3 and cpu-angad. Their state was not inspected on 7 Dec. If they are lost, Phase 1 must rerun the fixed-temperature baseline, and the saved-weight evaluation of R3 is not possible.
- **Full Craftax.** The installed package contains it. The organism wrapper does not support it.
- **Dreamer-type agent.** The repository holds a design note only (`DREAMERV3_HOMEOSTASIS.md`). Its runtime on Craftax is not measured.
- **Prior work.** The citations in THEORY 10.1 and 10.10 that were named from memory need a `verified-research` pass.

### 13.7 Amendment, 9 Dec 2026

Manas gave these decisions in the chat of 7 to 9 Dec 2026.
This section adds to sections 13.1 to 13.6. It does not delete them.

| Item | Decision | Source |
|---|---|---|
| Step budget | 1M environment steps for each lifetime | Manas, that chat |
| 10M steps | Confirmation runs only, after a 1M result exists | Proposed in that chat; Manas agreed |
| Second task | Full Craftax | Manas, that chat |
| First run | Reproduce one published 1M baseline before any new method | Manas, that chat |
| Comparators | Every 1M comparison that the published tables list | Manas, that chat |
| Repository | `RavulapalliManas/homeostatic-rl-crafter` | Manas, that chat |
| Hosts | Contabo for code and CPU checks. Vast.ai for training, after a quote and an explicit yes | Manas, that chat; global compute rule |

The comparator values are in `PROVENANCE.md`: the Dedieu tables, the ITC tables and the Craftax scoreboard, all read on 9 Dec.

**Open decisions.** Each one needs an answer from Manas before the phase that uses it.

- **Seeds.** Manas asked for at most 3 seeds for each arm. Rule 3 of this file asks for 20 seeds for a claim and 10 for a screen. The published baseline uses 10 seeds.
  The published standard error of 1.11 score points over 10 seeds gives a seed SD of about 3.5 points.
  With that SD, 3 seeds for each arm detect a difference of about 8.0 score points at 80% power. Ten seeds detect about 4.4 points. Both values use a two-sided 5% test and a normal approximation.
  Recompute: `python3 -c "import math; sd=1.11*math.sqrt(10); print([round(2.8016*sd*math.sqrt(2/n), 1) for n in (3, 10, 20)])"`.
  Proposal: 3 seeds for screening inside the search, and 10 seeds for the baseline and for each schedule that a report names.
- **Lifetime.** Section 13.1 trains each lifetime from random initial weights. In that chat Manas proposed a genetic search that passes the end-of-cycle weights to the next generation.
  With inherited weights, the fitness of a genome depends on its ancestors. The comparison with a fixed schedule at equal steps is then no longer direct.
  Proposal: keep training from random weights as the primary design, and run inheritance as a separate, labelled arm.
- **Learned process reward.** In that chat Manas proposed a dense reward from a contextual model that has its own policy, as in the math-proof project.
  Three definitions are missing: the input of that model, the signal that trains it, and the choice that its policy makes.
  No design work starts before Manas gives these definitions.

**First run: reproduction of one published 1M baseline.** The package is `organism-crafter/scripts/baseline_repro/`.

- Target: Dedieu et al. 2025, Table 1, "Our best MFRL". The published values are 55.49 ± 1.33 % reward and 16.77 ± 1.11 score, mean and standard error over 10 seeds.
- Code: the pinned ITC code in a model-free configuration. A patch adds the learning-rate schedule of Dedieu Table 3 and a metrics file.
- Rule: `pass_rule.json`, fixed on 8 Dec. With 10 finished seeds, the reward must be in [51.73, 59.25] and the score in [13.63, 19.91]. An amendment of 9 Dec added descriptive outputs only.
- Order: the historical recipe (Craftax 1.4.5) first. The corrected-environment arm (Craftax 1.7.0, section 12.2) is a separate, labelled run.

Limits of this run, stated before it starts:

1. The run tests the ITC code. It does not test our trainer, and the schedule search will use our trainer. A later step must run the Dedieu recipe in our trainer and compare it with this run.
2. The ITC code differs from the paper text in four places: the CNN normalization, the advantage recursion at an episode end, the hidden state at collection, and the parameter count (54,535,896 against 55.6 M). `run_repro.sh` lists them.
   A REPRODUCED verdict shows that this code reaches the published values. It does not show that the two implementations are equal. A different verdict cannot name the cause.
3. The paper does not state its metric windows. The rule uses the windows of the ITC paper: the return over the final 50,000 steps, and a cumulative score.
4. The logger of Dedieu et al. is unknown. The ITC logger drops an achievement that first occurs on the terminal transition. The scorer reports the verdict for both counts. If the two verdicts differ, the result depends on the counting method.
5. Three seeds cannot give a verdict. The rule returns INVALID below 10 seeds.

One prior observation exists. The ITC authors reproduced the Dedieu model-based agent with this code (ITC Table 1).
Their return is 0.72 points above the published value. Their score is 3.02 points below it.
If the model-free mode has the same score difference, its score is 13.75. That value is 0.12 above the lower limit of the interval.

If the verdict is not REPRODUCED, the follow-up arms are, in order of code-change size: the advantage recursion with the cut of the paper; batch normalization in the CNN; the burn-in at collection.
Each arm changes one item and needs its own quote.

**Prior work to check.** That chat named OPEN (Goldie et al., 2024) as a comparator. This amendment did not verify it from the primary source. The citations of THEORY 10.1 and 10.10 still need a `verified-research` pass.

**Blockers of section 13.6, updated.**

- Analysis host: resolved. Contabo runs the CPU checks. It has 8 cores, 23 GiB of RAM and no GPU.
- Historical artifacts: not reachable. The AWS key is invalid, and `cpu-angad` and `t3-hub` do not answer (checked on 8 Dec 2026, 16:08 UTC). Phase 1 must run the fixed-temperature baseline again. The saved-weight evaluation of R3 is not possible.
- Full Craftax, the Dreamer-type agent and the prior-work check: unchanged.

### 13.8 Drive-reduction reward in the reproduced baseline, 9 Dec 2026

Manas asked for the homeostatic work to run beside the reproduced baseline on two rented GPUs. Manas approved this run in the chat of 9 Dec 2026.
This section is the protocol record. It was written before the launch.
The machine-readable protocol is `organism-crafter/scripts/drive_reward/protocol.json`. If this section and that file differ, the file governs.
This run is a screen under rule 3 of this file: 10 seeds for each arm. A screen picks a candidate and does not support a claim.

| Field | Value |
|---|---|
| Experiment | `drive_reward_itc_mfrl` |
| Question | Does a drive-reduction reward on food, drink and energy change the Crafter score of the reproduced model-free baseline at 1M environment steps? |
| Owner | Manas |
| Code | The pinned ITC code and the configuration of the baseline reproduction (`organism-crafter/scripts/baseline_repro/`), with a second patch, `organism-crafter/scripts/drive_reward/apply_drive_patch.py`. One item differs between the arms: the reward that the learner receives |
| Reward | Training reward = game reward + w × [D(b_t) − D(b_{t+1})]. D(b) = Σ (1 − b_k / 9)² over food, drink and energy. w = 1. The term is 0 on the last step of a life. Health is not in D: the game reward already pays 0.1 for each health point |
| Arms | Plain: no term. Drive: the term of the agent's own body. Yoked: the term of the neighbor environment, which does not depend on the agent's actions in its own environment |
| Seeds | 10 to 19 in each arm. The baseline reproduction used seeds 0 to 9 |
| Replay | One more run of the Plain arm on seed 0. It is descriptive and enters no test |
| Primary metric | Crafter score over all training episodes of a seed, from the upstream logger counts. This is the score of the baseline verdict |
| Primary contrast | Drive minus Plain. Welch t-test, two-sided, α = 0.05 |
| Manipulation check | Mean drive over the steps at life ages 100 to 199, Drive minus Plain. It passes when the difference is below 0 with p < 0.05 |
| Metrics | Every metric uses the game reward only. The added term enters no logged return |
| Selection rule | None. No seed is dropped or replaced. A crashed seed is rerun with the same seed number, and the crash is recorded |
| Data | Each run writes a metrics file in the baseline format and a body file with one line for each rollout |
| Scorer | `organism-crafter/scripts/drive_reward/score_arms.py`. It imports the scorer of the baseline reproduction |
| Resource limits | `COMPUTE_LOG.md`, entry "Drive-reward lease, 9 Dec 2026" |

**Why this learner.** Our PPO trainer scores 5.89 ± 0.51 on the unmodified game (10 seeds; `STAGE_REPORT.md`, "Final control"; the raw files are not reachable).
The reproduced baseline scores 16.13 ± 0.61 (10 seeds; `~/organism/results/baseline_repro_2026-12-09_all10/result.json` on Contabo).
A body reward that is tested in the weaker trainer cannot be compared with a published number. The term therefore goes into the reproduced code.

**Labels.** `score_arms.py` returns exactly one. `protocol.json` holds the full text.

| Label | Condition | What it changes |
|---|---|---|
| `INVALID` | An arm does not have 10 valid seeds | No result. The missing seeds are rerun |
| `HARM` | Score, Drive minus Plain: below 0, p < 0.05 | The term lowers the score in this learner at this weight |
| `GAIN_SUPPORTED` | Score, Drive minus Plain: above 0, p < 0.05. Score, Drive minus Yoked: above 0, p < 0.05. Score over the 18 achievements that are not need achievements, Drive minus Plain: above 0 | The term is a candidate. A confirmation with 20 new seeds for each arm is registered before it runs. Only that run can support a claim |
| `GAIN_NOT_SEPARATED` | The first condition of `GAIN_SUPPORTED` holds and one of the two others fails | The gain is not specific to the body signal, or it is in the four need achievements only. No statement about a body-specific effect follows |
| `NULL_DRIVE_FELL` | Score, Drive minus Plain: p ≥ 0.05. The manipulation check passes | The agent lowered its drive and the score did not change by a detectable amount. This form of the reward stops at this weight |
| `NO_CONCLUSION` | Score, Drive minus Plain: p ≥ 0.05. The manipulation check fails | The term did not lower the drive, so the run does not test the hypothesis |

**Alternative explanations and their controls.**

1. An added reward stream of any content changes learning. Control: the Yoked arm.
   Limit: the Yoked stream comes from the Yoked agent's own policy in the neighbor environment. Its distribution is not forced to equal the stream of the Drive arm. The scorer reports the mean and the SD of the added term in each arm.
2. The term pays directly for the behaviors of 4 of the 22 achievements: eat a cow, drink, eat a plant, and sleep (the achievement `WAKE_UP`). A gain in the 22-achievement score can come from those 4 alone. Control: the score over the 18 other achievements.
3. A change in life length changes the number of episodes and the time that each episode has for achievements. Control: the scorer reports the life length and the episode count of each arm.
4. The bars are full at the start of every life, so the mean drive over all steps rises with the life length. Control: the manipulation check compares the drive at equal life ages.
   Limit: the lives that reach age 100 are a selected set in each arm.
5. The machine and the date differ from the baseline runs. Control: the Plain arm runs on the same machine at the same time as the other arms. The comparison of the Plain arm with the 10 stored baseline seeds is descriptive.

**Properties of the term.**

- A refill of one empty bar to full pays 1 in total, the pay of one achievement. One point of refill from an empty bar pays 17/81 = 0.21. One point of loss from a full bar costs 1/81 = 0.012.
- Over one life, the undiscounted sum of the term equals −D of the state before the last step. Test 6 of `test_drive_reward.py` checks this on the real environment.
- `THEORY.md` section 4.3 gives the split of a drive-reduction reward under a discount γ. With the γ = 0.925 of this configuration, the term equals a potential-shaping term minus 0.075 × D(b_{t+1}) for each step.

**Design inputs.** The logs of the 10 baseline seeds shaped this design. They are exploratory. No outcome of an arm of this run existed when the protocol was fixed.

- In the final 50,000 steps, a baseline life lasts 241.67 ± 3.34 steps (n = 10 seeds).
- In that window, the baseline agent eats a cow in 93.03 ± 0.62 % of its lives and drinks in 56.74 ± 4.01 % (range over seeds: 39.19 to 75.73). It eats a plant in 0.00 %.
- Source: `~/organism/results/checks/homeostatic_design_inputs_2026-12-09/baseline_need_stats.json` on Contabo, written by `baseline_need_stats.py` in that folder.
- Power: with the between-seed SD of 1.935 of the baseline score, 10 seeds against 10 detect a difference of 2.58 score points at 80% power (Welch, two-sided 5%, Monte Carlo with 400,000 draws; `power.json` in that folder). The SD of a new arm is unknown.

**Changes after the approval.** Manas approved the design in the chat before these five changes. None of them changes the arms, the seeds, the reward, the primary metric or the cost.

1. The manipulation check uses the drive at life ages 100 to 199. The approved text named the mean drive over all steps. Reason: alternative 4 above.
2. The approved text said that the Yoked term has the same distribution as the Drive term. That statement was too strong. See the limit of alternative 1.
3. The replay run is not expected to repeat the stored seed 0 exactly. The run does not set deterministic GPU operations, to match the baseline runs.
4. The body log has its own file with one line for each rollout. The upstream logger writes a line only for a rollout in which a life ends. A body log in that line would drop the rollouts with no life end, which are the rollouts with the longest lives.
5. The last line of the metrics file records the number of GPUs that the run saw, and the scorer rejects a run that saw more than one. The upstream trainer takes a multi-GPU path when it sees 2 GPUs. The baseline runs did not use that path.

**Closest prior work.** Yoshida and Kuniyoshi own the homeostatic agent on Crafter with a drive-reduction reward (`PROVENANCE.md` at the repository root, entries of 15 Oct and 9 Dec 2026).
By default, their environment pays the drive reduction on health, food, drink and energy in place of the game reward. Their project page reports 5B training steps and survival for up to 10,000 steps.
Not found in the visible text of their project page or in their environment code on 9 Dec 2026: an arm with the game reward plus the term, a yoked control, a Crafter score, and a result at 1M steps. The figures of the page, the paper and the training repository were not read.
This run makes no novelty claim. A `verified-research` pass is necessary before any external statement.

**Limits, stated before the run.**

1. The run tests one weight, one form of the drive, one learner, one step budget and Craftax-Classic 1.4.5.
2. Ten seeds for each arm are a screen. No label of this run supports a claim.
3. A null result does not exclude a difference below 2.58 score points.
4. The pixel observation shows the four body numbers in every arm. The run does not test what the agent can observe.
5. The Yoked limit of alternative 1 holds.
6. Limits 1 to 4 of the baseline reproduction in section 13.7 hold for all arms.

**Checks before the launch.** All checks ran on the Contabo CPU on 9 Dec 2026 UTC. No check ran on a GPU.
The outputs are on Contabo in `~/organism/results/checks/drive_reward_checks_2026-12-09/`. Attempt 2 is the passing attempt (04:06 to 05:11 UTC).

1. Reward module, `test_drive_reward.py`: 8 of 8 tests passed (`test_drive_reward.log`). Each expected value was computed by hand.
   Tests 6 and 7 use the real environment. In test 6, an agent that does nothing for 100 steps has the bars 6, 5 and 6, and the sum of the term is −34/81.
   In test 7, the last step of a life pays 0. Without that rule, the reset would pay 149/81.
2. Scorer, `test_score_arms.py`: 7 of 7 tests passed (`test_score_arms.log`). Inputs with a chosen answer give each of the six labels. Test 5 holds the inputs that the scorer must reject.
3. Patched trainer, four short runs of `train.py` with one seed, 8 environments and 4 rollouts of 768 steps: the baseline code, and the patched code in the modes plain, own and yoked.
   `compare_smoke.py` passed 8 of 8 checks (`compare.json`).
   - Plain equals the baseline code on every key of every metrics line, without the two memory keys. The patch does not change a run with no term.
   - Own and Yoked differ from Plain in rollouts 3 and 4, and Own differs from Yoked in those rollouts. The term reaches the learner, and the Yoked term is not the Own term.
   - The body lines of rollout 2 are equal in the three modes. The cause was not tested. Rollout 2 follows the first policy update.
   - The sum of the added term is 0 in Plain. It equals the sum of the own term in Own (exact) and in Yoked (gap 5.6e-17 at most).
   - Each body file holds one line for each rollout. The ended lives of each rollout are equal in the body file and the metrics file.
   - Each run reports 1 device. Peak host memory: 8.02 to 9.02 GiB (`max_rss_kb` of the four finished lines).
   - Longest body line: 787 bytes. A full run writes 217 lines, which is under 1 MB for each run.
4. Launcher, `run_arms.sh` with stand-ins for the GPU tools, the package installer and `train.py`: `dryrun_check.py` passed 9 of 9 checks (`dryrun/dryrun_check.json`).
   The dry run clones the pinned code from GitHub, applies both patches, runs the three self-tests, and runs 31 stand-in jobs in two queues.
   One stand-in job fails on purpose. The launcher records it, renames its two files, ends with exit code 6, and the scorer returns `INVALID`.

**Failures that the checks found.** Each one was found before the launch.

1. The flag `--drive_mode=off` stopped the plain run of attempt 1 at its start (exit code 1 after 32 s). `train.py` reads each flag value as YAML, and YAML reads `off` as the boolean `False`.
   On the instance, this failure stops the 10 Plain runs and the replay. Fix: the mode name is `plain`. Test 8 of `test_drive_reward.py` reads the flags of each arm with the parser of `train.py`.
   The dry run of attempt 1 passed 9 of 9 checks with this failure present, because its stand-in for `train.py` does not use that parser. The record is in `attempt1_failed/`.
2. The upstream logger writes a metrics line only for a rollout in which a life ends. A body log in that line drops the other rollouts. Fix: change 4 above.
3. The first version of test 6 expected that no idle life ends in 100 steps. A zombie ended the life in 3 of 8 environments. The test now handles an ended life. Its known answer, −34/81, did not change.
4. The first self-check of `power.py` tested the wrong property. It was replaced before the power value was used.

**Not checked before the launch.**

- No run of the patched code on a GPU. The run time of one seed with the patch is not measured.
- The speed of two runs at the same time on one host.
- The trainer on a machine with 2 GPUs. The launcher gives each run one GPU, and the scorer rejects a run that reports more than one device.
- Whether the CPU overhead of the body log is material. The four short runs shared the CPU with the dry run, so their times are not comparable.

**Outcome.** Added at 22:44 UTC on 9 Dec 2026, after the run. The lines above are unchanged.

- Label: `NULL_DRIVE_FELL`. Drive minus Plain on the score: −0.24 points, 95% interval −2.74 to 2.26, p = 0.840, n = 10 + 10. The manipulation check passes.
- `STAGE_REPORT.md`, entry "Drive-reward screen: result, 9 Dec 2026", holds the values, the secondary metrics and the second calculation.
- Limit 3 gave 2.58 score points before the run. The measured half-width of the 95% interval is 2.50 points.
- The run time is now measured: one run takes 2,787 s to 3,222 s with two runs at a time on one host (`COMPUTE_LOG.md`).
- By the label rule, this form of the reward stops at this weight.

### 13.9 Life-end diagnostic, 10 Dec 2026

This section is the protocol record of a diagnostic. It was written at 07:22 UTC on 10 Dec 2026, before any GPU run with the life log.
No approval for a launch exists at the time of this record. A launch needs a quote and a yes from Manas (`COMPUTE_LOG.md`).
The machine-readable protocol is `organism-crafter/scripts/drive_reward/protocol_life_ends.json`. If this section and that file differ, the file governs.
This run is a screen under rule 3 of this file, with 5 seeds for each arm. It picks the next experiment and supports no claim.

**Why this run.** The screen of section 13.8 gave `NULL_DRIVE_FELL`: the Drive agent had fuller bars, and its score and its life length did not rise.
The life-age addendum of 10 Dec 2026 (`STAGE_REPORT.md`) reads the stored logs. No step before life age 150 has an empty bar, and an estimated 34.6% of the Plain lives end before that age.
The stored logs do not hold the cause of a life end, and they do not hold whether the agent slept at the end.

| Field | Value |
|---|---|
| Experiment | `life_ends_itc_mfrl` |
| Question | In the reproduced model-free baseline at 1M environment steps, what takes the health of the agent and what ends its lives? Does the drive-reduction reward change the share of lives that end while the agent sleeps? |
| Consequence | The answer decides if a reward on food, drink and energy has room to change survival in this setting. It picks the next reward variant or the next setting |
| Closest earlier evidence | The scripted-policy diagnostic of 27 Sep 2026 (`STAGE_REPORT.md`): 84% to 97% of deaths by creature attack, in another wrapper. Line A: the share of deaths while asleep rose with the pressure (`DEVELOPMENT_v6.md`). The prior-work reading of section 13.8. No new literature search was made for this diagnostic |
| Strongest alternative | The needs rule takes a large part of the health early in a life, and a creature gives only the last loss. The cause of the last loss would then hide the needs. The primary value counts all health loss, not the last loss |
| Owner | Manas |
| Code | The code of section 13.8 with one addition: `drive_reward.install_life_log`, set by `--life_log=True`. It replays the game stages up to the mob update beside the game step, with the same key, and adds keys to `info`. It changes no state, reward, key or observation |
| Arms | Plain (mode `plain`, weight 0) and Drive (mode `own`, weight 1). The Yoked arm is not in this run: in the screen, none of its six body and need rows differed from Plain with p below 0.2 (`STAGE_REPORT.md`) |
| Seeds | 20 to 24 in each arm. They are new. The screen used 10 to 19 |
| Life log | For each step: the health that creatures took, the health that the needs rule took, the health that the recovery gave, the light level. For each life end: one cause (creature, needs, lava, time, other; the rule of `SPEC_v5.md` section 16.3), with the asleep flag, the light level, the empty-bar flag and the life-age bin |
| Primary value | `needs_loss_share` in the Plain arm: the health that the needs rule took, divided by the health that the needs rule and creatures took, over all steps of a run. Statistic: the 95% t interval over the 5 seeds |
| Registered contrast | `end_asleep_share`, Drive minus Plain: the share of life ends with a sleeping agent before the last step. Welch t-test, two-sided, α = 0.05 |
| Secondary values | All other values of `score_life_ends.py`: cause shares, loss rates, end rates for each life-age bin and cause, the last 250,000 steps, the Crafter score. Exploratory, with no multiplicity correction |
| Selection rule | None. No seed is dropped or replaced. A crashed seed is rerun with the same seed number, and the crash is recorded |
| Data | Each run writes a metrics file in the baseline format and a body file with one line for each rollout. No checkpoint is written |
| Scorer | `organism-crafter/scripts/drive_reward/score_life_ends.py` |
| Runner | `PLAN=life_ends run_arms.sh`: 5 runs for each GPU, one run at a time on each GPU |
| Resource limits | `COMPUTE_LOG.md` holds the lease entry after the approval. Quote sent on 10 Dec 2026: 2 × RTX 3090 on demand, 4.4 hours, 1.70 USD, hard stop 6 hours and 2.40 USD |

**Labels.** `score_life_ends.py` returns exactly one. `protocol_life_ends.json` holds the full text.

| Label | Condition | What it changes |
|---|---|---|
| `INVALID` | An arm does not have 5 valid seeds | No result. The missing seeds are rerun |
| `NEEDS_MINOR` | The upper end of the interval of the primary value is below 0.25 | The needs rule takes a small part of the lost health. A reward on the three need bars has little room to change survival at this step budget. The next variant addresses the creature risk, or the work moves to another setting |
| `NEEDS_MAJOR` | The lower end of the interval is above 0.50 | The reading of the life-age addendum is wrong. A reward on the needs stays a candidate |
| `NEEDS_MIXED` | Neither condition holds | No decision follows from the primary value. The cause shares and the end rates by life age are reported as secondary values |

**Limits, stated before the run.**

1. The primary value measures what takes health. It does not measure the life length that an agent with no needs rule would gain. Health recovers, so losses do not add up to a life end.
2. The cause of a life end is the cause of the last loss. `end_creature_empty_bar_share` and the losses for each life-age bin bound the lives that lose health to the needs rule and end by a creature hit.
3. The registered contrast has 5 seeds for each arm. Its power is not known: the seed-to-seed SD of that share is not measured.
4. The thresholds 0.25 and 0.50 are choices made before the run. They have no external calibration.
5. One weight, one form of the drive, one learner, one step budget, Craftax-Classic 1.4.5.
6. The seeds are new, and one seed number does not fix a run on a GPU (section 13.8, replay of seed 0). The arms are not paired by seed.

**Checks before the launch.** All ran on Contabo on the CPU, in units with a memory limit. Folder: `~/organism/results/checks/life_log_checks_2026-12-10/`.

- `test_life_log.py`, 5 of 5 tests. Its output: `test 1: 9 known answers`; `test 2: 8000 steps equal the game; 214 steps with a creature hit; 53 life ends {'creature': 53, 'needs': 0, 'lava': 0, 'time': 0, 'other': 0}`; `test 4: 16 life ends through the wrappers {'none': 0, 'creature': 16, 'needs': 0, 'lava': 0, 'time': 0, 'other': 0}`.
- Test 2 continues the replay to the end of the step with the functions of the game and compares 22 state fields with the game state on each step. A wrong key path or stage order fails it.
- `test_score_life_ends.py`: 5 of 5 tests. Each expected value was computed by hand from planted lines. The planted faults give `INVALID`.
- Earlier tests, with no test changed or removed: `7 of 7 score_arms tests passed`; `8 of 8 drive_reward tests passed`.
- Four short runs of `train.py` (8 environments, 4 rollouts of 768 steps, seed 0), with the log on and off, in the modes `plain` and `own`. `compare_life.py`: all checks pass.
- Log on against log off, mode `plain`: every metrics line and every earlier body value is equal (4 rollout lines, steps [768, 1536, 2304, 3072]; 4 body lines). Mode `own`: equal (4 rollout lines, steps [768, 1536, 2304, 3072]).
- Life-log sums of the short runs: mode `plain`, 22 life ends, causes [0, 22, 0, 0, 0, 0], creature loss 229.0, needs loss 0.0; mode `own`, 21 life ends, causes [0, 21, 0, 0, 0, 0], creature loss 229.0, needs loss 0.0.
- `test_lease_watch.sh`: `2 of 2 lease_watch cases passed`. Case 1: the stub provider changes the address after the first poll, and the watcher reaches the instance at the new address. Case 2: with an address that never changes, the watcher reaches nothing and ends at the hard stop.
- 8 of 8 units of the check chain ended with exit code 0.

**Differences from the first plan of these checks.**

- The planned check "health before, minus the losses, plus the recovery, equals health after" is true by the construction of the log, so it cannot fail. Test 2 replaced it.
- The watcher keeps the rule of 9 Dec 2026 for the hard stop: at the hard stop it destroys the instance, with or without a verified pull. The change of 10 Dec 2026 is the address read at each poll.

**Not tested before the launch.**

- No run with the life log on a GPU. The replay adds game stages to each step, and its run-time cost on a GPU is not measured.
- In the tests with random play, no life ended by the needs rule, by lava or at the step limit. Those causes are covered by the hand-built cases of test 1 only.
- The short runs hold few life ends, so the cause counts of a trained agent are not known.

**Outcome.** Added on 10 Dec 2026 after the run. The lines above are unchanged.

The label is `NEEDS_MINOR`. `needs_loss_share` in the Plain arm is 0.0452 ± 0.0034 (n = 5), with a 95% interval of 0.0358 to 0.0546.
Registered contrast: +0.0362 `end_asleep_share`, Drive minus Plain, p = 0.0046, 95% interval +0.0149 to +0.0574 (n = 5 + 5).
The "Not tested before the launch" items now have measured values: the 10 runs took 2,932 s to 3,224 s on the GPU, and a trained Plain agent has 0.0673 of its life ends by the needs rule and 0.0220 in lava.
`STAGE_REPORT.md`, entry "Life-end diagnostic: result, 10 Dec 2026", holds the values, the limits and the second calculation. `COMPUTE_LOG.md` holds the lease.
The resource-limits row above keeps the first quote of $1.70. The approved quote was $1.76 with a hard stop of $2.52, and the charge was $1.99.
No human reviewed this result. A screen supports no claim.

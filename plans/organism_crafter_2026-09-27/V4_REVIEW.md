# Review of SPEC_v4.md (27 Sep 2026)

Numbers come from `research/organism-crafter/scripts/check_v4.py` (run on the L40S, 27 Sep) and from `results/diag/deaths/*/logs.npz` and `results/stage2b/*/logs.npz` on the box and in S3.

## Verified against Craftax 1.6.1 (§20)
- 20.1: 17 block channels, 4 creature channels (zombie, cow, skeleton, arrow). Light level and sleeping are the last two floats of the symbolic observation.
- 20.2: EnvParams exposes spawn_zombie_base_chance 0.02, spawn_zombie_night_chance 0.1, spawn_skeleton_chance 0.05, spawn_cow_chance 0.1 and day_length 300.
- 20.3: stepping copies of a state with all 17 actions takes 4.4 ms for 48 environments, against 3.8 ms for one action.
- 20.4: the same reset key gives an identical world.
- 20.5: closed earlier (see STAGE_REPORT.md).
- 8.1: analytic path integration made 1 error in 8,591 steps (random policy, 64 environments, 300 steps), with 0 ambiguous steps.
- 1.2 precision: needs damage comes every 16 steps awake and every 32 asleep, and the energy need counts as met while asleep.

## Blocking: the implementation would be wrong as written
1. §9.3 and §10.2: the next-state prediction cannot see a_t. The tokens carry a_{t-1} only, so the model cannot tell the true next state from the other-action negatives, and imagined actions cannot change imagined states.
2. §4.1 and §4.2: price units. The v4 prior has no 1/(1−γ) factor. At the median deficit, λ is 0.123 against λ_ref 17.3 (ratio 0.0071), so temperature, ω and κ barely move. λ then jumps about 100× when ζ ramps to the learned price, which is in value units. v4 also switches to a forward difference, which prices spending at 0 when the body is full; v3 used a backward difference.
3. §3.3: darkness alone drives safety to 0 every night. With no creatures, safety is 0.96 at step 50 and 0.00 at step 220, and it sits at 0 on 88 of 600 steps. At full dark the equilibrium is −0.20. Sheltering cannot raise it, because Θ ignores enclosure.
4. §9.7 and §10.1: of 17 actions, only 4.6 give distinct next views per state, and 47% of cells have identical content under every action. At those cells the negative equals the positive, so the per-cell InfoNCE terms and acc_k ties carry no signal.
5. §5.4 factual error: the heuristic detectors were never built or tested. The Stage 0 test (0 mismatches over 37,077 steps) validated the exact method, which steps the game with achievements zeroed.
6. §8.7: "nearest food" cannot be answered. Cows are creatures, and the memory stores only block type and a hostile flag.

## Weakening
7. §5.1: curiosity is zero until t_ℓ ≥ 1,000. Lives that long are 0.09% of lives at 0.5×, and 0% at 1.0× and 2.0× (50,094 to 66,175 lives per arm in Stage 2B).
8. §2: the nurturer channel is an input during nurturing and empty afterwards, which shifts the input distribution. Neither it nor r_{t−1} appears in the §9.1 tokens.
9. §1.3, §3.3, §16.3: "hit" requires an adjacent hostile at t−1, so it misses arrows and can count needs damage as creature damage. Scaling both spawn rates and damage by m_pred applies predation pressure twice.
10. §5.3: GAE λ 0.95. The Stage 1 sweep favoured 0.8 (mean 4.49 vs 4.05, and in the best config), and Line A used 0.8.
11. §4.2: ε_V "from the Stage 1 curve" is on a different target (the standard reward) and scale (no return normalization).
12. H2 compares point maxima with no test. H9 uses "anticipatory", which §11 does not define.
13. Notation clashes: κ_c (threat 1, curiosity 0.5); ω (reward weight, nurturer configuration); ζ (warmup, world seed, hostile flag); σ (logistic, survivor, stage); ξ (priority-map parameters, world parameters).

## Trained-agent cause of death (5 seeds each; first vs last 10% of training)
| Run | Creature attack | Needs | Asleep at death | Dark at death |
|---|---|---|---|---|
| Stage 1 control | 98% → 95% | 1% → 4% | 46% → 11% | 38% → 50% |
| Line A 0.5× | 99% → 96% | 0% → 3% | 25% → 4% | 39% → 51% |
| Line A 2.0× | 91% → 83% | 9% → 17% | 27% → 12% | 38% → 56% |

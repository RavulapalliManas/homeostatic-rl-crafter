# Provenance for SPEC_v3.md

Every number or fact in SPEC_v3.md that comes from a paper or from the Craftax code is listed here with its source. Numbers the spec computes itself come from [checks/review_checks.py](checks/review_checks.py); the output is in [checks/review_checks.out.txt](checks/review_checks.out.txt).

How the sources were read: all entries were checked on 27 Sep 2026 with a web fetch tool that returns page text through a summarizing model. The quoted wording below is what that tool returned. Before any number goes into a paper, recheck it against the PDF or the raw source file.

## Crafter (Hafner 2021)

Source: https://ar5iv.labs.arxiv.org/html/2109.06780 (paper) and https://github.com/danijar/crafter (README).

| Item | Value | Where |
|---|---|---|
| Success-rate definition | "the fraction of training episodes during which the agent has unlocked the achievement at least once. It is computed across all episodes that lead up to the budget of 1M environment steps." | paper, evaluation section |
| Score definition | geometric mean of success rates | README |
| Human experts | score 50.5 ± 6.8, return 14.3 ± 2.3 | paper, results table |
| DreamerV2 | score 10.0 ± 1.2, return 9.0 ± 1.7 | paper, results table |
| PPO | score 4.6 ± 0.3 | paper table and README |
| DreamerV3 | score 14.5 ± 1.6 | README scoreboard |
| Local view | 4 cells west and east, 3 north and south | paper |
| World | 64 × 64 cells | paper |
| Episode limit | 10,000 steps | paper |
| Standard reward | "+1 for unlocking an achievement during the episode and −0.1 or +0.1 for lost or regenerated health points" | README |

Still open: whether the reference scoring computes success rates per seed and then averages.

## Dedieu et al. 2025

Source: https://arxiv.org/html/2502.01591v3 (Table 1 and text); abstract of v1 at https://arxiv.org/abs/2502.01591v1.

| Item | Value |
|---|---|
| Fast variant ("M5: M4 + BTF. Our best MBRL (fast)") | reward 67.42 ± 0.55%, score 27.91 ± 0.63% |
| Slow variant ("Our best MBRL (slow)") | reward 69.66 ± 1.20%, score 31.77 ± 1.43% |
| DreamerV3 (as reported there) | reward 53.2 ± 8%, score 14.5 ± 1.6% |
| Human expert (as reported there) | reward 65.0 ± 10.5%, score 50.5 ± 6.8% |
| Reward % definition | arithmetic mean of per-achievement success rates |
| v1 abstract wording | "achieves a reward of 67.4% after only 1M environment steps, significantly outperforming DreamerV3, which achieves 53.2%, and, for the first time, exceeds human performance of 65.0%" |
| Wall-clock, fast variant | 759 minutes on 8 H100 GPUs |
| Wall-clock, slow variant | 2,749 minutes on 8 H100 GPUs |
| Model-free baseline | "15 minutes to train for 11M environment steps on one A100 GPU" |
| Parallel environments | N_env = 48, T_env = 96 |

Arithmetic from these values (H100-hours per run, 90-run totals, minutes per 1M steps): checks §J. Human reward cross-check 14.3 / 22 = 65.0%: checks §J.

## Craftax (Matthews et al. 2024)

| Item | Value | Source |
|---|---|---|
| Speed | "runs up to 250x faster than the Python-native original" | abstract, https://arxiv.org/abs/2402.16801 |
| Observation grid | `OBS_DIM = (7, 9)` | https://github.com/MichaelTMatthews/Craftax/blob/main/craftax/craftax_classic/constants.py |
| Actions, in order | NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT, MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD | constants.py |
| Achievements | 22 members | constants.py |
| Block types | 17 members | constants.py |
| Episode length, day length | `max_timesteps = 10000`, `day_length = 300` | https://github.com/MichaelTMatthews/Craftax/blob/main/craftax/craftax_classic/envs/craftax_state.py |
| Achievements storage | boolean array, set with logical OR, so first unlock only | https://github.com/MichaelTMatthews/Craftax/blob/main/craftax/craftax_classic/game_logic.py |
| Reward | achievement delta + 0.1 × health delta | game_logic.py |
| Hunger | +1 per step (+0.5 asleep); above 25, food −1 and reset | game_logic.py |
| Thirst | +1 per step (+0.5 asleep); above 20, drink −1 and reset | game_logic.py |
| Fatigue | +1 awake, −1 asleep; above 30, energy −1; below −10, energy +1 | game_logic.py |
| Health recovery | needs met: +1 awake, +2 asleep; not met: −1 awake, −0.5 asleep; above 25, health +1; below −15, health −1 | game_logic.py |
| Body maximum | 9 | game_logic.py |

Still open: the exact sleep condition in the needs check; the environment names in SPEC_v3.md §3.3.

## Memory precedent and the dropped framing

| Item | Value | Source |
|---|---|---|
| Neural Map | "uses a spatially structured 2D memory image to learn to store arbitrary information about the environment over long time lags" | abstract, https://arxiv.org/abs/1702.08360 |
| Hippocampal indexing theory | the hippocampus forms an index of neocortical areas activated by an episode; a partial cue activates the index and retrieves the neocortical pattern | Teyler & DiScenna 1986, Behavioral Neuroscience, https://pubmed.ncbi.nlm.nih.gov/3008780/ ; update: Teyler & Rudy 2007, https://pubmed.ncbi.nlm.nih.gov/17696170/ . Read from search-result summaries, not from the papers themselves |

## Numbers computed in this folder

| Spec location | Number | checks section |
|---|---|---|
| §0.2 row 3 | v2 place-code cosine 0.973 at 1 cell; softmax weights 0.57 / 0.43; two lakes decode to (63.3, 20.8) | §B |
| §0.2 row 4, §5.4 | seam wrong on at least one axis: 42.6% at period 64, 0% at period 128 | §C |
| §5.5 | κ_p ≈ 104 at period 128; 1,024 place cells; 25% reachable per life | §D |
| §10 Stage 0 | map memory prototype passes lakeshore, unknown, two lakes, seam | §E |
| §4.2, §0.2 row 9 | toy price: 0.44 (γ 0.99) vs 0.99 (γ 0.9) at a cow 50 steps away | §F |
| §2.4, §0.2 row 13 | σ CI: n = 5 gives seed count × 0.36 to × 8.26; n = 10 gives σ bound 1.83 | §G |
| §6, §0.2 row 12 | horizon cut 6.0× (v2 rule at γ 0.99) vs 1.5× (v3 rule) | §H |
| §6, §15 item 8 | a body unit changes on about 1 awake step in 8.5 | §I |
| §0.2 row 9 | food from full to empty in 234 awake steps | §I |
| §4.3, §8.1 | death value −400 at γ 0.99; habituation bound 1.2 F0 | §J |
| §3.7 | 101.2 and 366.5 H100-hours per run; 9,108 to 32,988 H100-hours for 90 runs; 1.36 min per 1M steps | §J |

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

### Recheck and additions, 9 Dec 2026

Source: https://arxiv.org/html/2502.01591. The saved page identifies itself as `arXiv:2502.01591v3 [cs.LG] 16 Jul 2025`.
A copy from 8 Dec 2026 UTC is on Contabo: `~/organism/results/checks/papers/dedieu_2502.01591.html`, SHA-256 `cc27427a383baa77a6bec86e5882ad505275c851c69277075068bb4678f9a0d4`.
`paper_rows.py` in that folder prints the table rows and the sentences from the saved file. No summarizing tool was in the path.

Table 1, Craftax-Classic after 1M environment steps. A star marks a result on Crafter. A dagger marks a time on one A100 GPU.

| Method | Parameters | Reward (%) | Score (%) | Time (min) |
|---|---|---|---|---|
| Human expert | not applicable | *65.0 ± 10.5 | *50.5 ± 6.8 | not applicable |
| M1: Baseline | 60.0 M | 31.93 ± 2.22 | 4.98 ± 0.50 | 560 |
| M2: M1 + Dyna | 60.0 M | 43.36 ± 1.84 | 8.85 ± 0.63 | 563 |
| M3: M2 + patches | 56.6 M | 58.92 ± 1.03 | 19.36 ± 1.42 | 746 |
| M4: M3 + NNT | 58.5 M | 64.96 ± 1.13 | 25.55 ± 0.86 | 1328 |
| M5: M4 + BTF, best MBRL (fast) | 58.5 M | 67.42 ± 0.55 | 27.91 ± 0.63 | 759 |
| M5: M4 + BTF, best MBRL (slow) | 58.5 M | 69.66 ± 1.20 | 31.77 ± 1.43 | 2749 |
| Previous best MFRL (Moon et al., 2024) | 4.0 M | *46.91 ± 2.41 | *15.60 ± 1.66 | not given |
| Previous best MFRL (their implementation) | 4.0 M | 47.40 ± 0.58 | 10.71 ± 0.29 | 26 |
| Our best MFRL | 55.6 M | 55.49 ± 1.33 | 16.77 ± 1.11 | 15 |
| DreamerV3 (Hafner et al., 2023) | 201 M | *53.2 ± 8. | *14.5 ± 1.6 | not given |
| Their DreamerV3 run | 201 M | 47.18 ± 3.88 | not given | 2100 |
| IRIS (Micheli et al., 2022) | 48 M | *25.0 ± 3.2 | *6.66 | †8330 |
| Δ-IRIS (Micheli et al., 2024) | 25 M | *35.0 ± 3.2 | *9.30 | †833 |
| Curious Replay (Kauvar et al., 2023) | not given | not given | *19.4 ± 1.6 | not given |

Model-free ablation rows from the ablation table that Section 4.3 discusses:

| Method | Reward (%) | Score (%) |
|---|---|---|
| Best MFRL | 55.49 ± 1.33 | 16.77 ± 1.11 |
| Remove RNN | 41.82 ± 0.97 | 8.33 ± 0.44 |
| Smaller model | 51.35 ± 0.80 | 12.93 ± 0.56 |

Table 2, full Craftax after 1M environment steps. The caption says that the previous scores are unknown.

| Method | Reward (%) | Score (%) |
|---|---|---|
| Previous MFRL | 2.3 (symbolic) | not given |
| Our best MFRL | 4.63 ± 0.20 | 1.22 ± 0.07 |
| Previous MBRL | 6.59 | not given |
| Our best MBRL (slow) | 7.20 ± 0.09 | 2.31 ± 0.04 |

Statements about the model-free agent:

| Item | Value | Where |
|---|---|---|
| Seeds and error | "For all metrics, we report the mean and standard error over 10 seeds as x(± y)." | Section 4 |
| Hardware | "Each experiment is run on 8 H100 GPUs." | Section 4 |
| Model-free time | "In addition, our MFRL agent only takes 15 minutes to train for 1 M environment steps on one A100 GPU." | Section 3.2 |
| Reward % | "the normalized reward (the reward divided by the maximum reward of 22)" | Section 4.1 |
| Score | $S = \exp\left(\frac{1}{N}\sum_{i=1}^{N}\ln(1+s_i)\right) - 1$ with $s_i \in [0, 100]$ and $N = 22$ | footnote 1 |
| Hyperparameters | 48 environments; rollout horizon 96; image 63 × 63 × 3; CNN output 8 × 8 × 128; RNN size 256; actor-critic input 8448; actor-critic layer 2048; $\gamma$ 0.925; $\lambda$ 0.625; clipping 0.2; TD-loss coefficient 1.0; entropy coefficient 0.01; target discount $\alpha$ 0.95; Adam; learning rate 0.00045; maximum gradient norm 0.5; linear learning-rate annealing; 8 minibatches; 4 epochs | Table 3 |
| CNN | Three stacks with 64, 64 and 128 channels. Each stack: batch normalization, 3 × 3 convolution, 3 × 3 max pooling with stride 2, two ResNet blocks. Each block: ReLU, batch normalization, 3 × 3 convolution. | Appendix A.1.1 |
| Advantage | $A_t = \delta_t + (1 - \text{done}_t)\gamma\lambda A_{t+1}$ and $\delta_t = r_t + (1 - \text{done}_t)\gamma v_{t+1} - v_t$ | Appendix A.1.2 |
| PPO base | The purejaxrl library, `purejaxrl/ppo.py` | Appendix A.1.2 |
| Collection | Algorithm 4 refreshes the hidden state with a burn-in over the last $M$ observations. Appendix A.1.2 cites Algorithm 4 for collection. | Appendix A.3.1 |
| Burn-in horizon | $M = 5$ | Table 5, model-based parameters |

Correction: the row "Model-free baseline: 15 minutes to train for 11M environment steps" in the table of 27 Sep is a reading error. The source says "1 M".

Not stated in the paper: which episodes enter the reward and the score. The paper does not say whether it uses all training episodes or a final window.

## ITC (Identifiable Token Correspondence for World Models)

Source: https://arxiv.org/html/2605.16457. The saved page identifies itself as `arXiv:2605.16457v3 [cs.LG] 26 May 2026`.
A copy from 8 Dec 2026 UTC is on Contabo: `~/organism/results/checks/papers/itc_2605.16457.html`, SHA-256 `7d35b575e27bd797bbc1c84fef7502263ba7c35da4d07755f8e197b4520f3315`. It was read with `paper_rows.py`.
Code: https://github.com/snu-mllab/Identifiable-Token-Correspondence, commit `4dfa22a770bfca8871ca77144c98adf8d372b79e`.

Table 1, Craftax-Classic, return and score as mean and standard error over 10 seeds (Section 4.1).

| Method | Return (%), 0.5M | Score (%), 0.5M | Return (%), 1M | Score (%), 1M |
|---|---|---|---|---|
| Human expert | not given | not given | 65.0 ± 10.5 | 50.5 ± 6.8 |
| DreamerV3 (Hafner et al., 2023) | not given | not given | 53.2 ± 8.0 | 14.5 ± 1.6 |
| IRIS (Micheli et al., 2022) | not given | not given | 25.0 ± 3.2 | 6.66 |
| Δ-IRIS (Micheli et al., 2024) | not given | not given | 35.0 ± 3.2 | 9.30 |
| DART (Agarwal et al., 2024) | not given | not given | 55.45 ± 3.39 | not given |
| Dedieu et al. (2025) | not given | not given | 67.42 ± 0.55 | 27.91 ± 0.63 |
| Dedieu et al. (2025), reproduced | 48.17 ± 0.82 | 10.22 ± 0.20 | 68.14 ± 0.42 | 24.89 ± 0.74 |
| Dedieu et al. (2025), reproduced with the ITC hyperparameters | 54.32 ± 0.60 | 13.06 ± 0.39 | 68.55 ± 0.72 | 27.24 ± 0.86 |
| ITC | 63.10 ± 1.24 | 20.12 ± 0.80 | 72.46 ± 0.45 | 35.60 ± 0.92 |

| Item | Value | Where |
|---|---|---|
| Metric windows | "Return is averaged over episodes of the final 50,000 environment interactions to smooth out variance. Score is reported directly, as it is already a cumulative metric." | Table 1 caption |
| Reproduced rows | "Rows labeled “(reproduced)” are run with our code" | Table 1 caption |
| Seeds | "Each method is trained on Craftax-classic for 1M environment steps, using 10 different seeds per method." | Section 4.1 |
| Hardware | "Each experiment runs on a single Nvidia RTX 3090 GPU for 48.2 hours." | Section 4.1 |
| Component ablation at 1M | Baseline with the ITC hyperparameters: 68.55 ± 0.72 return, 27.24 ± 0.86 score. With 3D RoPE: 71.85 ± 0.63, 33.94 ± 1.10. With ITC: 72.46 ± 0.45, 35.60 ± 0.92. | Table 2 |
| Times on one RTX 3090 | Baseline with the ITC hyperparameters: world-model training 8.08 minutes, imagination 4.48 minutes, total 46.3 hours. ITC: 8.19 minutes, 4.78 minutes, 48.2 hours. | Table 4 |
| Meaning of the times | "WM training measures one epoch of world model training. Imagination measures one epoch of policy training in imagination. Total time represents end-to-end training time for 1M environment steps." | Table 4 caption |
| Full Craftax at 1M, 5 seeds | Dedieu et al. (fast variant of arXiv v1): 5.44 ± 0.25 return, 1.53 ± 0.10 score. Simulus: 6.59 return, score not given. ITC: 7.09 ± 0.20, 2.40 ± 0.04. | Table 6 and Section 4.2 |

Values that this folder derives from the two papers. Each line gives its command.

- The ITC reproduction of the Dedieu model-based agent is 0.72 return points above the published value and 3.02 score points below it.
  `python3 -c "print(round(68.14-67.42, 2), round(24.89-27.91, 2))"`
- 1.62 hours is the estimate of the model-free part of one seed on one RTX 3090.
  `python3 -c "print(round(46.3 - (217*8.08 + 207*4.48)/60, 2))"`
  It rests on two assumptions. Each Table 4 time is the time of one training cycle. The Table 4 baseline row uses `config/baseline_our_hyperparams.yaml`, which sets a warm-up of 50,000 steps.
  A run has 217 cycles of 4,608 steps, and 207 of them start imagination after that warm-up.
  With the 200,000-step warm-up of `configs.py`, 174 cycles remain and the same calculation gives 4.09 hours.
- 0.4 hours is the lower estimate: the 15 minutes of Dedieu Section 3.2 on one A100 GPU, times 1.6. The factor 1.6 is a guess.
- 54,535,896 is the parameter count of the agent in the pinned ITC code, counted on Contabo on 8 Dec 2026 UTC. Dedieu Table 1 states 55.6 M.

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

### Scoreboard, read on 9 Dec 2026

Source: https://github.com/MichaelTMatthews/Craftax/blob/main/README.md.
A copy from 8 Dec 2026 UTC is on Contabo: `~/organism/results/checks/papers/craftax_README.md`, SHA-256 `326a66836ae639916189271d54712eb537b27276e10434576ce7d839535ce4a9`.
The README states: "We report reward as a % of the maximum (226)."
It also states: "Note that all scores from outside the original Craftax paper are reported and have not been verified."

Craftax-1M: full Craftax, 1M environment steps.

| Algorithm | Reward (% of maximum) | Code that the scoreboard lists |
|---|---|---|
| Simulus | 6.6 | https://github.com/leor-c/Simulus |
| Efficient MBRL (Dedieu et al.) | 5.4 | none |
| PPO-RNN | 2.3 | Craftax_Baselines, `ppo_rnn.py` |
| RND | 2.2 | Craftax_Baselines, `ppo_rnd.py` |
| PPO | 2.2 | Craftax_Baselines, `ppo.py` |
| ICM | 2.2 | Craftax_Baselines, `ppo.py` |
| E3B | 2.2 | Craftax_Baselines, `ppo.py` |

The Craftax paper shows the Craftax-1M results in Figure 6 only: 10 seeds, with a shaded area of 1 standard error.
The paper text gives no number for them. Source: https://arxiv.org/html/2402.16801; the saved page identifies itself as `arXiv:2402.16801v2 [cs.LG] 03 Jun 2024` (`craftax_2402.16801.html`, SHA-256 `8a3511bd56021d97b1a63b2de018556df783bdfda8321f2e7bc6a3e1edae9c5b`).
The paper defines the Craftax-1M challenge on the symbolic observation (Section 3.4).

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

# Stage report: organism-crafter

## Life-end diagnostic: result, 10 Dec 2026

The times in this entry are UTC on 10 Dec 2026.
This entry holds the result of the diagnostic that `BUILD_v6.md` section 13.9 registered before the launch.
The run is a screen with 5 seeds for each arm. A screen picks the next experiment and does not support a claim.
No human reviewed this result.

### Label

The label is `NEEDS_MINOR`. In the Plain arm, the needs rule takes a small part of the health that the agent loses.

- Each arm has 5 valid seeds (seeds 20 to 24). The scorer reports 0 problems. No seed was dropped, replaced or rerun.
- Primary value: 0.0452 ± 0.0034 `needs_loss_share` in the Plain arm (mean ± standard error, n = 5).
- The 95% interval of that value is 0.0358 to 0.0546. The label needs an upper end below 0.25.
- The five Plain seeds give 0.0411, 0.0360, 0.0436, 0.0497, 0.0554.
- Plain: creatures take 60.58 health for each 1,000 steps. The needs rule takes 2.86.
- Drive: 0.0327 ± 0.0024 `needs_loss_share` (n = 5). Drive minus Plain: −0.0125, p = 0.019. This contrast is exploratory.
- Source: `result.json` in `~/organism/results/life_ends_2026-12-10/` on Contabo, from `score_life_ends.py` at commit `21f599f`. The result that the instance wrote is equal to this result.

Protocol consequence: a reward on the three need bars has little room to change survival at this step budget. The next variant addresses the creature risk, or the work moves to another setting.

### Registered contrast

- +0.0362 `end_asleep_share`, Drive minus Plain, n = 5 + 5. Welch t = 3.967, df = 7.55, p = 0.0046. The registered level is 0.05.
- The 95% interval of that difference is +0.0149 to +0.0574.
- Plain: 0.1584 ± 0.0072 (n = 5). Drive: 0.1946 ± 0.0056 (n = 5).
- Plain seeds: 0.1528, 0.1642, 0.1714, 0.1330, 0.1707. Drive seeds: 0.1814, 0.1938, 0.1943, 0.1883, 0.2150.
- More of the Drive lives end while the agent sleeps. The difference is 3.6 of each 100 life ends.

Values that bound the reading of this contrast (exploratory, from `life_end_extra.json`, n = 5 + 5):

- The Drive agent sleeps on more steps. Share of steps asleep: 0.1346 against 0.0984 in Plain (p = 0.0003).
- For each step asleep, the Drive agent does not have a higher end rate. Life ends for each step asleep: 0.0078 ± 0.0003 against 0.0088 ± 0.0001 in Plain (p = 0.012).
- The higher share of life ends asleep goes with more sleep, not with a higher risk for each step of sleep.
- In both arms, a step asleep has a higher end rate than a step awake. Plain: 0.0088 ± 0.0001 asleep against 0.0051 ± 0.0001 awake. The ratio is 1.73 ± 0.04 in Plain and 1.56 ± 0.07 in Drive.
- The light level is a second channel. A dark step (light level below 0.5) has 3.66 ± 0.24 times the end rate of another step in Plain. 36% of the Plain steps asleep are dark steps.
- If each step asleep had the end rate of its light class and sleep changed nothing, the Plain end rate asleep would be 0.0065 ± 0.0004. The measured rate is 0.0088 ± 0.0001. This reference value is descriptive.
- The log holds no joint count of sleep and light level for the life ends. The run does not separate the two channels for the life ends, and it tests no cause.
- Share of life ends with a creature hit of 7 or more on the last step: 0.1884 in Drive against 0.1530 in Plain (p = 0.0032). A zombie takes 7 health from a sleeping agent and 2 from an agent that is awake (`game_logic.py`, craftax 1.4.5).

### What the label does not establish

- The primary value measures what takes health. It does not measure the life length that an agent with no needs rule would gain.
- The cause of a life end is the cause of the last loss. In Plain, 0.2106 of the life ends have the cause creature and an empty bar before the last step. With the 0.0673 of life ends by the needs rule, 0.2780 of the life ends have a needs cause or an empty bar at the end. A life that lost health to the needs rule and then filled the bar again is not in this value.
- The label holds for 1M steps. The needs rule ends no life before life age 200 in the 10 runs, and the lives become longer during training (Plain life length: 181.1 steps over the run, 228.3 steps in the last 250,000 steps). In the last 250,000 steps of Plain, `needs_loss_share` is 0.0734 (95% interval 0.0516 to 0.0953) and the share of life ends by the needs rule is 0.1482. No test compared the last window with the full run. A longer step budget was not run.
- 5 seeds for each arm. The thresholds 0.25 and 0.50 have no external calibration.
- The scorer computes 47 contrasts. No correction for the number of tests was applied. At a level of 0.05, 47 tests with no effect give 2.4 values below 0.05 on average.
- One weight, one form of the drive, one learner, one step budget, Craftax-Classic 1.4.5.
- The limits of section 13.9, "Limits, stated before the run", hold.

### Secondary values

These values are exploratory. Each value is the mean over 5 seeds, Drive against Plain.

| Metric | Plain | Drive | Difference | p |
|---|---|---|---|---|
| Share of life ends by a creature | 0.9107 | 0.9342 | +0.0235 | 0.065 |
| Share of life ends by the needs rule | 0.0673 | 0.0488 | −0.0185 | 0.057 |
| Share of life ends in lava | 0.0220 | 0.0170 | −0.0050 | 0.268 |
| Share of life ends in the dark | 0.5486 | 0.5565 | +0.0079 | 0.765 |
| Share of life ends with an empty bar | 0.2839 | 0.2064 | −0.0775 | 0.021 |
| Share of life ends by a creature with an empty bar | 0.2106 | 0.1544 | −0.0563 | 0.020 |
| Share of life ends on a step with a loss by the needs rule | 0.0786 | 0.0567 | −0.0219 | 0.040 |
| Share of dark steps asleep | 0.1456 | 0.2003 | +0.0547 | 0.055 |
| Health that creatures take, for each 1,000 steps | 60.58 | 62.43 | +1.85 | 0.212 |
| Health that the needs rule takes, for each 1,000 steps | 2.855 | 2.101 | −0.754 | 0.012 |
| Life length, steps | 181.1 | 184.9 | +3.7 | 0.461 |
| Life ends in a run | 5489.4 | 5377.2 | −112.2 | 0.465 |
| Cumulative Crafter score | 15.84 | 15.62 | −0.22 | 0.885 |

- No life ended at the step limit, and no life end has the cause `other`, in the 10 runs (54,333 life ends).
- The Drive agent loses less health to the needs rule, and fewer of its lives end with an empty bar. Its life length and its score do not differ from Plain by a detectable amount.
- Score: Plain 15.84 ± 1.17, Drive 15.62 ± 0.88 (n = 5 + 5). The screen of 9 Dec 2026 gave −0.24 score points (n = 10 + 10). Neither run detects a score difference.

Life ends for each step, by life-age bin (exploratory):

| Life age | All causes, Plain | All causes, Drive | p | Needs rule, Plain | Needs rule, Drive | p |
|---|---|---|---|---|---|---|
| 0 to 49 | 0.0009 | 0.0009 | 0.997 | 0.0000 | 0.0000 | no end |
| 50 to 99 | 0.0033 | 0.0031 | 0.590 | 0.0000 | 0.0000 | no end |
| 100 to 149 | 0.0047 | 0.0049 | 0.827 | 0.0000 | 0.0000 | no end |
| 150 to 199 | 0.0082 | 0.0087 | 0.468 | 0.0000 | 0.0000 | no end |
| 200 to 299 | 0.0185 | 0.0174 | 0.191 | 0.0019 | 0.0012 | 0.018 |
| 300 to 499 | 0.0142 | 0.0092 | 0.0001 | 0.0066 | 0.0034 | 7.4e-06 |
| 500 and above | 0.0107 | 0.0084 | 0.229 | 0.0034 | 0.0014 | 0.029 |

- At life ages 300 to 499, the Drive agent has a lower end rate (p = 0.0001). Few lives reach that age: 93.3% of the Plain life ends are before age 300.

Last 250,000 steps of each run (exploratory):

| Metric | Plain | Drive | Difference | p |
|---|---|---|---|---|
| `needs_loss_share` | 0.0734 | 0.0351 | −0.0384 | 0.0057 |
| Share of life ends by a creature | 0.8057 | 0.9017 | +0.0961 | 0.015 |
| Share of life ends by the needs rule | 0.1482 | 0.0696 | −0.0786 | 0.0083 |
| Share of life ends asleep | 0.1851 | 0.2362 | +0.0512 | 0.215 |
| Share of life ends with an empty bar | 0.4763 | 0.2246 | −0.2517 | 0.0025 |
| Life length, steps | 228.3 | 234.0 | +5.7 | 0.493 |

### Against the life-age addendum of 10 Dec 2026

The addendum used the stored logs of seeds 10 to 19 and a model. This run counts the life ends of seeds 20 to 24 directly.

- Plain life ends before life age 150: 0.3616 ± 0.0202 of the life ends (n = 5). The addendum estimated 0.346, with bounds of 0.270 and 0.455.
- Plain life ends before life age 300: 0.9334 ± 0.0058. The addendum estimated 0.934.
- The addendum reported a higher end rate for Drive at life ages 150 to 199: 0.0094 against 0.0077 (p = 0.024, n = 10 + 10). This run does not repeat it: 0.0087 against 0.0082 (p = 0.468, n = 5 + 5).

### Second calculation

- `independent_recount_life.py` computes the label, the primary value and the registered contrast again from the raw body files. It imports no project code.
- It returns the same label. The largest absolute gap to `result.json` is 0.
- Three tests of the registered contrast that the protocol does not register give the same reading. Exact permutation test over 252 splits: p = 0.0079, which is the smallest value that 5 + 5 seeds can give. Mann-Whitney test: p = 0.0079. Welch test on the logit scale: p = 0.0070.
- 5 of the 5 Drive seeds are above the largest Plain seed.
- `life_end_extra.py` computes the end rates by sleep and by light level, and the exact shares of life ends before a life age. It imports no project code.
- Limit: both scripts read the same raw files as the scorer. They do not check the trainer or the life log. The author of the scorer wrote them. Section 13.9 holds the checks of the life log.
- Outputs: `independent_recount.json` and `life_end_extra.json` in the run folder.

### Run and lease

- 10 runs on one instance with 2 RTX 3090, contract `65065277`. Each run has 999,936 steps, exit code 0 and 1 device.
- Run times: 2,932 s to 3,224 s, median 2,970 s. The 31 runs of 9 Dec 2026, with no life log, had a median of 2,890 s. This comparison is not controlled.
- Charge: $1.99. The quote was $1.76, and the hard stop was $2.52. `COMPUTE_LOG.md`, entry "Life-end diagnostic lease, 10 Dec 2026", holds the record.

### Open

- No human reviewed the code, the protocol or this result.
- The outputs are on Contabo only.
- The life log has no joint count of sleep and light level for the life ends.
- The next experiment is a decision for Manas. The label sends the work to the creature risk or to another setting. Section 13.7 holds the earlier open decisions.

### Recount

- `python score_life_ends.py --runs <pull> --protocol protocol_life_ends.json --out result.json`, in `organism-crafter/scripts/drive_reward/`.
- `python independent_recount_life.py <pull> <result.json> <out.json>` and `python life_end_extra.py <pull> <out.json>`, in the run folder.

## Drive-reward screen: result, 9 Dec 2026

The times in this entry are UTC on 9 Dec 2026.
This entry holds the result of the screen that `BUILD_v6.md` section 13.8 registered before the launch.
The run is a screen with 10 seeds for each arm. A screen picks a candidate and does not support a claim.
No human reviewed this result.

### Label

The label is `NULL_DRIVE_FELL`. The agent lowered its drive, and the score did not change by a detectable amount.

- Each arm has 10 valid seeds (seeds 10 to 19). The scorer reports 0 problems. No seed was dropped, replaced or rerun.
- Primary contrast: −0.24 score points, Drive minus Plain, cumulative Crafter score, n = 10 + 10. Welch t = −0.205, df = 16.07, p = 0.840.
- The 95% interval of that difference is −2.74 to 2.26 score points.
- Plain: 15.25 ± 0.97 (mean ± standard error, n = 10). Drive: 15.01 ± 0.67 (n = 10).
- Manipulation check: −0.133, Drive minus Plain, mean drive at life ages 100 to 199, p = 4.7e-10. It passes.
- Plain: 0.599 ± 0.008 mean drive at those ages. Drive: 0.466 ± 0.008.
- Source: `result.json` in `~/organism/results/drive_reward_2026-12-09/` on Contabo, from `score_arms.py` at commit `50f8966`. The result that the instance wrote equals this result on the label, the seed values, the arm values and the contrasts.

Protocol consequence: this form of the reward stops at this weight. No confirmation run follows from this label.

### What the label does not establish

- The run does not exclude a difference inside the interval of −2.74 to 2.26 score points. A gain of 2.26 is 15% of the Plain mean.
- The seed-to-seed SD is 2.64 score points (pooled over Drive and Plain). At this SD, 10 seeds for each arm give 80% power for a difference of 3.50 points. 20 seeds give 80% power for 2.40 points. These two values are post hoc.
- The run tests one weight, one form of the drive, one learner, one step budget and Craftax-Classic 1.4.5.
- The limits of section 13.8, "Limits, stated before the run", hold.

### Yoked arm

- Yoked: 15.72 ± 0.81 score (n = 10).
- Drive minus Yoked: −0.71 score points, p = 0.511. Yoked minus Plain: +0.47 score points, p = 0.716.
- Yoked minus Plain on the mean drive at life ages 100 to 199: −0.017, p = 0.227. Yoked: 0.582 ± 0.011.
- The added term has a mean of −0.0035 for each step in the Drive arm and −0.0046 in the Yoked arm. Its SD is 0.026 in the Drive arm and 0.029 in the Yoked arm.

### Secondary values

These values are exploratory. The scorer computes 25 metrics and 3 contrasts for each. No correction for the number of tests was applied. Each value is Drive against Plain, n = 10 + 10.

| Metric | Plain | Drive | Difference | p |
|---|---|---|---|---|
| Score over the 18 achievements that are not need achievements | 14.61 | 13.94 | −0.67 | 0.630 |
| Final-window score | 24.49 | 23.59 | −0.90 | 0.713 |
| Final-window reward, percent of 22 | 52.62 | 51.97 | −0.64 | 0.747 |
| Life length, steps | 183.8 | 178.8 | −5.0 | 0.231 |
| Share of steps asleep | 0.089 | 0.127 | +0.038 | 0.0004 |
| Share of steps with an empty bar | 0.078 | 0.050 | −0.028 | 0.0003 |
| Share of lives that end with an empty bar | 0.285 | 0.179 | −0.107 | 0.0001 |
| Success rate of `WAKE_UP`, percent | 62.7 | 76.1 | +13.4 | 0.002 |
| Success rate of `EAT_COW`, percent | 54.7 | 60.2 | +5.5 | 0.049 |
| Success rate of `COLLECT_DRINK`, percent | 44.1 | 49.1 | +5.0 | 0.084 |

- In the Yoked arm, none of the six body and need rows differs from Plain with p < 0.2.
- The Drive agent slept more and had an empty bar less often. Its lives were not longer, and its score over the 18 other achievements was not higher.
- The run does not test why the fuller bars did not lengthen the lives.

### Variation between two runs of one seed

- The replay of the Plain arm on seed 0 scores 15.18. The stored baseline run of seed 0 scores 17.90. The difference is 2.72 score points.
- The two runs have the same first rollout line. They differ from step 9,216.
- The stored run used a machine in Oman with the same CPU model and the same driver version as this lease. The machine id of the stored run was not recorded. The replay shared its host with a second run on the other GPU. The cause of the difference was not tested.
- This is one pair of runs. It gives no estimate of a spread.
- Over the seeds 10 to 19, the correlation between the Drive score and the Plain score is −0.30 (n = 10). A seed number does not pair the arms.
- Plain on seeds 10 to 19 scores 15.25 ± 0.97. The stored baseline on seeds 0 to 9 scores 16.13 ± 0.61. The difference is −0.88 score points, 95% interval −3.32 to 1.56, p = 0.454. This comparison is descriptive.

### Second calculation

- `independent_recount.py` computes the per-seed values and the Welch tests again from the raw files. It imports no project code and uses `scipy.stats.ttest_ind`.
- It returns the same label. Over 6 metrics, the largest absolute gap to `result.json` is 3.0e-14.
- Three tests of the primary contrast that the protocol does not register give the same reading. Exact permutation test over 184,756 splits: p = 0.837. Mann-Whitney test: p = 0.910. Paired t-test over the seeds: p = 0.860.
- Drive scores above Plain in 6 of the 10 seeds.
- Limit: the recount reads the same raw files as the scorer. It does not check the trainer or the logging. The author of the scorer wrote the recount.
- Output: `independent_recount.json` in the run folder.

### Run and lease

- The 31 runs ended with exit code 0. `COMPUTE_LOG.md`, entry "Drive-reward lease, 9 Dec 2026", holds the lease record.
- Failure: the watch unit lost the instance for 11.7 hours after the provider changed the public address. The instance stayed up for 4.14 hours with no job, which cost $1.53. No output was lost. The compute log holds the details and the required change.
- Charge: $6.528 against a quote of $5.46 and a hard stop of $7.02.

### Open

- In the short CPU runs before the launch, the body lines of rollout 2 were equal in the three modes (section 13.8). The cause was not tested.
- The outputs are on Contabo only.
- Next step: Manas decides. No further run is registered.

### Recount

Run in `organism-crafter/scripts/drive_reward/` with the pulled copy of the outputs:

- `python3 score_arms.py --runs <pull> --protocol protocol.json --baseline-result <all10>/result.json --baseline-seeds <all10>/metrics --out result.json`
- `python3 independent_recount.py <pull> result.json independent_recount.json`

### Life ends by life age: exploratory addendum, 10 Dec 2026

Written at 02:37 UTC on 10 Dec 2026. No new run occurred. This addendum reads the stored body logs of the 30 arm runs.
It is exploratory. Section 13.8 did not register it. It holds 41 tested values for each of 2 arm pairs, with no multiplicity correction. The Bonferroni threshold for 82 tests is 0.0006.
No human reviewed it.

Question: the Drive agent had fuller bars, and its lives were not longer. At which life age do lives end, and does the end rate change where the bars change?

Method:

- Life age is the number of steps since the start of a life. Each life starts at game step 0, so the life age equals the game step.
- The body log holds the number of steps at each life-age bin. It does not hold the life lengths.
- `life_end_summary.py` estimates one end probability for each step of a bin. Its docstring gives the model.
- The self test of the script recovers known end probabilities within 3%. It also returns equal values for all bins when the true value is constant.
- The script also gives bounds with no model for the share of lives that reach a bin edge.
- Values are mean ± standard error over the 10 seeds of an arm. Tests are Welch tests, two-sided. Each p in the table is for Drive minus Plain.

| Life age | End probability for each step, Plain | Drive | p | Share of steps with an empty bar, Plain | Drive | p |
|---|---|---|---|---|---|---|
| 0 to 49 | 0.00029 ± 0.00002 | 0.00034 ± 0.00002 | 0.098 | 0.000 | 0.000 | no test |
| 50 to 99 | 0.0039 ± 0.0001 | 0.0044 ± 0.0002 | 0.079 | 0.000 | 0.000 | no test |
| 100 to 149 | 0.0043 ± 0.0002 | 0.0045 ± 0.0004 | 0.564 | 0.000 | 0.000 | no test |
| 150 to 199 | 0.0077 ± 0.0005 | 0.0094 ± 0.0004 | 0.024 | 0.044 | 0.018 | 2.9e-05 |
| 200 to 299 | 0.0198 ± 0.0012 | 0.0202 ± 0.0004 | 0.715 | 0.498 | 0.365 | 4.6e-06 |
| 300 to 499 | 0.0127 ± 0.0016 | 0.0075 ± 0.0005 | 0.011 | 0.652 | 0.357 | 1.9e-05 |
| 500 and more | no value | no value | | 0.410 | 0.210 | 0.003 |

The last row has no end probability. By the model, fewer than 20 lives reach life age 500 in 3 of the 10 Plain seeds and in 1 of the 10 Yoked seeds.

What the logs show:

- No step before life age 150 has an empty bar in any of the 30 runs. The script asserts it.
- The needs rule of the game takes 1 health only after at least 16 steps with an empty bar (`update_player_intrinsics` in `craftax_classic/game_logic.py`, craftax 1.4.5). A life that ends before age 150 therefore lost no health to that rule. The other health losses in that file are a zombie hit, an arrow hit and lava.
- 34.6% of the Plain lives end before age 150, by the model. The bounds with no model are 27.0% and 45.5%.
- 36.8% of the Drive lives end before age 150, by the model. The bounds with no model are 29.0% and 49.3%.
- 93.4% of the Plain lives end before age 300, by the model. The bounds with no model are 80.1% and 97.6%.
- The end probability is highest at ages 200 to 299. The Plain value there is 4.6 times the Plain value at ages 100 to 149.
- Two candidate causes overlap at ages 200 to 299. The light level is below 0.5 from game step 148 to game step 272, and the zombie spawn chance rises as the light level falls (`calculate_light_level` and `spawn_mobs` in the same file, day length 300). An empty bar is present on 49.8% of the Plain steps in that bin.
- The Drive arm separates the two causes in part. At ages 200 to 299, the Drive agent has an empty bar on 0.133 fewer of its steps, and the end probability does not differ: +0.0005, 95% interval -0.0023 to +0.0032.
- For reference, an end probability in proportion to the empty-bar share gives -0.0053 for that difference. The interval excludes that value.
- At ages 300 to 499, the Drive end probability is lower: -0.0052, p = 0.011. 6.6% of the Plain lives reach age 300, by the model (bounds 2.4% and 19.9%).
- At ages 150 to 199, the Drive end probability is higher: +0.0016, p = 0.024. That p is above the Bonferroni threshold.
- 39.7% of the Drive lives reach age 200, against 44.6% of the Plain lives, by the model, p = 0.049. That p is above the Bonferroni threshold.
- In the Yoked arm, the smallest p of the 41 tests against Plain is 0.22.

Reading and limits:

- The values agree with this reading: at 1M steps, most lives of this learner end at ages where no bar is empty, or where fuller bars come with no lower end rate. The Drive reward lowered the end rate only at ages that 6.6% of the Plain lives reach, by the model.
- The log does not hold the cause of a life end. For the lives that end at age 150 or later, "a creature ended the life" is an inference, not a measured value.
- The log does not hold whether the agent slept at the end of a life.
- The higher Drive end probability at ages 150 to 199 has no tested cause. One candidate: the Drive agent slept on 12.7% of its steps against 8.9% in Plain, and a zombie hit takes 7 health from a sleeping agent and 2 from an awake agent.
- The mean health before the last step does not separate that candidate: 2.30 in Drive against 2.21 in Plain, p = 0.101.
- The model assumes one end probability inside a bin. The self test does not cover an end probability that changes inside a bin.
- The lives that reach a later bin are a selected group, and the selection can differ between the arms. A contrast at a later bin does not compare equal groups.
- Earlier record: the entry "Diagnostic: cause of death (27 Sep 2026)" in this report gives 84% to 97% of deaths by creature attack for scripted policies in another wrapper. This addendum did not recompute those values.

The test that separates the causes needs a new run and has no registration: one log line for each life end with the cause from the damage rules (`SPEC_v5.md` section 16.3), the asleep flag and the light level, in the Plain arm and the Drive arm.

Files: `life_end_summary.json` in `~/organism/results/drive_reward_2026-12-09/` on Contabo, sha256 `59cc07486355da095122caca0a7287bcc6d50ae881726f32fd31e1c7a0f87d19`. Recount, in `organism-crafter/scripts/drive_reward/`: `python3 life_end_summary.py <pull> result.json life_end_summary.json`.

---

## Repository move, AWS state and baseline package, 9 Dec 2026

Manas asked for three things: a check that the work continues without AWS, a corrected baseline reproduction package, and a statement of the current state.
The times in this entry are UTC on 8 Dec 2026. That day is 9 Dec 2026 on the laptop clock.
No GPU run was started. This entry holds no training result and makes no benchmark claim.
The check outputs are on the Contabo host under `~/organism/results/checks/`. They are not in the repository.

### Repository and hosts

- The code and these records are in the public repository `RavulapalliManas/homeostatic-rl-crafter`. Commit `c3c9b73` added them.
- The public copy replaces one AWS account number, one security group ID, two instance IDs and three IP addresses with placeholders such as `<aws-account-id>`.
- The working copy is on the Contabo host. That host has 8 cores, 23 GiB of RAM and no GPU. It runs the CPU checks.
- The older copy under `Mantle_work/research/` on the laptop is stale.

### AWS and the old hosts

Checked at 16:08.

- The AWS key on the laptop is invalid. The identity call returns `InvalidClientTokenId`.
- `cpu-angad` and `t3-hub` do not answer. Each SSH connection times out.
- The earlier results and weights were on S3 and on `cpu-angad` (`BUILD_v6.md` section 13.6). Neither location is reachable. The laptop holds no raw results of these runs.
- 35 lines of the earlier entries in this report name `cpu-angad`, an S3 path or `/mnt/data`. Those locations are not reachable.
  Recount: `awk '/^## Evolved meta-parameter schedules recorded/{p=1} p' STAGE_REPORT.md | grep -c -iE "cpu-angad|s3://|/mnt/data"`.
- The RunPod volume was not inspected.

Three things are blocked:

1. A recount of the numbers in the earlier entries from raw data. Those numbers stay as recorded.
2. A new score for the earlier logs with the corrected wrapper `organism/envs/itc.py`.
3. The saved-weight evaluation of R3 (`BUILD_v6.md` section 13.6). Phase 1 must run the fixed-temperature baseline again.

### Source inventory

Counted at 16:24 over the 101 `.py` and `.sh` files of `organism-crafter/`, with `grep -rlE`.

- 9 files match `s3://|aws s3|aws ec2|boto3|AWS_[A-Z]`. They are five run scripts and four analysis scripts in `scripts/`. They need the S3 bucket.
- 3 files match `cpu-angad|t3-hub|/mnt/data`. Each match is in a comment or a docstring.
- 22 files match `~/organism|HOME/organism|home\(\) */ *.organism|expanduser\(.~/organism`. They read `~/organism`, which exists on Contabo.
- 28 files match one pattern or more.
- 0 files of the package `organism/` match the first two patterns.

### Code changes outside the baseline package

- `tests/test_itc_training.py`: three `/mnt/data` paths now point to `~/organism/upstream/itc`.
- `scripts/setup_test_sources.sh` is new. It fetches the pinned ITC and Crafter sources that the tests read. It uses no credentials.

### Tests on Contabo

The suite has 284 tests.

- Part 1 completed 172 tests: 166 passed, 6 skipped, 0 failed. The operator stopped the unit at 16:15 to free the host for the smoke. Log: `full_suite_2026-12-08.log`.
- Part 2 holds the other 112 tests. It started at 16:49. Its result is not in this entry.

### ITC logger audit, repeated

`scripts/audit_itc_contract.py` ran on Contabo against the pinned ITC source. Output: `itc_contract_2026-12-09.json`.
The case is one achievement that first occurs on the terminal transition.
The expected value is true. The logged value is false. The field `passes` is false.
This repeats the earlier audit result on the new host.

### Baseline package `scripts/baseline_repro/`

Changes against the version of commit `c3c9b73`:

- Each seed has a hard time limit, `MAX_SEED_SECONDS`, with a default of 5 hours. The committed version read the time only after seed 0, against a limit of 90 minutes.
- The header gives 0.4 to 1.6 hours for each seed on one RTX 3090. This range is an estimate from published times. It is not a measurement. The committed version assumed 15 to 60 minutes and gave no source.
- Each line of a metrics file holds the maximum resident set size of the process. Each rollout line also holds the total size of the live JAX arrays. The committed version recorded no host memory.
- A sampler records the GPU memory every 30 seconds. The committed version read the GPU memory after the process ended.
- The script reports an exit status of 137 before the time limit as a failure. It reports the same status at the time limit as the time limit.
- The scorer gives a second verdict from the native achievement counts. `pass_rule.json` records this as a descriptive output. The intervals, seeds, windows and verdicts of the rule did not change.
- The header names arXiv versions. The committed version named conference venues that were not verified.
- The header requires 60 GB of host RAM and prefers 90 GB. The committed version required 32 GB from an estimate of 16 GB. The smoke below gives the reason.

Checks:

- `test_score.py` passes 8 of 8 tests.
- `bash -n run_repro.sh` passes.
- The patch applies to a fresh clone of the pin.
- The seed loop of `run_repro.sh` passes 6 of 6 cases with stub commands.
  The cases are two good seeds, a failed seed, the time limit, a kill before the limit, an existing output file, and a kill at the limit.
- `run_repro.sh` as a whole has never run. Its package install and its GPU path are not checked.
- 140 of the 141 pinned ITC requirements have a binary wheel for Python 3.10 and glibc 2.35. `gym==0.26.2` has a source distribution only.

The pinned ITC code differs from the text of Dedieu et al. (arXiv 2502.01591v3) in four places. `PROVENANCE.md` holds the paper passages.

| Item | Pinned ITC code | Paper text |
|---|---|---|
| CNN normalization | Group normalization with one channel for each group | Batch normalization (Appendix A.1.1) |
| Advantage at an episode end | The recursion continues across the end. Only the terminal step is corrected | The recursion stops at the end (Appendix A.1.2) |
| Hidden state at collection | It continues from the previous rollout | A burn-in over the last 5 observations refreshes it (Appendix A.3.1, Table 5) |
| Agent parameters | 54,535,896 | 55.6 M (Table 1) |

A REPRODUCED verdict shows that this code reaches the published values. It does not show that the two implementations are equal. A different verdict cannot name the cause.

### CPU smoke of the patched training path

The smoke applies the patch to a fresh clone, runs `train.py` with `mfrl_dedieu.yaml` on the CPU, and runs `score.py` on the output.
It uses 8 environments and 8 training cycles (6,144 environment steps). The real run uses 48 environments and 217 cycles.
The smoke is a software check. It is not a learning result.

| Attempt | Memory limit | Result | Folder |
|---|---|---|---|
| 1 | 8 GiB | Failed. The OOM killer stopped the unit in cycle 2, 17.6 minutes after the start | `mfrl_smoke_2026-12-09/` |
| 2 | 16 GiB | Passed. 8 of 8 cycles in 1,032 s, exit status 0 | `mfrl_smoke_2026-12-09_run2/` |
| 3 | 16 GiB | Passed with the final patch. 8 of 8 cycles in 603 s, exit status 0 | `mfrl_smoke_2026-12-09_run3/` |

Attempts 2 and 3 use the same seed. Their metrics lines are identical apart from the memory fields.
The scorer read the output of both attempts. Its verdict is INVALID, as the rule requires for one seed.

Memory in attempt 3, from `max_rss_kb` and `live_array_bytes` in `seed0.jsonl`:

- The maximum resident set size rose from 7.46 GiB at cycle 2 to 8.89 GiB at cycle 8. The mean increase is 0.24 GiB for each cycle.
- The live JAX arrays stayed at 0.97 GiB from cycle 2 to cycle 8.
- The cause of the increase is not known. It is not in the live JAX arrays.
- With the same increase over 217 cycles, the value reaches 58.8 GiB (63 GB). No check shows whether the increase continues or whether a GPU run has it.
- The launch therefore needs an instance with 60 GB of RAM or more, and 90 GB is preferred. Read `max_rss_kb` after the first 10 cycles of the first seed. Stop the seed if the trend passes the RAM of the instance.

Logger observation in attempts 2 and 3: the policy at the start of training finished 41 episodes.
The ITC logger counted 118 achievement unlocks. The native Craftax counts gave 125.
The 7 missing unlocks are 6 of `wake_up` and 1 of `place_table`.
This agrees with the audit. It is not an estimate for a trained policy.

### Vast.ai

- At 16:26 the account showed 0 instances.
- The entry of 17 Nov 2026 left the teardown of the feedback rental pending. This check does not show whether the results of that run were recovered.
- No launch is authorized. A launch needs a quote and an explicit yes from Manas.

### State

- The completed tests, the ITC audit and the CPU smoke of the baseline package ran on Contabo without AWS.
- The raw results and the saved weights of the earlier stages are not reachable.
- The baseline reproduction has not run on a GPU. No phase of `BUILD_v6.md` section 13 has started.

### Addendum, 17:20 UTC on 8 Dec 2026: a launch followed this entry

- The subsections "Vast.ai" and "State" give the state before the launch. Their lines are unchanged.
- Manas approved a Vast.ai quote for seeds 0, 1 and 2 of the baseline reproduction between 16:55 and 16:59.
- The instance started at 17:01. The job started at 17:02:55.
- `COMPUTE_LOG.md`, section "Baseline reproduction lease, 9 Dec 2026", holds the record of this lease.
- This lease gives no verdict, because the fixed rule needs 10 seeds.
- This entry does not hold the results of the lease.

### Addendum, 19:09 UTC on 8 Dec 2026: test part 2 and two repairs

- Part 2 completed its 112 tests in 7,827 s: 110 passed and 2 failed. Log: `full_suite_2026-12-08_part2.log`.
- The suite of 284 tests therefore gave 276 passed, 6 skipped and 2 failed on Contabo, before the repairs.
- Both failures are in `tests/test_lineB_v7.py`. Neither one depends on the host.
- `test_planning_identity_includes_evaluation_and_input_controls` failed with `NameError: name 'replace' is not defined`.
  The file imported `replace` inside one other test only.
- `test_unknown_training_exposure_keeps_validation_diagnostic_only` failed with `TypeError: 'int' object is not subscriptable`.
  The failure is at line 763 of `organism/train/organism_agent.py`, in `validate_model_planning`.
  That function adds a batch axis to each leaf of a reset state.
  A reset without `jit` returns 23 of the 63 state leaves as Python scalars. Diagnostic: `diag_state_leaves_2026-12-09.txt`.
  `world_gen.py` of Craftax 1.4.5 and of Craftax 1.7.0 both set these start values as Python literals.
- Before the repair, `validate_model_planning` failed for each call with a non-empty `prefix_actions`.
- A search of the project records found no earlier result for the two tests.
- Repair 1: the test file imports `replace` at module level.
- Repair 2: the validator converts each leaf with `jnp.asarray` before it adds the batch axis.
- No assertion changed.
- After the repairs, each of the two tests passed alone, in 1.81 s and in 184.48 s.
  Logs: `repair_lineB_v7_2026-12-09_test1.log` and `repair_lineB_v7_2026-12-09_test2.log`.
- The other 282 tests did not run again after the repairs. No other test calls `validate_model_planning`.

### Addendum, 20:08 UTC on 8 Dec 2026: results of seeds 0 to 2

- The lease for seeds 0 to 2 ended. Each seed ran 999,936 steps and ended with exit code 0.
- `score.py` returns INVALID for the logger counts and for the native counts. The rule needs 10 seeds, and 3 exist. No verdict exists.
- Seeds 3 to 9 were running on two other machines at the time of this addendum.

| Seed | Reward %, final 50,000 steps | Score, logger counts | Score, native counts | Episodes in the final window | Training episodes |
|---|---|---|---|---|---|
| 0 | 56.57 | 17.90 | 18.03 | 221 | 5,663 |
| 1 | 55.24 | 17.52 | 17.66 | 209 | 5,398 |
| 2 | 54.29 | 16.15 | 16.25 | 203 | 5,199 |
| Mean ± standard error, 3 seeds | 55.37 ± 0.66 | 17.19 ± 0.53 | 17.31 ± 0.54 | | |
| Dedieu et al. 2025, Table 1, 10 seeds | 55.49 ± 1.33 | 16.77 ± 1.11 | | | |

- The 3-seed mean reward is 0.12 points below the published mean. The 3-seed mean score is 0.42 above the published mean.
- The 3-seed means are inside both intervals of `pass_rule.json`, [51.73, 59.25] and [13.63, 19.91]. The rule does not apply to 3 seeds.
- BUILD_v6 section 13.7 records a score 3.02 below the published value for the ITC model-based reproduction. The same difference gives 13.75 for this baseline.
  The 3-seed mean score is 3.44 above 13.75.
- The standard deviation over the 3 seeds is 1.14 for the reward and 0.92 for the score. The published standard errors over 10 seeds imply standard deviations of 4.21 and 3.51.
  Under a normal model, a 95% interval for a standard deviation from 3 values is 0.52 to 6.28 times the estimate. Both intervals include the implied values.
  The 3 seeds therefore do not show a different spread.
- The native counts hold 542, 629 and 439 more unlocks than the logger counts, over all training episodes. The values are float sums, rounded to whole numbers.
  The mean score from the native counts is 0.12 higher. The scorer statement in `pass_rule.json` describes the two counts.
- Exploratory, after the run: the other window for each metric gives 36.32 % for the cumulative reward and 28.05 for the final-window score.
  These means are 19.17 below and 11.28 above the published means. Both are outside the intervals of the rule.
  This comparison is post hoc. It does not identify the windows that Dedieu et al. used.
- Limits: 3 of 10 seeds, one machine, and the ITC code instead of our trainer. The limits in BUILD_v6 section 13.7 apply.
- Source: `result.json` in `~/organism/results/baseline_repro_2026-12-09/pull/` on Contabo. Recount: `python3 score.py --runs <pull>/metrics --pass-rule pass_rule.json`.
- COMPUTE_LOG holds the time, the memory, the charge and the teardown of the lease.

### Addendum, 01:55 UTC on 9 Dec 2026: verdict of the baseline reproduction with 10 seeds

- The 10 seeds of `pass_rule.json` are complete. Each seed ran 999,936 steps and ended with exit code 0. No seed was dropped, replaced or run again.
- Verdict of the rule: `REPRODUCED`. The verdict with the native counts is `REPRODUCED`.
- Reward: 53.46 ± 0.85 % over 10 seeds. Published: 55.49 ± 1.33 %. The mean is inside the interval [51.73, 59.25].
- Score: 16.13 ± 0.61 over 10 seeds. Published: 16.77 ± 1.11. The mean is inside the interval [13.63, 19.91].
- Difference from the published mean: -2.03 reward points with a standard error of 1.58, and -0.64 score points with a standard error of 1.27.
  Each standard error is the square root of the sum of our squared standard error and the published one.

| Seed | Contract | Reward %, final 50,000 steps | Score, logger counts | Score, native counts | Episodes in the final window | Training episodes |
|---|---|---|---|---|---|---|
| 0 | `64795700` | 56.57 | 17.90 | 18.03 | 221 | 5,663 |
| 1 | `64795700` | 55.24 | 17.52 | 17.66 | 209 | 5,398 |
| 2 | `64795700` | 54.29 | 16.15 | 16.25 | 203 | 5,199 |
| 3 | `64815377` | 49.08 | 13.05 | 13.14 | 194 | 5,354 |
| 4 | `64815377` | 54.86 | 16.97 | 17.09 | 222 | 5,418 |
| 5 | `64815377` | 49.31 | 13.00 | 13.10 | 206 | 5,334 |
| 6 | `64815377` | 55.73 | 17.97 | 18.13 | 210 | 5,282 |
| 7 | `64815110` | 53.62 | 16.06 | 16.14 | 203 | 5,632 |
| 8 | `64815110` | 50.96 | 14.76 | 14.80 | 213 | 5,195 |
| 9 | `64815110` | 54.93 | 17.96 | 18.06 | 220 | 5,183 |
| Mean ± standard error, 10 seeds | | 53.46 ± 0.85 | 16.13 ± 0.61 | 16.24 ± 0.62 | | |
| Dedieu et al. 2025, Table 1, 10 seeds | | 55.49 ± 1.33 | 16.77 ± 1.11 | | | |

- Spread: the standard deviation over the 10 seeds is 2.70 for the reward and 1.93 for the score. The published standard errors imply 4.21 and 3.51.
- Machines: seeds 0 to 2 ran in contract `64795700` (Oman), seeds 3 to 6 in contract `64815377` (Vietnam, machine `144797`) and seeds 7 to 9 in contract `64815110` (Quebec, machine `35768`).
  The mean score for each machine is 17.19, 15.25 and 16.26. The mean reward is 55.37, 52.25 and 53.17 %.
  The machine and the seed number are confounded, so these means do not test a machine effect.
- Native counts: the mean score from the native counts is 16.24 ± 0.62. It is 0.11 above the score from the logger counts.
  Both counts give the same verdict.
- Secondary values, descriptive: the cumulative reward is 35.18 ± 0.64 %, and the final-window score is 26.34 ± 1.03.
- Independent recount: a second script computed the metrics from the 10 raw files. A separate agent session wrote it from the text of the rule and a description of the log format.
  The brief of that session named one folder with copies of the 10 raw files. It forbade every other folder, and it held no value from `score.py`. The copies have the SHA-256 values of `manifest.json`.
  The recount gives the same verdicts and the same episode counts. Its per-seed values differ from `score.py` by 7.1e-15 at most.
  Window boundary: the final window of `score.py` holds the 11 rollouts with a step above 949,936, which is 50,688 steps. With the 10 rollouts that lie completely inside the final 50,000 steps, the recount gives 53.44 ± 0.84 % reward and the verdict `REPRODUCED`. This second window is descriptive.
  Limit of this check: one language model wrote both scripts, so the two scripts can share one wrong reading of the rule.
  The script and its output are `independent_recount.py` and `independent_recount.json` in the folder of the 10 seeds.
- What the verdict shows: the pinned ITC code in the model-free configuration gives 10-seed means inside the fixed intervals around the row "Our best MFRL".
- What the verdict does not show: limits 1 to 4 of BUILD_v6 section 13.7 apply. The run does not test our trainer. The code differs from the paper text in four places. The metric windows and the logger of Dedieu et al. are not known.
- The intervals are wide. The rule accepts a mean within 3.76 reward points and 3.14 score points of the published mean. This rule cannot detect a smaller difference between the two implementations.
- Next steps of BUILD_v6 section 13.7: the corrected-environment arm with Craftax 1.7.0, and the Dedieu recipe in our trainer. Each run needs its own quote.
- Seeds 3 to 9 started after the values of seeds 0 and 1 were known. The rule, the seeds and the code did not change between the leases.
  `git diff ba8b7f6 HEAD` on the package lists no change to the scorer, the rule, the patch, the configuration or the launcher at the time of the scoring.
- Hardware: three machines with three driver versions. The run does not set deterministic GPU operations.
- Source: `result.json` and `manifest.json` in `~/organism/results/baseline_repro_2026-12-09_all10/` on Contabo. Recount: `python3 score.py --runs <all10>/metrics --pass-rule pass_rule.json`.
- Consistency: each per-seed value of `result.json` equals the value that its instance computed within 2.5e-14. 9 of 10 seeds differ in the last digits.
  The instances ran Python 3.10, and Contabo runs Python 3.12.3. On Contabo, a plain left-to-right sum in place of the built-in `sum` reproduces the instance values exactly in 10 of 10 seeds.
  The applied patch, the configuration, the rule, the Craftax version and the package list are identical in the three pulls. Source: `consistency_check.json` and `consistency_check.py` in the folder of the 10 seeds.
- COMPUTE_LOG holds the time, the memory, the charges and the teardown of the three leases.

---

## Evolved meta-parameter schedules recorded, 7 Dec 2026

Manas asked to record a plan for a search over the links between internal signals and meta-parameters.
The formal statement is `../../organism-theory-2026-10/THEORY.md` section 10.
The metrics, comparison grid and phases are `BUILD_v6.md` section 13.
No code was written. No run was started. No result exists for this line.
The blockers are in `BUILD_v6.md` section 13.6.

---

## Runs stopped at user request, 17 Nov 2026

The user requested stopping the runs.
The scheduled continuation is disabled; no next run remains armed.
The original feedback training process received SIGTERM after its PID, start ticks, full command, and process group matched.
The training process and bootstrap then exited.
The bootstrap exit marker records failure.
`feedback_001/results/run.json` records `stopped_after_failure` and the terminated training attempt.
The stop request occurred at epoch `1794904279.919583`.
The normal, empty-memory, and zero-control evaluations remain unstarted.
92,160 acquired interactions appear in the final inspected status for one development seed.
20 complete cycles appear in that status.
3,000 imagined-policy updates appear in its counters.
The interrupted stage is `real_collection`.
These counters do not establish successful training completion or efficacy.
Attention remains closed with its prior failures and recovery preserved.
The existing feedback watcher retains sole ownership of final recovery, verification, teardown, and frozen CPU analysis.
Those final operations remain pending at this update.
The live watcher logged repeated status-check failures before the stop request.
The latest inspected failure occurred at epoch `1794904101.6964118`.
Rental destruction is not yet verified; billing may continue until provider absence is confirmed.
No restart, replacement, extension, or source change is authorized.
Both CPU operations records preserve the stop evidence and prior entries.

Implemented:

- Stopped the active training process and verified its exit.
- Disabled the existing scheduled continuation.
- Preserved failed and unstarted branches while leaving recovery ownership unchanged.

---

## Feedback continues in imagination; attention closure rechecked, 17 Nov 2026

Feedback remains running at the read-only review near 08:08 UTC.
92,160 acquired interactions appear for one development seed in `feedback_001/results/train_dynamic_s0/status.json` on cpu-angad.
101,376 interactions remain the frozen target.
19 complete cycles appear in that status.
2,700 imagined-policy updates appear in its counters.
The stage remains `imagination`; training completion is unverified.
The original normal, empty-memory, and zero-control evaluations remain queued and unstarted.
No second evaluation process was started.

The existing relay returned an exact CPU/GPU status-content match at epoch `1794902899.9487019`.
The original bootstrap PID, start ticks, and raw full command match the saved identity.
The original training process retains its recorded PID and start ticks.
The original feedback guard, watcher, and relay retain their local process identities.
The latest inspected periodic sync completed at epoch `1794902861.4199271`.
Final stable feedback recovery, frozen CPU analysis, and teardown remain pending.
The watcher retains sole ownership of those operations.

`vastai show instances --all --raw` returned only the existing feedback contract at epoch `1794902894.5496142`.
Attention remains absent from the provider listing.
Its recorded guard, watcher, and relay remain absent locally.
The attention recovery receipt and recovered watcher report remain unchanged.
Its failed target, interrupted imagination, unavailable evaluations, and unstarted legacy feedback branches remain in the prior accounting.
The missing recovery-stop marker still reflects bootstrap exit before lease-margin quiescence.
Earlier backup failures, diagnostic failures, and the failed injected-orphan optimization remain preserved.
No optimization was deployed.

The CPU `operations/live_continuation_check.json` records contain appended evidence under both owners.
Readback checks confirmed preservation of every earlier field and continuation entry.
No achievement summaries were interpreted or promoted.
The incomplete attention run blocks a full-target comparison.
Source-row reconstruction and falsification remain required before any efficacy claim.

The same bounded one-shot is rearmed for 17 November at 10:30 UTC.
The corresponding local time is 16:00 IST.
Its identifier remains `scheduled-task:1f7432c4-4dcd-49cd-a9f3-9f9bc5b245b1`.
The next review checks training completion or evaluation progress through the existing relay.
All original runner, recovery, and hard deadlines remain binding.
No lease, controller, rate, architecture, or source change occurred.
The Mac handled metadata transport and text edits only.
No CPU or Mac training or model construction occurred.

Implemented:

- Appended provider and process checks to both existing CPU operations records without removing historical evidence.
- Updated canonical status and compute records with the remaining feedback work.
- Rearmed the existing one-shot before the original deadlines.

---

The [research contribution review](CONTRIBUTION_REVIEW.md), 17 November 2026, returns SHARPEN.
It distinguishes the proposed explanation from the implemented reader comparison and recommends a discriminating design before further training expenditure.
The review changes no active lease, frozen run, or historical result.

## Attention timed out and recovered; feedback continues, 17 Nov 2026

Attention failed to reach its declared interaction target before the shared runner deadline.
`continuing_001/results/run.json` records `TimeoutExpired` and `stopped_after_failure`.
The training attempt ended at epoch `1794897130.280243`.
The bootstrap exit marker records failure.
No attention training, evaluation, or bootstrap process remained in the live GPU process check.

92,160 acquired interactions were retained for one development seed in `continuing_001/results/train_attention_s0/status.json` on cpu-angad.
101,376 interactions were required by the frozen target in that file.
19 complete training cycles appear in its final status.
2,700 imagined-policy updates appear in its counters.
The interrupted stage remains `imagination`.
The analyzer found twenty saved acquisition files; acquisition availability does not mean that every training cycle completed.
Both final attention evaluations remain unstarted.
The original job's legacy feedback training and its evaluations also remain unstarted.
These branches remain in the runner and analysis accounting; they were not replaced or retried.
The separate approved feedback job remains the selected comparator, but the full-target comparison is unavailable.

The original attention watcher completed stable GPU-to-CPU file verification before destroying its own rental.
12,677 files passed size and SHA checks, from `continuing_001/operations/recovery_verified.json`.
4,654,526,961 bytes appear in that verified inventory.
8,161 NPZ files passed CRC checks in that record.
Zero CRC errors were recorded.
The source manifest identity is `94f23bb530f9234e3e712bbeaf48cfa9bf791f4c91094b5e785179e4dfb964fb`.
The only missing parent marker is `mantle-recovery-stop.json`; the bootstrap exited before lease-margin quiescence was needed.
Verification covers the retained source inventory, not unsaved frames or exact trainer recovery.
The earlier backup interruption and failed injected-orphan retention optimization remain preserved below.
No optimization was deployed.

Provider absence passed at epoch `1794897437.666971`, from the attention watcher's local event log.
An independent `vastai show instances --all --raw` query then returned only the existing feedback contract.
The attention guard, watcher, and relay no longer appear under their recorded process identities.
`continuing_001/operations/recovered_ops/watch_report.json` records verified recovery, destruction, and frozen CPU analysis.
The analyzer exited successfully using the frozen `analysis_source/scripts/analyze_itc_mantle.py`.
Zero comparison mismatches appear in `continuing_001/analysis/analysis.json`.
Zero source errors appear in that file.
Its unavailable evaluation and legacy feedback entries remain explicit.
The analysis reconstructs available source rows; successful execution does not establish a scientific gain.
No achievement score, survival gain, novelty, benchmark, or replication claim is promoted here.

82,944 feedback interactions remain recorded for one development seed in `feedback_001/results/train_dynamic_s0/status.json` on cpu-angad.
18 complete feedback cycles appear in that file near 06:37 UTC.
2,400 imagined-policy updates appear in its counters.
Feedback remains in `real_collection`.
Its CPU status contents match the live GPU file.
Its bootstrap PID, start ticks, and raw full command match the recorded identity.
An initial diagnostic stripped the command's final space and falsely reported an identity mismatch.
The corrected raw-command check passed; both records remain in `operations/live_continuation_check.json`.
The original feedback guard, watcher, and relay remain live.
Its latest inspected completed periodic sync occurred at 06:32:55 UTC.
Final stable feedback recovery, provider absence, and frozen CPU analysis remain pending.
The feedback watcher retains sole ownership of those steps and its frozen normal, empty-memory, and zero-control evaluations.

The attention rental closed before its original hard deadline.
Feedback's shared runner cutoff remains 18 November at 12:46:10 UTC.
Its recovery margin starts at 18:41:45 UTC.
Its hard deadline remains 20:41:45 UTC.
Both spending caps and the frozen source remain unchanged.
The same single one-shot continuation is rearmed for 17 November at 08:00 UTC.
The corresponding local time is 13:30 IST.
Its identifier is `scheduled-task:1f7432c4-4dcd-49cd-a9f3-9f9bc5b245b1`.
No new lease, controller restart, extension, rate increase, source change, or competing backup writer occurred.
The Mac performed metadata transport, provider orchestration, and canonical text edits only.
No CPU or Mac training or model construction occurred.

Implemented:

- Appended process, provider, timeout, and recovery evidence to the existing CPU operations records.
- Recorded the failed attention target and preserved every unstarted branch.
- Verified attention teardown and inspected frozen CPU analysis accounting.
- Rearmed the existing bounded continuation for the remaining feedback run.

---

## Automatic backups resumed; runner cutoff review armed, 17 Nov 2026

Both existing rentals still report running in the unfiltered, all-page provider listing.
Both local guards, watchers, and relays retain their recorded process identities.
Both live bootstrap PID, start ticks, and full command match the saved identities.
Neither bootstrap has an exit marker at the check near 06:01 UTC.
No lease, controller, rate, deadline, architecture, or training source changed.
The earlier source-hash verification remains recorded; this check did not repeat bundle hashing.

87,552 attention interactions remain recorded for one development seed in `continuing_001/results/train_attention_s0/status.json` on cpu-angad.
19 completed attention cycles appear in that file.
2,700 imagined-policy updates appear in its counters.
Attention remains in `real_collection`.
82,944 feedback interactions appear for one development seed in `feedback_001/results/train_dynamic_s0/status.json` on cpu-angad.
17 completed feedback cycles appear in that file.
2,100 imagined-policy updates appear in its counters.
Feedback entered `imagination`; its acquired interaction count does not imply that the current cycle finished.
These execution counters do not establish achievement, survival, or a completed training comparison.
Saved achievement summaries were not reconstructed or interpreted in this check.

Both automatic backup watchers resumed periodic sync without a restart.
Attention logged consecutive completed syncs at 05:47:33, 05:52:49, and 05:58:04 UTC.
Feedback logged consecutive completed syncs at 05:45:36, 05:50:56, and 05:56:11 UTC.
Both CPU status contents exactly matched their live GPU status contents during the relay checks.
Attention's GPU status timestamp remains 05:27:00 UTC, matching the CPU copy's timestamp.
Its unchanged status therefore does not itself demonstrate another backup failure.
Feedback's matching status timestamp is 05:53:43 UTC.
The prior interruption remains unresolved and preserved below.
Periodic sync success and matching status metadata do not establish complete stable recovery of every artifact.
Final byte/hash verification, own-instance destruction, provider absence, and frozen CPU source-row analysis remain pending.
No competing backup writer or controller was started.
Watchers retain sole ownership of those recovery and analysis steps.

The CPU `operations/live_continuation_check.json` records append the new snapshots without removing earlier fields.
Each appended check includes the live runner manifest, bootstrap identity, CPU/GPU status comparison, and local controller commands.
The first diagnostic used the wrong location for that record and failed to read it.
The corrected diagnostic read the existing `operations/` records successfully.
The Mac performed metadata transport, provider orchestration, and canonical text edits only.
No CPU or Mac training or model construction occurred.

Attention's shared runner cutoff remains 17 November at 06:32:09 UTC.
Its recovery margin starts at 08:22:04 UTC.
Its hard deadline remains 10:22:04 UTC.
Feedback's shared runner cutoff remains 18 November at 12:46:10 UTC.
Its hard deadline remains 20:41:45 UTC.
The existing single one-shot is rearmed for 17 November at 06:35 UTC, immediately after the attention runner cutoff.
The corresponding local time is 12:05 IST.
The next review must preserve the expected timeout or incomplete branch if the full target remains unmet.
Feedback retains its frozen normal, empty-memory, and zero-control evaluation sequence after training.
No further rental, replacement, restart, extension, or spending authorization exists.

Implemented:

- Appended live metadata checks to the existing CPU operations records.
- Recorded resumed automatic backups and the limit of the status-file freshness check.
- Rearmed the same bounded continuation to inspect the attention cutoff and watcher recovery.

---

## Live training reviewed; backup interruption retained, 17 Nov 2026

Both approved contracts report running in the unfiltered, all-page provider listing.
Both guards, watchers, and isolated relays retain their recorded process identities.
Both live bootstrap identities match the saved PID, start ticks, and full command.
Both GPU source bundles match the frozen hash `91d945d37ce492319465643c9a0e8eb481ee762b8d2c8711d63e87999a3a91fd`.
No lease, restart, rate, deadline, architecture, or training source changed.

87,552 attention interactions were recorded for one development seed in the live GPU `train_attention_s0/status.json`.
19 completed attention cycles appear in that file.
2,700 imagined-policy updates appear in its counters.
78,336 feedback interactions were recorded for one development seed in the live GPU `train_dynamic_s0/status.json`.
17 completed feedback cycles appear in that file.
2,100 imagined-policy updates appear in its counters.
Both agents remain in `real_collection`.
The live checks occurred near 05:46 UTC.
Neither bootstrap has an exit marker.
These are execution counters, not independently reconstructed achievement or survival results.
The full-target comparison and final frozen evaluations remain unavailable.
One development seed cannot establish training-run stability, a gain, novelty, or a full benchmark result.

The CPU owners preserve these snapshots in `operations/live_continuation_check.json` under each job.
The attention record retains its earlier fields and appends the new check.
The snapshots include the live status, source identity, bootstrap identity comparison, and provider metadata.
The check reads metadata without model construction or training on CPU or Mac.
An earlier CPU hash diagnostic failed because its Python lacks `hashlib.file_digest`.
The later streaming GPU hash check passed for both source bundles.
The Mac performs transport, provider queries, and edits to these local canonical records only.

Backup interruption blocks a claim of current, complete CPU recovery.
The attention watcher's last completed sync was 16 November at 21:35:33 UTC at this review's initial check.
The feedback watcher's last completed sync was 16 November at 21:38:32 UTC at that check.
Both watchers subsequently logged repeated status failures without preserving outer SSH error text.
Manual status operations through both existing relays passed during this review.
The feedback watcher independently completed another periodic sync at 05:45:36 UTC without a restart.
The attention watcher has an active SSH operation; its next completed sync remains unverified.
No competing backup writer or replacement controller was started.
The cause of the interruption remains unresolved.
The prior outage and failed injected-orphan retention optimization remain preserved below.
No optimization was deployed.
Stable final byte/hash verification, provider absence, and frozen CPU source-row analysis remain pending.

The attention shared runner cutoff remains 17 November at 06:32:09 UTC.
Its recovery margin begins at 08:22:04 UTC.
Its creation-anchored hard deadline remains 10:22:04 UTC.
The feedback shared runner cutoff is 18 November at 12:46:10 UTC, reconstructed from `run.json` and its unchanged execution limit.
Its recovery margin begins at 18:41:45 UTC.
Its hard deadline remains 20:41:45 UTC.
The original spending caps remain unchanged.
The existing one-shot continuation is rescheduled for 17 November at 06:00 UTC, before the attention cutoff.
The corresponding local time is 11:30 IST.
The next check must inspect automatic backup recovery and preserve any timeout or incomplete training branch.
Watchers retain sole ownership of backup, final recovery, own-instance destruction, and frozen CPU analysis.
No third instance is authorized.

Implemented:

- Recorded current GPU progress and exact process/source checks in the existing CPU operations layout.
- Updated canonical status and compute accounting without changing the approved execution.
- Rearmed one bounded continuation before the nearest runner cutoff.

---

## Feedback rental started; attention training continues, 17 Nov 2026

The approved feedback rental started after the unavailable offer failed.
Contract `60971918` uses the refreshed L40S offer `57396513`.
Its hourly compute and storage cost is below the approved quote.
The additional spending cap and original attention rental limits remain unchanged.
The compute log records the actual rates, transfer allowance, and destruction deadline.
The earlier availability failure remains preserved below and in the feedback job's operations records.

The frozen source bundle passed its file-identity checks before execution.
The GPU arithmetic check passed.
The fresh feedback agent entered `real_collection`, from `feedback_001/operations/launch_check.json` on cpu-angad.
No completed interaction round or optimizer update was recorded at that check.
Its declared target remains the original complete-round interaction budget, followed by the frozen memory and control interventions.
The pilots are not repeated.
This setup result does not establish learning, survival, or sample-efficiency gains.

The job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/feedback_001/`.
The separate destruction guard is armed.
The direct GPU-to-CPU backup test passed, from `operations/live_sync_check.json`.
The recovery watcher is active, from `operations/watch_controller.json` and the matching live process.
Final stable file-identity verification remains pending.
The next scheduled review is 16 November at 23:00 UTC.
The corresponding local time is 17 November at 04:30 IST.

50,688 real interactions were recorded for the attention development agent, from `continuing_001/results/train_attention_s0/status.json` on cpu-angad.
11 complete cycles were recorded in that same status file.
The original runner cutoff remains unchanged.
The existing runtime projection still prevents a promise that the attention run will reach its full target.
An incomplete attention run leaves the planned full-target comparison unavailable.
The retained runs remain exploratory and use one development seed.

---

## Matched training started; additional feedback rental unavailable, 17 Nov 2026

The attention agent is training under the original rental limits.
All four pilots and the complete feedback-checkpoint evaluation passed their execution gates.
46,080 real interactions had been acquired at the live continuation check, across development seed zero, in `operations/live_continuation_check.json`.
The main feedback run has not started.
Learning, survival, and sample-efficiency gains remain unverified.

The original completion estimate was too low.
Independent reconstruction projects the queued work beyond the shared runner deadline.
`operations/runtime_budget_check/check.py` and `check.json` preserve its source rows and calculations.
The optimistic optimizer-only projection excludes collection, evaluation, persistence, and recovery.
It is an empirical projection rather than a mathematical lower bound.
Warm world-model durations remained approximately stable while collection and reclamation costs grew.
One-time cold compilation alone does not explain that growth.
The original spending cap and destruction deadline remain unchanged.

The backup transport recovered after a prolonged interruption.
Two consecutive normal syncs completed during the read-only health audit.
Earlier CPU transport logs contain GPU SSH authentication failures.
The longer interruption has no corresponding CPU events, so its exact cause remains unknown.
The Mac watcher discarded the relevant outer SSH error text.
The watcher, credential relay, and destruction guard remained live.
No competing recovery writer or corrective restart was introduced.
Live synchronization is separate from final file-identity verification.

The bounded CPU profile is `operations/journal_runtime_profile/result.json` under the current job owner.
It found history-dependent archive accounting without importing JAX or constructing a model.
The recorded source files remained unchanged.
The candidate that skipped unchanged-cutoff cleanup preserved tested retained views but failed the injected-orphan retention control.
It is not established as an unconditional replacement and was not deployed.
Any later optimization must preserve reachability, exact byte accounting, RNG ownership, and atomic cap failures.

Manas approved an additional feedback rental within its separate spending cap.
Its prepared job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/feedback_001/`.
The fresh feedback job reuses the exact frozen training source and the original interaction target.
It omits the already completed pilots and includes the declared frozen evaluations.
The planned comparator is the new feedback job, selected before its outcomes.
Any legacy feedback attempt remains recorded separately and is not an independent training replication.
An incomplete attention run leaves the planned full-target comparison unavailable.

The new rental has not launched.
The quoted listing appeared in search results but the create endpoint returned `no_such_ask`.
The API response explicitly reports that the instance type is unavailable.
An unfiltered provider listing verified only the existing attention rental before the diagnostic request.
The final availability receipt belongs in the feedback job's operations records.
Retain the approved model, resource minima, rates, spending cap, and lease limit for a refreshed equivalent listing.
Higher rates or a different GPU model require another quote.
The next continuation must verify provider state before any creation retry and prevent duplicate rentals.
The final unfiltered provider check found no feedback rental.
Its receipt is `feedback_001/availability_state.json` under the shared CPU jobs directory.
The next approved-availability review is scheduled for 16 November at 20:49 UTC.
The corresponding local time is 17 November at 02:19 IST.
This earlier review supersedes the historical review time recorded below.

50,688 real interactions had been acquired at the final live check in this turn, across the attention development run.
270 imagined-policy updates had completed in its first production imagination stage, from its latest cycle counters.
The attention rental still reports running.
No training parameter, source bundle, or original rental limit changed.

---

## Continuing trainer running on approved rental, 16 Nov 2026

Continuing training and frozen-checkpoint evaluation are implemented.
All four pilots completed their declared continuing schedules.
Learning, survival, flexibility, sample efficiency, and novelty remain unverified.
The previous rental is destroyed.
The new approved rental is created, with its external destruction guard armed.
The feedback checkpoint evaluation is running.
The matched learning comparison remains pending.
This entry supersedes the earlier statement that the continuing loop is missing.

The later live status check is `operations/live_status_check.json` under the current CPU job owner.
Both completed pilots passed the runner's declared acquisition and optimizer-count checks.
9,216 real interactions were collected per completed pilot, across development seed zero, from their saved summaries.
110 imagined-policy updates had completed in the constant-control pilot at this check, from its latest cycle counters.
The provider reports the L40 rental running.
The backup watcher and independent destruction guard remain active.
These are execution observations; the early-learning comparison has not started.

A subsequent status check found all pilot summaries complete with the declared update counters.
Their source files are `results/pilot_*/summary.json` under the current job owner.
The feedback checkpoint restored and is producing evaluation episodes.
63 evaluation worlds had completed at this check, from `results/eval_pilot_dynamic_s0_normal/episodes.json`.
The full frozen-evaluation gate remains pending.
The main learning runs remain queued behind that gate.
The L40 rental, direct backups, and destruction guard remain active.
The current check supplies no comparison of learning speed or survival.
Review the remaining execution budget at the next milestone before promising completion of all queued work.

Implemented:

- Preserved collector state, codebook, normalization, optimizer state, and RNG across collection rounds.
- Restored the pinned training schedules through the separate continuing profile.
- Added grouped factual-bank access and full-sequence gradient accumulation without changing optimizer counts.
- Connected journal reclamation to occupied replay rows and active lives, with monotonic life identifiers.
- Added incremental event shards, bounded artifacts, parameter provenance, stage counters, and failed-stage preservation.
- Added frozen-policy evaluation with fixed worlds and memory/control interventions.
- Added streaming source-row reconstruction that preserves failed, incomplete, and unstarted comparisons.
- Extended the existing runner with sequential training, checkpoint restoration, storage limits, and process-group timeout cleanup.
- Started direct GPU-to-CPU backups and a separate recovery watcher under the original destruction deadline.

57 CPU tests passed in `mantle/continuing/checks/trainer_combined_runtime_corrected.log` on cpu-angad.
7 runner tests passed in `mantle/continuing/checks/runner_bounded_logs.log`.
9 analysis tests passed in `mantle/continuing/checks/analysis_final_cpu.log`.
An independent terminal-row calculation matched the synthetic pooled score.
`analysis_independent_reconstruction.json` records that check and the closed GPU gate's no-episode control.
The analyzer records selected-column identities without reading image arrays.
These checks use tiny policies and fixtures rather than training the official model on CPU.
The source-level comparison uses abstract shapes only.
The later GPU initialization check matched parameter arrays across the declared initialization batches.
Its evidence is `results/pilot_b0_s0/config.json` under the current job owner.
Compiled world-model memory accounting passed before actual gradients.
Its evidence is `results/pilot_b0_s0/cycle_000000/world_model_memory.json`.

4,608 real interactions were acquired in the first baseline pilot round, across development seed zero, from its saved status and acquisition files.
32 real-policy updates completed in that round, from `cycle_000000/real_policy.json`.
1,500 world-model optimizer updates completed in that round, from `cycle_000000/world_model.json`.
25 tokenizer updates completed in that round, from the source update trace.
The second round exercises the declared imagination and replay-overwrite settings.
These observations validate execution rather than comparative learning or steady-state throughput.

Independent reconstruction exposed unequal-mask gradient weighting as a consequential confound.
Naive chunk averaging failed its known-answer case.
The corrected weighting matched the full-batch gradient within numerical tolerance.
`independent_fixtures.*` preserves the alternatives and executed outcomes.

Independent review also found repeated tokenizer compilation and a deadline overrun reported as completion.
The corrected tokenizer reuses compilation for repeated shapes.
The corrected trainer rejects expired entry and stage overruns.
`independent_tokenizer_cache*` and `independent_deadline*` preserve both outcomes.
The configured Sinkhorn sampler passed with the corrected tokenizer and grouped factual banks.
`sinkhorn_frame_tokenizer_corrected_retry.*` records its positive boundary case and resource use.
An earlier generated-bytecode source-cleanliness failure remains preserved.

The first extended runner allowed stdout to escape the aggregate artifact cap.
It also omitted pilot restoration when final evaluation was disabled.
Both findings are fixed.
`independent_runner_retry.*` preserves the sparse-log counterexample.
`independent_runner_corrected.*` verifies bounded logs, unconditional restoration, aggregate rejection, and timeout cleanup.
The reader thread has a bounded cleanup allowance after process-group termination.
`independent_checkpoint_interfaces.log` records the separate checkpoint/evaluator ownership check.

The proposed next job first validates all readers with continuing production-batch cycles.
It then starts fresh attention and feedback-control agents for an exploratory early-learning comparison.
Pilot checkpoints cannot initialize those learning runs.
`BUILD_v6.md` section 12.9 freezes the job scope, measurements, and stop rules.
`COMPUTE_LOG.md` owns the fresh quote and approval status.
Contract `60911980` uses the approved L40 offer and unchanged quote.
Its receipts and source manifest belong to `mantle/jobs/continuing_001/` on cpu-angad.
Source staging, dependency setup, CUDA arithmetic, and model construction passed.
The first staging attempt failed because the base image lacked the workspace directory.
The corrected attempt created that directory and verified every staged runtime source file.
No training parameter, rate, or deadline changed.
The independent destruction guard remains armed.
The automatic recovery watcher passed its live backup check and is running.
Its bounded transport retries preserve the original deadline.
It verifies recovered file identities before requesting destruction and provider absence.
The source bundle remains unchanged.

The next results review is scheduled for 16 November at 23:22 UTC.
The corresponding local time is 17 November at 04:52 IST.
The task identifier is `scheduled-task:1f7432c4-4dcd-49cd-a9f3-9f9bc5b245b1`.
This continuation cannot authorize another rental or an expanded budget.

Drawbacks:

- Exact trainer resume is absent. Interrupted jobs retain evidence and weights but cannot continue their optimizer and replay state.
- Production throughput is unknown. Published runtime supplies a reference rather than a Mantle completion guarantee.
- One development seed cannot establish training-run stability. Confirmation requires fresh independent runs after selecting the protocol.
- Corrected Craftax and sampler behavior differ from the published implementation. Published scores cannot act as reproduced baselines.

---

## Mantle full-cycle integration gate completed, 16 Nov 2026

All four arms completed the bounded real, world-model, and imagined training cycle.
The rental is destroyed, and provider absence is verified.
Independent reconstruction passed for every arm.
This establishes software integration, not improved learning, survival, flexibility, or sample efficiency.
The current Mantle adapter still lacks a continuing benchmark loop.

Implemented:

- Connected the wrapped policy to real PPO, the original tokenizer/world-model fitting paths, factual-bank imagination, and imagined PPO.
- Added bounded full-cycle selection to the existing runner and bootstrap.
- Preserved acquisition before updates, source corrections, stage counters, parameter snapshots, package versions, and failures.
- Added independent reconstruction of forecast targets, causal replay, factual-bank descriptors, imagined masks, and checkpoint changes.

The job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/full_cycle_001/`.
`source.tar.gz` and `manifest.json` identify the frozen executed source.
The source bundle hash is `8e0d9b62b5f2d812e557549a724927a55086cbe4102e896feacb27bd8aa0ce0d`.
The upstream revision remains `4dfa22a770bfca8871ca77144c98adf8d372b79e`.
Every arm uses corrected Craftax and the same recorded terminal-copy correction.
The original upstream clone remains unchanged.

The arms are B0, ordinary attention, constant control, and feedback control.
96 real interactions appear in each arm, across one development seed, in `recovery_manifest.json`.
Each arm records one real policy update.
Each arm records one world-model update after tokenizer fitting.
Each arm records one imagined policy update.
Zero completed real episodes appear in each arm.
Achievement scores remain unavailable.
The arms share their initialization seed and do not establish stability across independently trained agents.

The process exited successfully.
79 recovered files match their source checksums and sizes, as recorded in `recovery_manifest.json`.
All recovered NPZ files passed their CRC checks.
Acquisition files, event journals, source copies, logs, parameter snapshots, and the environment freeze remain on cpu-angad.
The Mac stored orchestration metadata; model and dataset transfers did not use Mac files.
`transport_cleanup.json` records removal of the temporary orchestration directory after its metadata reached cpu-angad.

Independent reconstruction used `checks/verify_full_cycle.py` in fresh CPU processes without model initialization or optimizer updates.
`checks/metric_correction_rerun.json` records the exact commands and successful exits.
Each command used the existing policy environment and the recovered arm directory:

```sh
JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 /mnt/data/organism-crafter/mantle/itc-test-venv/bin/python /mnt/data/organism-crafter/mantle/jobs/full_cycle_001/checks/verify_full_cycle.py --execute --mode dynamic --results /mnt/data/organism-crafter/mantle/jobs/full_cycle_001/results
```

The other commands substitute the corresponding arm name.
Forecast masks matched independent reconstruction exactly.
Forecast values passed the declared numerical tolerance.
Causal selections, replay anchors, and stored event contents matched source rows.
Policy, world-model, and codebook snapshots contained finite arrays.
Policy parameters changed across the saved interval from `after_real` to `after_imagined`.
The missing intermediate snapshot prevents attributing that interval through checkpoint evidence alone.
World-model initialization changes remain unverified because no initial world-model snapshot was saved.
These limits do not change the verified component invocation and counter checks.

Boundary coverage is absent from the logged GPU decision windows.
Each window has a terminal flag on its final imagined transition, but no subsequent logged reset-before-frame event.
The bootstrap bank was not logged.
These rows therefore do not demonstrate factual-bank invalidation after a boundary.
The configured CPU sampler instrument and tiny positive fixtures exercise that case separately.

Steady-state bank behavior remains unverified.
The gate allocates the declared slot capacity, but its short histories contain fewer valid events.
This does not test prolonged retention or retrieval from a filled bank.

The first verifier mislabeled invalid padding slots as slots suppressed by boundaries.
The corrected instrument reports padding and boundary suppression separately.
`checks/pre_metric_correction/` preserves the original verifier and reports.
Positive, no-boundary, padding-only, and rejected-revival fixtures passed before the corrected reconstruction.
Every corrected mode run passed without changing its frozen runtime source or selecting different data.
The pre-existing numerical and artifact comparisons remained unchanged.

3,587,404,288 bytes was the feedback arm's allocator peak, in one run, from `results/dynamic/summary.json`.
2,746,957,056 bytes was the baseline allocator peak, in one run, from `results/b0/summary.json`.
Cold initialization and compilation prevent interpreting these short runs as steady training throughput.
The earlier memory envelope remains a planning estimate rather than a production bound.

`destruction.json` records successful all-page provider absence verification for contract `60897874`.
The guard and temporary authentication relay stopped afterwards.
US$0.131 is the provider charge snapshot from `charges_reconstruction.json`.
The final invoice remains unverified.
The lease ended before its approved deadline.
Its spending cap remained unchanged.

Recovery failures remain recorded.
SSH closures interrupted several transfers; bounded resumable retries recovered their contents.
`transport_route_correction.json` withdraws the earlier proxy label because both connection descriptions used direct SSH.
The transfer-help wrapper failed before copying and was corrected.
The first metadata copy omitted parent logs; the global completeness check rejected recovery before destruction.
The corrected metadata copy and final full checksum check passed.

The next implementation needs persistent state, the published update schedules, grouped memory access, and replay-aware reclamation.
Repeating `run_cycle` would reinitialize collector, codebook, normalization, and RNG state.
The current reference collector also rejects the production batch.
Do not treat this gate as a competitive ITC reproduction or start benchmark training through that debug path.
`BUILD_v6.md` section 12.8 owns the provisional next milestone.
No later rental or expanded experiment is authorized by this closed lease.

---

## Mantle policy gate completed; full cycle pending, 16 Nov 2026

This historical entry records preparation before the full-cycle rental; the completion entry above supersedes its open status.

All policy integration arms completed after the approved restart.
The rental was destroyed after output recovery.
The world-model bridge is implemented, but its complete GPU cycle remains unverified.
The newly approved full-cycle rental is running; setup and execution outcomes remain pending.
No benchmark, survival, flexibility, sample-efficiency, or novelty result exists.
This entry supersedes the interrupted status below while preserving its failed attempt.

Implemented:

- Connected causal event memory, forecasts, and each reader to the official policy collection and loss paths.
- Added `organism/models/imagined_memory.py` for immutable factual banks during imagination, with persistent invalidation after a predicted reset.
- Added `organism/train/itc_world_model.py` for bounded real collection, real PPO, tokenizer/world-model fitting, imagination, and imagined PPO.
- Added the separate full dependency recipe in `requirements-mantle-full-gpu.txt` without changing the policy gate's recorded environment.
- Preserved acquisition files before updates and recorded stage failures, source corrections, parameter snapshots, and public Flax restoration checks.

The completed job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/policy_integration_001/`.
`recovery_manifest.json` identifies every recovered artifact and its checksum.
`results/` contains completed B0 and attention outputs plus the incomplete first constant-control attempt.
`results_continuation/` contains completed constant-control and feedback-control outputs.
Its process exit code is zero.
The interrupted attempt's interaction and update counts remain unverified.
The provider stop cause remains unverified.

65 real interactions appear in each completed arm's raw rollout, across one development seed, as recorded in `recovery_manifest.json`.
One optimizer update appears in each completed summary.
Zero completed episodes appear in each recovered rollout.
Achievement scores remain unavailable rather than zero.
These arms share an initialization seed and do not constitute independent training replications.

Independent NumPy reconstruction checked forecast targets, masks, reset continuity, and raw causal event selections.
Its scripts and outputs are `checks/reconstruct_updates.*` and `checks/reconstruction_continuation.*` under the job owner.
All saved numeric checkpoint arrays were finite.
Parameter counts matched their summaries.
`checks/checkpoint_reconstruction*` records independently restored checkpoints and selected changes against known initialization controls.
The integer-key decoder required a calibrated Msgpack hook; default restoration failed and remains documented.
The later bridge uses public target-template Flax serialization instead.
Parameter artifacts do not establish exact trainer recovery.

The external guard remained armed through recovery.
`destruction.json` records successful all-page provider absence verification for contract `60886760`.
`guard_cleanup.json` records guard termination after that verification.
`transport_cleanup.json` records removal of temporary recovered data from the Mac.
US$0.078 is the returned charge snapshot from `charges_reconstruction.json`.
The final invoice remains unverified.

The next question is whether the same policy can complete a real, world-model, and imagined update cycle without inconsistent memory access.
The strongest implementation alternatives are stale optimizer ownership, replay boundary misalignment, and factual memory surviving a predicted reset.
The discriminating check executes every stage with the actual pinned components and inspects saved acquisition and parameter artifacts.
It does not compare learning speed.

The bridge records resets before observations and validates them against life identity and transition boundaries.
Imagined trajectories cannot write into factual memory or supply observed forecast labels.
The factual-bank overflow counterexample and pre-correction source remain in `mantle/checks/imagined_memory_adversarial.*` and `imagined_memory_pre_correction.tar`.
Float32 representability is now checked before creating a bank cache.
Eight factual-bank cases passed in `mantle/checks/imagined_memory_tests.log`.
Full dependency imports passed in `mantle/full-cycle/checks/full_imports.log` without constructing a Trainer.
28 bridge and policy-adapter cases passed in `mantle/full-cycle/checks/bridge_terminal_corrected.log` after the sampler correction.
The command ran from `/mnt/data/organism-crafter/source` without full-model allocation or real optimizer updates:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/data/organism-crafter/mantle/itc-full-test-venv/bin/python -m pytest tests/test_itc_world_model.py tests/test_itc_mantle.py -q
```

The process exited successfully with dependency deprecation warnings.

An executed source counterexample confirmed an inherited terminal-copy mask defect.
Integer termination flags still permitted old visual tokens to replace generated tokens after predicted termination.
`mantle/checks/world_model_terminal_copy_counterexample.json` preserves that result.
The bridge executes a recorded source copy with exactly two boolean-mask corrections and leaves the pinned clone intact.
Every arm must use the same correction.
This creates a corrected comparison, not direct reproduction of the published protocol.
Independent configured Sinkhorn execution passed with the corrected loader and a parameter-free world model.
The instrument uses the actual pinned tokenizer and scan implementation.
`mantle/full-cycle/checks/sinkhorn_terminal_corrected_independent.*` preserves its command, captured source identities, and raw values.
The factual read stayed zero after a predicted reset, including later non-reset frames.
Both CPU construction guards rejected the official Trainer.
The pinned clone remained clean before and after the check.
The suspected boolean-times-infinity defect was withdrawn after an executed JAX known-answer check.

The existing runner now selects the bounded cycle through `--full-cycle`; its default remains the policy gate.
The existing bootstrap selects the corresponding pinned recipe before installation.
`mantle/full-cycle/checks/runner_options_check.json` records successful help, dry-run, shell-syntax, and summary-rejection cases.
No output directory was created by either dry run.
Independent runner reconstruction passed success, child-failure, malformed-summary, and deadline cases for both profiles.
`mantle/full-cycle/checks/runner_independent.*` preserves the executable fixtures and actual outputs.
The independent check executed no child trainer or setup command.
The dependency check matches the full CPU freeze and the CUDA pins from the completed policy recipe.
An earlier packaging check used an incorrect assumed dependency count and failed.
`package_check_initial_failure.json` preserves that failed assumption; `package_check_corrected.json` records the exact-pin comparison.

12 GiB is the prospective GPU planning envelope for the proposed default gate, from `mantle/full-cycle/checks/memory_plan.json`.
This is an estimate, not a measured peak.
The calculation uses abstract world-model shapes and the previous measured policy peak.
It allows two unfused tokenizer comparison tensors and a separate workspace reserve.
Expanded shapes and benchmark schedules invalidate the estimate.
Oversized external inputs fail the existing limits rather than silently scaling.
The prepared job owner is `mantle/jobs/full_cycle_001/` on cpu-angad.
Its source bundle and manifest identify the proposed execution without authorizing a launch.

Remaining work:

- Full GPU execution is unverified. Actual world-model initialization, gradients, imagined PPO, and peak memory require the next approved gate.
- Benchmark scaling is unverified. The reference collector and packed-bank limits do not support the published full schedule.
- Appraisal targets remain coarse. Named body and inventory decoding is not implemented or validated.
- Exact recovery is absent. Saved weights omit the complete environment and optimizer execution state.

The approved rental is closed and authorizes no new launch.
The corrected sampler checks and prepared full-cycle job are complete.
Manas approved the new quote in `COMPUTE_LOG.md`.
The next action runs the bounded cycle, recovers its outputs, and destroys the new rental.

---

## Mantle policy integration, 16 Nov 2026

This historical entry records the first interrupted attempt; the completion entry above supersedes its open status.

The factual memory branch now connects to the pinned ITC policy through a shared collection and loss path.
The full ITC world-model training loop remains unconnected.
The approved integration rental stopped during the constant-control arm.
The provider reports a stopped instance; its cause remains unverified.
The recovered run record marks B0 and ordinary attention complete.
It marks constant control attempted without completion.
Feedback control did not start.
Benchmark training remains unrun.
No learning, survival, flexibility, sample-efficiency, or novelty claim follows from these software checks.

Implemented:

- Added `organism/envs/itc.py` for terminal observations, final achievements, boundary classification, and one reset layer.
- Added `organism/models/event_replay.py` for immutable event ownership, sparse selection changes, persistent journal restoration, and bounded replay retention.
- Added `organism/models/mantle_branch.py` for shared event encoding, forecasts, ordinary iterative attention, and gated actor/value contributions.
- Added `organism/models/itc_mantle.py` for the pinned ITC policy, causal bank packing, and matched collection/loss computation.
- Added `organism/train/itc_mantle.py` for bounded real collection, causal replay, offline forecast targets, and a GPU-only optimizer smoke.
- Added `scripts/run_mantle_smoke.py`, `scripts/bootstrap_mantle_gpu.sh`, and `requirements-mantle-gpu.txt` for a bounded disposable GPU job.

The corrected environment uses Craftax 1.7.0 with the ITC policy package versions.
Its CPU environment is `/mnt/data/organism-crafter/mantle/itc-test-venv` on cpu-angad.
The original upstream clone remains unmodified.
The corrected wrapper reads the final native state before resetting.
The original failed logger counterexample remains in `checks/itc_contract.json` under the Mantle evidence directory.
The replacement passes terminal-only achievement, native pixel reset, and time-cap cases.
This resolves the software gate for the corrected comparison, not comparability with published scores.

Each online bank contains completed observations and outcomes from its own life.
The journal preserves historical selections after live eviction.
The collector assigns monotonically increasing life IDs within each stream.
Reusing a released journal life ID is unsupported.
Forecast labels come from completed real rollouts and never enter earlier policy inputs.
The longest horizon uses a sufficiently long rollout rather than a fictitious tail transition.
The learned encoder recomputes selected events under current weights; this implementation consumes no embedding cache.

38 integration cases passed on cpu-angad; source output is `/mnt/data/organism-crafter/mantle/checks/integration_final.log`.
The command ran from `/mnt/data/organism-crafter/source`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/data/organism-crafter/mantle/itc-test-venv/bin/python -m pytest tests/test_itc_mantle.py tests/test_itc_mantle_train.py tests/test_mantle_branch.py tests/test_itc_env.py tests/test_event_replay.py -q
```

The command exited successfully without optimizer updates.
The log contains a TensorFlow Probability deprecation warning.
Official policy shapes trace successfully for B0 and each reader mode in `checks/official_policy_shapes.log`.
Abstract tracing does not execute the real policy or measure its GPU peak.
The CPU package freeze is `checks/itc-test.freeze.txt`.
The installed GPU stack passed its CUDA known-answer operation.
The completed policy arms reported finite loss and gradients.
The stopped attempt does not establish GPU execution for the remaining readers.

7 focused collector and preflight cases passed after the final memory-check change; output is `checks/preflight_collector_final.log`.
That command selects `tests/test_itc_mantle_train.py` in the same environment.
The preflight rejects insufficient physical memory even when the allocator quota appears sufficient.
It also rejects ambiguous multiple-device visibility.
The bootstrap now caps setup independently from the job timer.
Independent review identified both issues before any launch.
Physical free memory remains a point-in-time read, not a reservation against other processes.

Failed attempts remain in `checks/collector_smoke.log` and `checks/collector_smoke_corrected.log`.
The first exposed a NumPy integer passed to a strict seed interface.
The second exposed incorrect test assumptions about final recurrent state and bank ordering.
The collector now converts the seed explicitly.
The corrected fixtures test carry immutability after another transition and select the terminal record by its end step.
Independent review exposed negative replay indices silently wrapping through array gather.
Host inputs now reject them; transformed inputs produce an invalid-index diagnostic and nonfinite policy outputs, which collection rejects.

Remaining work:

- Full world-model training is absent. The smoke does not establish competitive ITC reproduction or episodic imagination.
- Exact trainer recovery is absent. Journal serialization is not an environment, optimizer, or complete execution checkpoint.
- Large replay sizing is unverified. The bounded smoke does not establish that the full replay population fits its archive cap.
- Pixel summaries are coarse. Body- and inventory-specific appraisal is not implemented or validated.
- Controlled-reader GPU execution is unverified. The interrupted gate must finish before longer training receives a quote.

The approved job targets one real PPO update for each arm and stops after any failure.
It records outputs, gradients, GPU telemetry, environment versions, source hashes, and raw episode diagnostics.
Its result is an integration gate, not a performance comparison.
`BUILD_v6.md` section 12.7 owns its fixed scope.
`COMPUTE_LOG.md` records the quoted approval, provider stop, recovery, and proposed continuation.
The job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/policy_integration_001/`.
Its immutable bundle and manifest identify the executed source.
Its raw `results/run.json` preserves the interrupted attempt without rewriting completion states.
Stopped-instance copy succeeded; transfer into the CPU record store remains in progress.
The interrupted arm's interaction and update counts remain unverified.
The proposed continuation preserves completed arms and uses new output paths for the remaining checks.
Manas approved the quoted restart and the same contract restarted.
No old training process remained; the remaining checks use new output paths.
The original lease deadline and spending cap remain unchanged.

The next full-training milestone needs a complete scheduler cycle before a benchmark run.
Source inspection confirms separate tokenizer, world-model, replay, and imagination paths that the smoke does not instantiate.
Replay must carry causal memory anchors and reset flags before each observation.
Upstream imagined burn-in passes stored post-transition boundaries directly as reset inputs.
That is an untested alignment concern, not an executed upstream bug.
Test distinguishable frames around a known reset before adopting that path.
Imagined branches must bind an immutable factual bank and invalidate old-life access at predicted boundaries.
Forecast supervision must initially use observed real trajectories.

---

## Mantle blueprint adoption and first components, 16 Nov 2026

This entry records the earlier component milestone; the policy integration entry above supersedes its open implementation items.

The current design is the supplied [Mantle research and benchmark plan](https://chatgpt.com/space/page_aab34412b2fc8191b3994a4dbecea540), inspected at sequence zero.
`BUILD_v6.md` section 12 now owns the competitive ITC pixel benchmark and parallel symbolic mechanism experiments.
The earlier PPO reader remains a diagnostic instrument, not the main competitive architecture.

Implemented:

- Added `organism/models/event_memory.py`, a bounded CPU reference for factual clips, recent/reservoir retention, immutable records, and pinned historical views.
- Added `organism/models/mantle_reader.py`, the blueprint's four-control, bounded metric/event-bias reader with a Flax NNX controller.
- Added `scripts/audit_itc_contract.py`, which inspects the pinned source and executes a terminal-achievement known-answer case.
- Updated the existing operating plan, theory pointer, provenance, and compute log to the new scope.

The released ITC source was inspected at revision `4dfa22a770bfca8871ca77144c98adf8d372b79e`.
Its clone is cpu-angad `/mnt/data/organism-crafter/upstream/itc` and remains unmodified.
The relevant source owner is `crafter_and_craftax/`.
Its Flax NNX agent is separate from the old Linen PPO adapter.
Its package recipe pins Craftax 1.4.5; our earlier corrected-environment checks used 1.7.0.
The published cumulative score is a different evaluation contract from the earlier checkpoint mean.

The contract audit failed its terminal-achievement gate.
False was the logged outcome when the known answer was true.
The command returned exit status one as specified for this failed gate.
The preserved JSON and log are `/mnt/data/organism-crafter/mantle/checks/itc_contract.json` and `itc_contract.log`.
This counterexample does not quantify error in published runs.
The scorer/reset contract must be resolved consistently for B0 through B3 before promoting benchmark results.

The initial component suite passed before independent adversarial review.
Review then exposed acceptance of contradictory overlapping clips and nonfinite gradients from masked NaN padding.
The old source versions and actual counterexamples remain in `checks/pre_correction_sources.tar` and `checks/pre_correction_cases.json` under the Mantle evidence directory.
Frame and transition fingerprints now reject contradictory overlaps, including non-write offers.
Padding is masked before normalization, preserving finite derivatives for unused slots.
Static/dynamic feedback tests now share the same altered parameters; initialization tests separately check the initially zero hidden-layer gradient.

21 corrected component cases passed on cpu-angad; source output is `checks/components_corrected.log` under the Mantle evidence directory.
The command was:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/data/organism-crafter/test-venv/bin/python -m pytest tests/test_event_memory.py tests/test_mantle_reader.py -q
```

The command ran from `/mnt/data/organism-crafter/source` without optimizer updates.
Checks cover historical selection after eviction, future sentinels, conflicting observations/outcomes, atomic caps, immutable inputs, bounded metrics, partial gradients, and NNX controller gradients.
They do not establish learning efficacy or full training compatibility.

Remaining work:

- Scoring is blocked by the failed known-answer logger case and unresolved native-reset semantics.
- Replay integration is incomplete. The upstream short sequences cannot reconstruct the proposed event bank or supervise the longest forecast horizon.
- Snapshot storage is a reference. Full snapshots and RNG copies are unsuitable for every production replay anchor; sparse checkpoints, deltas, and restoration remain unimplemented.
- The shared event encoder, ordinary iterative reader, predictive heads, actor/value residuals, versioned caches, and full ITC adapter remain unimplemented.
- Exact interruption recovery is unverified because upstream checkpoints omit live execution state.
- Competitive training remains unrun. No Mantle learning, survival, deferred-use, or leaderboard gain exists.

Next resolve the matched scoring/reset contract, then build B1's shared ordinary-memory path and causal replay before B2/B3 training integration.
Keep the ITC world model unchanged for the first reader comparison.
The old short symbolic rental quote is superseded and unapproved; no paid instance started.

---

## Controlled retrieval program, 16 Nov 2026

Manas requested an ambitious Crafter memory program for learning efficiency, survival, retention, and flexible behavior.
`BUILD_v6.md` section 11 owns the current milestone and the conditional full program.
The new request resumes scoped development; it does not reopen the stopped November rental.

Implemented changes:

- Added finite-step controlled energy retrieval to Line A's existing recurrent PPO path.
- Added fixed, static, dynamic, recurrent, and irrelevant-codebook comparisons with shared information and bank dimensions.
- Added no-update fixed/static/empty/codebook interventions for dynamic checkpoints.
- Added local geometry measurements and equal-total-control-budget sensitivity comparisons.
- Added a bounded six-arm GPU runner that invokes the existing trainer and preserves failure status.
- Extended the existing theory and provenance records rather than creating a separate proposal or status file.

The theory owner is `../../organism-theory-2026-10/THEORY.md` section 9.
The code lives in `../../organism-crafter/organism/models/attractor_memory.py`, `retrieval_geometry.py`, and `organism/train/ppo_v5.py`.
The runner is `../../organism-crafter/scripts/run_attractor_pilot.py`.
The crossed evaluator exposes retrieval interventions through `--retrieval-eval-mode`.

Checks ran on cpu-angad, without optimizer updates.
The historical analysis environment remains at `/mnt/data/organism-crafter/test-venv`.
Craftax 1.7.0 was installed as an isolated package overlay at `/mnt/data/organism-crafter/retrieval/craftax-1.7.0`.
This preserves the earlier 1.6.1 environment rather than silently replacing its provenance.
The runtime path sets that overlay first in `PYTHONPATH`.
The source copy remains `/mnt/data/organism-crafter/source`.

The initial energy instrument passed eight known-answer tests.
The integrated retrieval suite passed on the historical package version before the corrected-version check.
The corrected-version checks cover analytic gradients, fixed-control descent, symmetry, empty memory, PPO sequence replay, resets, and graph tracing.
They also cover zero-query backward stability, codebook content replacement, and constant/scheduled finite-difference sensitivity.
The final check output is `/mnt/data/organism-crafter/retrieval/checks/final-tests.log`.
35 non-training tests passed on the corrected package overlay in that recorded command.
6 GPU-only optimizer cases were skipped as required on the CPU host.
11 unrelated cases were excluded by the focused selection expression, which remains in the execution record.
1 planted mortality/decomposition case also passed on Craftax 1.7.0; stdout is `checks/mortality-case.log`.
The source hashes are in `checks/source_manifest.json` under the same owner directory.
The dry-run command manifest and parser check are `checks/pilot_plan.json` and `checks/pilot_plan_check.log`.
GPU optimizer smoke tests remain deliberately skipped on the CPU host.

Independent review exposed a zero-query normalization failure.
The forward pass stayed finite while gradients contained NaNs.
Clipping the squared norm before its square root corrected the failure; the regression cases remain in the suite.
Independent review also corrected sensitivity output names to distinguish control norm from squared energy.

The separate mathematical reconstruction enumerated 59049 bounded two-state schedules.
Its best result matched constant maximum control within floating-point error.
It checked derivative, descent, and state bounds on 100 random banks.
The actual script and stdout are `checks/theory_reconstruction.py` and `checks/theory_reconstruction.log`.
A fixed random-codebook counterexample transmitted field information without episode content.
That failed mechanism interpretation motivated the codebook comparison, rather than a claim of proven memory use.

Limitations and next action:

- Training remains unrun. No learning, survival, retention, or adaptation gain has been measured for this architecture.
- Novelty remains unestablished. Input-driven landscapes, sequential attractor transitions, fast-weight memory, and recurrent control have close prior work.
- The geometry measurement is local. It supplies no nonlinear reachability certificate or proof of quantized attractor addresses.
- The current FIFO is short memory. Long-term retention, learned writes, consolidation, and Crafter adaptation interventions remain conditional designs.
- Runtime costs differ. Static/dynamic share parameters, but dynamic recomputes controls; the recurrent comparator adds parameters.
- The domain is modified symbolic Craftax-Classic. Original pixel Crafter needs a separate reproduction.

Next run the prepared GPU smoke tests, then the bounded exploratory screen if the fresh quote receives approval.
Do not scale or promote a memory-specific claim before the static, recurrent, and irrelevant-codebook objections are resolved.

---

Status, 7 Nov 2026: benched by Manas. Project rentals were destroyed and the budget guard was stopped.
The latest planner and value-basis additions remain unvalidated at runtime.
No efficacy result or novelty claim follows from the interrupted completion pass.

## Current correction, 7 Nov 2026

The historical results below remain unchanged; their broad interpretations require the following limits.
The later reward-percent analysis in `../../organism-theory-2026-10/PROPOSAL.md` narrows the moderate-pressure claim to its declared score metric.
The temperature arms change training and evaluation together, so the historical ratio does not identify causal mediation.
The mortality experiment measures transfer to the normal game and does not isolate stakes.
The lifespan yokes failed to match their intended lifespans.
Mean normalized curiosity does not establish a constant bonus or explain its causal effect.
World-model discrimination against action negatives is not literal cell accuracy.
The historical full agent uses additional counterfactual simulator access, including during evaluation.
Its planning rollout omits essential transition semantics; failure does not establish that planning itself is ineffective.
The raw run arrays and weights were unavailable locally during this repair; no old result was recomputed.

`BUILD_v6.md` section 9 owns the current repairs and next discriminating experiments.
`../../organism-theory-2026-10/PROVENANCE.md` owns the updated novelty assessment.
Code and planted-case checks must not be presented as training gains or a confirmed new mechanism.

Results of the build stages in SPEC_v3.md §10, newest stage last. Each number names the file that holds it. Result files live on the box under `~/organism/results/` and on S3 under `s3://pythia-fork-experiments-<aws-account-id>/organism-crafter/results/`. Code: `research/organism-crafter/`.

## Stage 0: environment, wrappers, unit tests (27 Sep 2026)

**Status: passed.** 13 of 13 tests in `tests/test_stage0.py` passed on the L40S in 235 s.

### Results

| Test | Result | File |
|---|---|---|
| Metrics match the Crafter reference | Our score equals `danijar/crafter` `analysis/common.py` to a relative tolerance of 1e-12 on the stored runs. PPO: 4.57 ± 0.25 over 15 seeds (published 4.6 ± 0.3). Human: 50.53 ± 6.79 over 5 seeds (published 50.5 ± 6.8) | stage0/metrics_reference.json |
| Achievement events are exact | 0 mismatches in position, health, achievements and standard reward over 37,077 compared steps (256 environments × 300 steps, random policy). 458 repeat events detected. Collect-wood events 159 = wood increments 159 | stage0/events_exact.json |
| Native drain and pressure | At pressure 1.0, measured drain per step: food 0.0379 (expected 1/26 = 0.0385, ratio 0.99), drink 0.0472 (ratio 0.99), energy 0.0317 (ratio 0.98). Ratios at 0.5×: 1.02, 1.03, 1.07. Ratios at 2.0×: 0.97, 0.97, 0.96. n = 58 environments per cell, NOOP policy | stage0/native_drain.json |
| Accumulators bounded | Under NOOP and random policies for 1,000 steps with pressure 2.0 and constant costs, every accumulator stays inside (−1, 1) and every body variable inside [0, 9] | test only |
| Death value | Applied on every death and on no timeout; value 0.99 × (−400) = −396 | test only |
| Habituation | First unlock pays 1.0; the sum over 2,000 repeats stays ≤ 1.2 | test only |
| Subsidy | Top-ups only at multiples of 50 steps, strictly decaying, identical under NOOP and random policies | test only |
| Failure integrator | Events 300 steps apart never spike. Four events in a row spike once. Continuous events spike at most once per 100 steps | test only |
| Price | One-unit differences equal the planted value function's differences; forward difference at zero; ζ never decreases | test only |
| Map memory | Lakeshore, unknown cell, two lakes from both sides, 40-cell seam, moved cow, and all 4,096 start–target seam pairs pass (JAX version of checks §E) | test only |
| Path integration | Random walks with blocked moves: the integrated cell equals the true relative cell at every step | test only |
| Write mask | Writes fall as the price rises | test only |

### Findings that change or close parts of SPEC_v3.md

1. **Repeat detection is exact, not heuristic.** Craftax 1.6.1 only ORs into `state.achievements` and never reads it for game dynamics. The wrapper steps a copy of the state with achievements zeroed, so the returned achievements are exactly this step's events. This replaces the heuristic table in SPEC_v3.md §4.4.
2. **Closed *(verify)* items:**
   - The environment names in §3.3 exist in craftax 1.6.1. Observation sizes: Classic-Symbolic 1,345 floats; Classic-Pixels 63 × 63 × 3; full Craftax Symbolic 8,268 floats with 43 actions and 100,000-step episodes.
   - The reference scoring computes the score per seed, then reports the mean and population standard deviation over seeds (`analysis/print_scores.py`).
   - The energy need counts as met while the agent is asleep (`player_energy > 0 or is_sleeping`).
   - Symbolic layout: 1,323 map floats (7 × 9 cells × 21 channels), then inventory (12), body (4), direction (4), light, sleeping. The organism view keeps the map and the last 6 floats, 1,329 in all.
3. **The player always starts at world cell (32, 32)** (50 of 50 seeds). Relative cells are world cells minus 32.
4. **Failure threshold.** With $u_{\text{thresh}} = 3$ and $\tau_{\text{fail}} = 200$, three events in a row reach 2.985. A spike needs four events in a row.
5. **New defaults the spec left open** (sign-off needed):
   - valence threshold for a failure event: −0.1;
   - subsidy per top-up at t = 0: 50 steps × native awake drain, that is 1.92 food and 2.38 drink units.
6. **Environment speed.** A random policy on 4,096 environments ran at 0.25M steps/s. Every step also generates a reset world, as the Craftax auto-reset does.

## Stage 1: baseline, standard track (in progress, 27 Sep 2026)

**Status: done.** Control score 5.89 ± 0.51 (Crafter score, 10 fresh seeds), reward 25.2 ± 0.7%.

Agent: MLP encoder (1,345 → 256 → 256), GRU 256, policy and value heads; PPO, 48 environments × 96 steps, 4 epochs, 8 minibatches, lr 3e-4 annealed, γ 0.99, GAE λ 0.8, entropy 0.01 (`organism/train/ppo.py`).

| Run | Crafter score | Reward % | n | Cost | File |
|---|---|---|---|---|---|
| Default config | 5.62 ± 0.47 | 24.8 ± 0.3 | 3 seeds | 33 GPU-seconds per seed per 1M steps; 62 s compile | stage1/default/summary.json |
| Default config, repeat with body logging | 5.99 ± 0.68 | 25.3 ± 0.9 | 3 seeds (same seed keys) | | stage1/default_bodylog/summary.json |
| **Final control**: best sweep config (= default) | **5.89 ± 0.51** | **25.2 ± 0.7** | 10 seeds (seed0 0), deterministic | 50.6 GPU-seconds per seed per 1M steps (GPU shared with 2 other jobs) | stage1/final/summary.json |

- Mean training episode length is 153 steps. At 1M steps the agent still dies early.
- **The two runs with the same seed keys differ (5.62 vs 5.99).** GPU runs were not bitwise reproducible. With `XLA_FLAGS=--xla_gpu_deterministic_ops=true`, two Line A runs gave identical results, so every run from Stage 2A on uses that flag.
- **λ_ref = 17.3.** Under the Stage 1 default policy, the median total body deficit is 5 units. The myopic-prior price at that deficit is (2 × 5 + 4) / 81 / 0.01 = 17.3. Of all logged steps, 13% have a full body.
- Tuning sweep: 36 configs (lr × entropy × GAE λ × batch shape), 4 tuning seeds each (seed0 = 1000), `organism/train/sweep.py`, table in stage1/sweep/table.json. Best: the default (6.35 ± 0.10); second 5.46. Mean score by learning rate over the other factors: 1e-4 3.52, 3e-4 5.10, 1e-3 4.18. Entropy 0.01 and GAE λ 0.8 were best on average; batch shape mattered little (4.32 vs 4.22).
- Per-seed final scores range from 4.88 to 6.84. Mean training episode length is 151 steps.
- These are symbolic-observation scores on Craftax-Classic. The published Crafter baselines (PPO 4.6, DreamerV3 14.5) use pixels, so they are not a like-for-like comparison.

## Stage 2A: cheapest H1 check and σ pilot (27 Sep 2026)

**Status: done.** Line A trainer `organism/train/ppo_organism.py`, organism track: view without inventory and body; body into the heads; V_loc (γ 0.99) and V_glob (γ 0.997); return normalization per stream; price sets exploration temperature. λ_ref 17.28. 10 seeds per cell, deterministic GPU ops. Evaluation: every 125k steps, one episode per evaluation environment (128), capped at 1,000 steps, under 0.5× and 2.0× pressure. H1 metric = mean evaluation score over the 8 checkpoints. File: stage2a/analysis.json.

| Training pressure | ω | Eval at 0.5× | Eval at 2.0× | Training score | Lifespan |
|---|---|---|---|---|---|
| 0.5× | fixed | 3.13 ± 0.16 | 2.60 ± 0.10 | 3.09 | 197 |
| 0.5× | ω(λ) | 2.82 ± 0.19 | 2.34 ± 0.17 | 2.79 | 190 |
| 2.0× | fixed | 3.74 ± 0.23 | 3.22 ± 0.21 | 3.23 | 150 |
| 2.0× | ω(λ) | 3.42 ± 0.18 | 2.95 ± 0.16 | 2.95 | 149 |

Mean ± SD over 10 seeds.

1. **Training at 2.0× beat training at 0.5× in both evaluation columns.** With ω fixed: +0.61 at eval 0.5× (Welch t −6.87, p 4.3e-6) and +0.62 at eval 2.0× (t −8.38, p 1.5e-6).
2. **No home advantage in this pair.** The 2.0×-trained arm wins even under 0.5× evaluation.
3. **The payment schedule does not produce the effect.** ω(λ) lowers every cell by about 0.3, but the pressure effect is the same with ω fixed (−0.61) and ω(λ) (−0.60).
4. **σ pilot.** Pooled SD of the H1 metric is 0.199 (eval 0.5×) and 0.165 (eval 2.0×), df 18. Using the upper 95% bound of σ, seeds per arm are 22 and 15 for δ = 0.25, and 6 and 5 for δ = 0.5.
5. **The learned price never switched on.** Price signal-to-noise (mean one-unit value difference over the value error) rose from 0.004 to 0.24 over 1M steps, with a maximum of 0.37 across seeds. The ζ ramp starts at 1. So ζ stayed 0 in every seed, and the price in Line A was the myopic drive-gradient prior. This is a failure of the learned-price mechanism at 1M steps, not a tuning detail. Open decision for Manas: keep the gate, change the SNR definition (the λ-return RMSE includes irreducible return noise), or give the value head more training.

Open channels, not yet controlled (Stage 2B part 1, running):
- **Lifespan.** 2.0× lives are shorter (150 vs 197 steps), which means more resets and more early-game practice. Test: yoked-lifespan arms.
- **Temperature.** At higher pressure the price is higher, so the temperature is lower and the policy greedier. Test: the same fixed temperature (τ = 0.5) in both arms.
- **Shape.** Two levels cannot show an inverted U. Test: the six-level sweep in 2B.
- **Absolute level.** Organism-track training scores (2.8 to 3.2) are below the standard-track baseline (5.6 to 6.0). The two tracks differ in observation and reward, so the numbers are not a like-for-like comparison.

## Stage 2B part 1: controls for the 2A pressure effect (27 Sep 2026)

Same trainer and evaluation as 2A (ω fixed, 10 seeds per arm, deterministic). Files: stage2b/*/summary.json.

| Arm | Eval at 0.5× | Eval at 2.0× | Lifespan |
|---|---|---|---|
| 0.5× (rerun with lifespan logs) | 3.13 ± 0.16 | 2.60 ± 0.10 | 197 |
| 1.0× (native) | 3.32 ± 0.17 | 2.83 ± 0.15 | 176 |
| 2.0× (rerun with lifespan logs) | 3.74 ± 0.23 | 3.22 ± 0.21 | 150 |
| 0.5×, fixed temperature τ = 0.5 | 3.15 ± 0.23 | 2.70 ± 0.21 | 193 |
| 2.0×, fixed temperature τ = 0.5 | 3.78 ± 0.22 | 3.28 ± 0.20 | 150 |

1. **The reruns reproduced 2A exactly** (deterministic GPU ops, across code changes).
2. **Temperature does not explain the pressure effect.** With one fixed temperature in both arms, 2.0× minus 0.5× is +0.625 (t 6.23, p 7.3e-6) at eval 0.5× and +0.573 (p 6.5e-6) at eval 2.0×. With price-set temperature the numbers were +0.610 and +0.618.
3. **The curve rises monotonically over 0.5× → 1.0× → 2.0×.** 1.0× minus 0.5×: +0.19 (p 0.016) and +0.23 (p 0.0012). 2.0× minus 1.0×: +0.42 (p 0.0003) and +0.39 (p 0.0002). The spec's six levels stop at 2.0×. If the inverted U peaks above 2.0×, those levels would show only the rising arm, so the sweep needs levels above 2.0×.
4. **Yoked-lifespan arms, first attempt: invalid.** The trainer treated a yoked cut as termination with zero future value. With a negative survival reward, the cut then reads as a reward and biases learning. Both yoked arms scored below every pressure arm (2.69 and 2.70 at eval 0.5×). Fix: GAE now bootstraps a truncated step from its own value; only death ends the value. This changes nothing in arms without cuts, because training episodes never reach the 10,000-step limit. Corrected reruns: stage2b/yoked1.0_from{0.5,2.0}_v2 (running).
5. **Pinned ζ = 0 in Line A** (`learned_price=False`), as decided on 27 Sep. Every Line A arm so far already had ζ = 0.

## Diagnostic: cause of death (27 Sep 2026)

Scripted policies, organism wrapper, 256 environments × 1,500 steps each. File: diag/death_causes_scripted.json. Cause labels come from the game's damage rules: lava sets health to 0; a zombie hit costs 2 health (7 while asleep); an arrow costs 2; unmet needs cost 1 health about every 16 steps.

| Policy | Pressure | Deaths | Median lifespan | Creature attack | Needs at zero | Lava | Asleep at death |
|---|---|---|---|---|---|---|---|
| Random | 1.0× | 2,628 | 125 | 97% | 2% | 1% | 46% |
| Stand still | 1.0× | 2,302 | 151 | 92% | 7% | 0% | 0% |
| Random | 2.0× | 2,674 | 129 | 93% | 6% | 1% | 50% |
| Stand still | 2.0× | 2,501 | 145 | 84% | 16% | 0% | 0% |

- Night starts at step 148: light falls below 0.5 from step 148 to step 272 of each 300-step day, and zombie spawning rises in darkness.
- At native pressure, food runs out at step 234 and drink at about step 189. After that, the needs mechanism needs about 144 more steps to kill. Most agents are dead before that.
- Implication for H1 and H3: if trained agents show the same pattern, pressure acts mainly through the per-step reward (−D), not through death by starvation. The H3 no-death control then carries more weight. Trained-agent causes: diag/deaths/ (running).

## Diagnostic: learned-price gate over 5M steps (27 Sep 2026)

One 2A cell (2.0×, ω fixed) for 5M steps, 5 seeds, learned price allowed to switch on. File: diag/snr_5M_p2.0/logs.npz. Values are means over seeds and the 20 updates before each point. The learning rate anneals to zero over the 5M steps.

| Steps | Price SNR | Value RMSE (raw) | Mean one-unit value difference (raw) | ζ |
|---|---|---|---|---|
| 0.25M | 0.31 | 14.1 | 4.25 | 0 |
| 1.0M | 0.34 | 10.1 | 3.42 | 0 |
| 2.0M | 0.47 | 8.5 | 4.00 | 0 |
| 3.0M | 0.52 | 8.1 | 4.20 | 0 |
| 4.0M | 0.59 | 7.6 | 4.49 | 0 |
| 5.0M | 0.63 | 7.6 | 4.73 | 0 |

- **The gate never opened.** The highest SNR in any seed or update was 0.77, and ζ stayed 0 in all 5 seeds.
- **Why:** the value error fell from 14.1 to 7.6 and was flat over the last 1M steps. The price signal grew only from 3.4 to 4.7. Reaching SNR 1 would need the error to fall to about 4.7, or the signal to rise to about 7.6.
- **Caveat:** the flat error over the last 1M steps can come either from a noise floor (return noise in the λ-return targets) or from the annealed learning rate. This run cannot separate the two.
- **Recommendation for Line B:** replace the gate's denominator with disagreement across an ensemble of value heads, which measures the value function's own uncertainty without the return noise. Line A keeps the drive-based price (ζ pinned at 0).

## Stage 3a: world-model core, standard track (27–28 Sep 2026)

`organism/train/ppo_wm.py` and `organism/models/world_model.py`: per-cell CNN, one transformer block (dim 256, 4 heads) looped K = 4 times in an encode pass (with a_{t−1}) and a prediction pass (with a_t), GRU prefrontal state, PPO + world-model losses (cross-entropy over the 17-class codebook, mob, body, achievement), deep supervision, perception frozen at 200k. No imagination or planning. 3 seeds, Stage 1 hyperparameters. File: stage3a/wm_k4/summary.json.

| Measure | Result | Baseline |
|---|---|---|
| Crafter score | 5.94 ± 0.27 (3 seeds) | Stage 1 control 5.89 ± 0.51 (10 seeds) |
| 1-step cell accuracy, all cells | 0.975–0.980 | copy baseline 0.924–0.926 |
| 1-step accuracy, changed cells (7.4% of cells) | 0.765–0.797 | copy baseline 0 |
| 8-step open-loop accuracy, all cells | 0.860–0.868 | copy baseline 0.762–0.766 |
| 8-step accuracy, changed cells (23.5% of cells) | 0.581–0.615 | copy baseline 0 |
| Cost | 7,380 s wall for 3 seeds with 3–4 other jobs on the GPU, about 2,460 s per seed per 1M steps | Stage 1: 51 s per seed per 1M steps (shared) |

- The world model beats the copy baseline at 1 and 8 steps, and it gets 58–80% of the cells that change.
- **Score: no gain over the control at matched steps.** Without imagination or planning, the world-model core alone does not raise the score.
- **Cost is about 48× the control per seed per 1M steps**, measured on a shared GPU. This is the number to price Stage 5 from.
- Per SPEC_v5 §9.3 the v5 world model keeps this two-pass design (encode with a_{t−1}, predict with a_t).

## SPEC_v5 build (overnight 27–28 Sep 2026)

### What was built (code: research/organism-crafter/)

| Component | File | SPEC_v5 | Tests |
|---|---|---|---|
| v5 wrapper: 5-component body with safety, exposure-scaled threat field, exact damage attribution (zombie, arrow, needs, lava), damage context, death context, predation pressure on creature damage, need pressure incl. energy, action costs, dense/sparse × death/no-death, development clocks, path integration from the view shift, cause of death | organism/envs/organism_v5.py | 1.3, 2, 3, 5, 8.1, 13, 16.3 | tests/test_v5.py: 9 of 9 pass |
| Line A v5 trainer (model-free PPO + GRU organism, 5-D prior price, temperature, two value heads, return normalization, truncation bootstrap, cross-evaluation, yoking) | organism/train/ppo_v5.py | 4, 5, 16.2, 17.2–17.5 | smoke run |
| Block and creature memory (slots keyed by world cell, priced writes, eviction, nearest reads, five queries) | organism/models/slot_memory.py | 8.3–8.7 | tests/test_lineB.py: 4 of 4 pass |
| Organism network: perception CNN, priority map, 73-token looped block, encode and prediction passes, prefrontal gated GRU, heads, place code | organism/models/organism_net.py | 7, 8.2, 9 | smoke run |
| Organism agent: surprise and curiosity from masked per-cell InfoNCE, arousal meta-parameters, halting, learned price gate, memory writes, deep supervision, priority target, halting regression, loop closure, per-sample weights; planning (chains, depth bandit, plan buffer, replanning, distillation) behind a flag | organism/train/organism_agent.py | 4–10 | smoke runs (planning off and forced on) |
| H1 analysis with Simonsohn's two-lines test (Robin Hood breakpoint, checked against the published text) | scripts/analyze_v5_lineA.py | 17.7–17.8 | planted curves: true inverted U detected 200/200; false detections 0–1/200 for monotone, flat, saturating |
| Behavioral diagnostics (defensive modes by imminence stage, anticipatory shelter, night exposure, switch distance vs body, attention enrichment, path integration) | scripts/diag_agent.py | 11, 16.4, H9, H10, H13 | smoke runs, trained and random-init |

### Implementation choices where the spec leaves room
1. **Price inside the network.** The value heads read the prefrontal summary and the body vector. The learned price is the one-unit difference of the heads with the summary fixed; the body token is not re-run. The priority map and arousal read the prior price, because the learned price needs the encode pass first.
2. **Contrastive targets.** Symbolic cells are stored as compact codes (block × 5 + creature). Negatives are the other-action next views, deduplicated and masked per cell where content equals the positive, plus 8 in-batch negatives per cell with different content.
3. **Surprise at acting time.** The organism scores its previous prediction against the current view and the other-action views stored from the previous step.
4. **Emotion off.** Arousal is fixed at 0.3 and valence is not used; the spec's "run average" needs a two-run protocol.
5. **Planning.** Chain value uses acc_k ≈ acc_1^k, because only one-step accuracy is tracked. The depth bandit uses 4 bins of λ/λ_ref (edges 0.5, 1, 2). Planned steps are excluded from PPO and distilled into the policy.
6. **Default costs.** c_move = 0.25/31, c_att = c_place = 0.5/31 energy units per action. c_loop = 0.002, c_think = 0.001, c_write = 0.0005, c_slot = 0.002 along ν̄. At init these give about 2.2–2.8 memory writes per step.
7. **λ_ref = 18.5 for all v5 runs.** That is the four-component 17.3 plus 1.2 for a full safety component. The Line A pilot measured a median prior λ of 21 in early training.

### Test caught before any result: H13 as written measures cell counts
With uniform attention, summed attention on hostile cells correlates r = 0.21 with (1 − safety), only because more hostile cells raise both. Fix: attention enrichment (attention per target cell relative to uniform). With enrichment, a random-init organism still shows r = −0.46 for threat and a partial r = 0.17 for water, because the priority map reads the threat field and the body directly. H13 is therefore reported as trained seeds vs random-init seeds, per seed, with partial correlations controlling for cell counts, own-cell threat and darkness.

### Incidents
- Box 2 lost about 8 minutes: the full-organism arm was restarted so it saves parameters.
- The v3 yoked reruns never started. Their wait loop checked `tmux has-session -t s2b1`, and tmux matched that name as a prefix of the waiting session `s2b1b`. They were started directly at 19:18.

## Stage 2B part 1, completed: yoked-lifespan controls, corrected (v3 wrapper, 27 Sep 19:47 UTC)

Native pressure (1.0×) with training lives cut at lifespans drawn from the pressure arm's lifespans in the same 25k-step window. Truncations bootstrap from the last value. 10 seeds per arm, deterministic. Files: stage2b/yoked1.0_from{0.5,2.0}_v2/summary.json.

| Comparison | Eval 0.5× | Eval 2.0× |
|---|---|---|
| 2.0× (life 150) vs yoked to 2.0× (life 119) | 3.74 vs 2.99, +0.75, p 4.8e-7 | 3.22 vs 2.48, +0.74, p 1.7e-7 |
| 0.5× (life 197) vs yoked to 0.5× (life 131) | 3.13 vs 2.93, +0.20, p 0.091 | 2.60 vs 2.47, +0.13, p 0.068 |
| 1.0× (life 176) vs yoked to 2.0× (life 119) | 3.32 vs 2.99, +0.33, p 9.7e-5 | 2.83 vs 2.48, +0.35, p 1.9e-5 |
| 1.0× (life 176) vs yoked to 0.5× (life 131) | 3.32 vs 2.93, +0.39, p 0.0032 | 2.83 vs 2.47, +0.36, p 0.00016 |

- **The yoke did not match lifespans.** Realized yoked lifespans (119, 131) are shorter than the targets (150, 197), because a yoked agent can also die before its cut. The control therefore gives shorter lives than intended.
- **Shorter lives hurt learning in this setting.** Both yoked arms score below the native 1.0× arm, which lives longer (176), with p ≤ 0.0032.
- **So lifespan cannot explain the pressure effect.** The 2.0× arm lives shorter than 1.0× (150 vs 176) yet scores higher (3.74 vs 3.32). If shortening lives were the channel, 2.0× should score lower, not higher.
- Combined with the fixed-temperature control and the ω control, the three alternative channels tested (payment schedule, temperature, lifespan) do not explain the 2A pressure effect.

## Line B, first results: the organism agent does not yet learn to act (28 Sep, 20:35 UTC)

Size S (d 64, 2 loops, 256 memory slots), m_need 1, 5 seeds per arm, evaluated at (1, 1) every 125k steps. Control: Line A v5 at m_need 1 (model-free PPO + GRU on the same organism track, 10 seeds). Files: v5/lineB/*/summary.json, v5/lineA/h1_m1/summary.json.

| Arm | Eval score at the 8 checkpoints (mean over seeds) | AUC (1, 1) | Training score | Lifespan |
|---|---|---|---|---|
| Model-free control (Line A) | 2.38, 3.13, 3.43, 3.92, 4.30, 4.20, 4.34, 4.63 | 3.79 | 3.85 | 176 |
| Organism, full | 2.53, 2.52, 2.46, 2.64, 2.33, 2.33, 2.25, 2.71 | 2.47 | 2.73 | 159 |
| Organism, no world-model losses | 2.89, 2.33, 2.45, 2.64, 2.98, 3.54, 3.37, 3.32 | 2.94 | 3.10 | 168 |

- **The full organism's policy does not improve over 1M steps.** Its evaluation curve is flat (2.53 → 2.71) while the control climbs from 2.38 to 4.63.
- **Its world model does learn.** One-step accuracy on informative cells reaches 0.84 by 100k steps, and prediction loss falls from 1.61 to 0.28.
- **Removing the world-model losses helps** (AUC 2.47 → 2.94; late checkpoints 3.3–3.5), but not up to the control.
- **PPO steps are tiny.** In the no-world-model arm the approximate KL per update is 0.0016, the clip fraction 1.5%, and the entropy 1.57 nats. The leading explanation is that one shared network is clipped by one global gradient norm, so the auxiliary gradients shrink the policy's steps. Diagnostic arms now running: split gradient clipping (RL and auxiliary clipped separately); light world-model loss (c_WM 0.1); size M; size M with the light loss.
- **The removal ablations of memory, priority map, path integration, emotion, halting and curiosity were stopped.** Removing parts from an agent that does not learn to act would not show what each part contributes. They restart once a base organism learns.

## SPEC_v5 Line A results (complete, 28 Sep 22:30 UTC)

Model-free PPO + GRU organism on the v5 wrapper, 10 seeds per cell, deterministic GPU ops, λ_ref 18.5, ω fixed. H1 metric = mean Crafter score over 8 evaluation checkpoints (64 fresh lives each, capped at 500 steps). Files: v5/lineA/*/summary.json and v5/lineA/analysis.json (`scripts/analyze_v5_lineA.py`).

### H1: pressure surface (need pressure, m_pred 1), 9 × 9 cross-evaluation (mean over 10 seeds)

| train \ eval | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 3.64 | 3.65 | 3.51 | 3.43 | 3.19 | 3.09 | 2.84 | 2.81 | 2.64 |
| 0.5 | 3.63 | 3.60 | 3.61 | 3.52 | 3.36 | 3.23 | 3.04 | 2.92 | 2.77 |
| 0.75 | 3.71 | 3.71 | 3.70 | 3.62 | 3.39 | 3.31 | 3.06 | 3.05 | 2.86 |
| 1 | 3.86 | 3.93 | 3.87 | 3.79 | 3.62 | 3.43 | 3.24 | 3.13 | 2.98 |
| 1.5 | 4.05 | 4.14 | 3.98 | 4.04 | 3.85 | 3.64 | 3.45 | 3.41 | 3.16 |
| 2 | 3.88 | 3.90 | 3.85 | 3.83 | 3.63 | 3.60 | 3.38 | 3.21 | 3.07 |
| 3 | 3.91 | 4.00 | 3.89 | 3.93 | 3.82 | 3.78 | 3.60 | 3.48 | 3.37 |
| 4 | 3.83 | 3.91 | 3.93 | 4.01 | 3.85 | 3.68 | 3.55 | 3.55 | 3.39 |
| 6 | 4.02 | 3.93 | 3.92 | 3.86 | 3.84 | 3.79 | 3.67 | 3.64 | 3.45 |

- **H1 is not supported.** The two-lines test finds the rising line in every column (one-sided p from 0.054 to 6e-14; significant in 8 of 9). The falling line is absent in all 9 (slope2 between −0.028 and +0.061, all p ≥ 0.14). The curve rises from 0.25× to about 1.5× and then plateaus up to 6×. There is no inverted U in the range 0.25× to 6×.
- **The peak partly follows the evaluation condition.** Regressing the breakpoint on evaluation pressure gives slope 0.52 (95% CI 0.21 to 0.82). The CI excludes 0, so home advantage is not ruled out. Breakpoints on a plateau are imprecise, which weakens this reading.
- **The best training pressure is 1.5×** in most columns (4.04 at eval 1.0×, against 3.79 for native 1.0×). **Superseded: the 1.5× advantage does not replicate on 20 new seeds; 6× does (see the replication below).**

### H3: density × stakes (m_need 1, evaluated at 1.0×)

| | Death possible | Death impossible (health floor) |
|---|---|---|
| Dense (r_loc = −D) | 3.79 ± 0.26 | 2.17 ± 0.21 |
| Sparse (r_loc = 0) | 3.28 ± 0.27 | 2.18 ± 0.14 |

- **Stakes effect, sparse row: +1.10** (one-sided Welch p 1.3e-8). In the dense row it is +1.62 (p 2e-11). H3 as specified is supported.
- **Density helps only when death is possible:** +0.51 with death, +0.00 without.
- **Confound:** the no-death arms are evaluated in the normal game, where death is possible. Part of their deficit is that they never learned to avoid dying, a train-to-test mismatch like the home advantage in H1. A clean stakes test would also evaluate the no-death arms without death.

### H14: damage context and death context (m_need 1)
- **Removing the damage context:** 3.79 → 3.67 (−0.12, p 0.38). No detectable effect.
- **Removing the death context:** 3.79 → 3.93 (+0.14, p 0.22). No detectable effect; the point estimate favours removing it.
- Neither input helps at 1M steps in the model-free organism.

### Yoked lifespans (v5, cut at the 6× and 0.25× arms' lifespans, 50k windows)
- **Yoked to 6×:** realized life 112 against the arm's 132. Mean AUC over the 9 columns: yoked 3.11, the 6× arm 3.79, native 3.54. The pressure effect is not reproduced by lifespan.
- **Yoked to 0.25×:** life 138 against 205. Yoked 3.18, the 0.25× arm 3.20, native 3.54.
- As in Stage 2B, the yoke gives shorter lives than its target, and shorter lives lower learning speed.

### Line A+: memory and position on the learning backbone (m_need 1, evaluated at 1.0×, 10 seeds)

| Arm | AUC (1, 1) | Eval at the 8 checkpoints |
|---|---|---|
| Line A control | 3.79 ± 0.26 | 2.38 … 4.63 |
| + path-integrated position | 3.80 ± 0.25 | 2.61, 2.78, 3.34, 3.75, 4.11, 4.84, 4.54, 4.42 |
| + block and creature memory + position | 3.93 ± 0.29 | 2.47, 2.90, 3.43, 3.98, 4.24, 4.79, 4.57, 5.10 |

- **Memory gives +0.14 AUC** (t about 1.2, not significant at n = 10 per arm) and +0.47 at the final checkpoint (5.10 against 4.63). **Superseded: this does not replicate on 20 new seeds (next section).**
- Position alone gives no gain (+0.01).
- Memory here uses a fixed write rule: the 4 nearest cells holding water, ripe plant, table, stone or a creature. SPEC_v5's learned gate and priority map are not used on this backbone.

## Line B behaviour diagnostics: full organism, trained against random init (28 Sep, 22:45 UTC)

`scripts/diag_agent.py` on v5/lineB/full, 5 seeds × 96,000 steps each (480,000 steps), same rollout keys for the trained and the random-init weights. Files: v5/lineB/full/diagnostics.json and diagnostics_init.json. The random-init run is the baseline for every number below.

| Measure | Trained | Random init | Prediction |
|---|---|---|---|
| Post stage (threat in view, not adjacent): flee + freeze | 0.81 | 0.83 | H9: flee or freeze |
| Circa stage (adjacent or hit): fight + flee | 0.088 | 0.077 | H9: fight or flee |
| Circa stage: freeze | 0.69 | 0.70 | |
| Anticipatory shelter, pre stage, night | 0.0062 | 0.062 | H9: night > day |
| Anticipatory shelter, pre stage, day | 0.000 | 0.000 | |
| Night exposure (NE) | 0.167 | 0.185 | |
| Slope of NE on food level | +0.21 (p 5e-187) | +0.027 (p 0.037) | H10: negative |
| Switch distance on food, coefficient | −0.093 (one-sided p 0.93) | +0.038 | H10: positive |
| Switch distance on drink, coefficient | −0.100 (p 0.97) | +0.002 | H10: positive |
| Switch distance on health, coefficient | +0.22 (p 0.003) | +0.145 (p 0.09) | H10: positive |
| Attention per threat cell, relative to uniform | 2.69 | 1.02 | |
| Attention per water cell, relative to uniform | 1.04 | 0.99 | |
| H13 threat attention vs 1 − safety, r | −0.33 [−0.34, −0.31] | −0.07 | H13: positive |
| H13 water attention vs thirst, r | −0.043 [−0.067, −0.019] | −0.025 | H13: positive |
| Partial r, threat (controls: hostile count, own threat field, darkness) | −0.18; negative in 5 of 5 seeds | −0.04; 2 of 5 | |
| Partial r, water (control: water-cell count) | −0.26; negative in 5 of 5 seeds | −0.02; 3 of 5 | |
| Attention entropy (uniform = ln 63 = 4.14) | 3.78 | 4.14 | |
| Deaths from zombies | 87% of 2,823 | 94% of 3,249 | |

- **H9 is not supported.** The trained mode distribution matches the random-init distribution in every stage. Freeze dominates both because 13 of the 17 actions do not move the agent (only the 4 move actions do). The classifier's freeze mode therefore measures the action base rate, not a defensive response.
- **Anticipatory shelter falls below chance after training.** The shelter mode counts the place-stone action at night. A uniform policy presses it 1 time in 17 (0.059); the random-init weights press it at 0.062. The trained organism presses it 10 times less often.
- **H10 is not supported for food and drink.** Both coefficients are negative. Health has the predicted sign (+0.22, p 0.003), but the random-init weights give +0.145 (p 0.09), so part of it comes from the environment, not the policy.
- **NE rises with food level (+0.21), against the prediction.** Fed organisms move more at night than hungry ones.
- **H13 is not supported, and both correlations have the wrong sign.** Their 95% bootstrap intervals exclude 0 on the negative side. The partial correlations are negative in all 5 seeds. At random init they scatter around 0.
- **The priority map does learn where threats are.** Trained attention on a hostile cell is 2.69 times the uniform share, against 1.02 at random init. It does not raise that attention when safety falls, which H13 requires.
- **The H9 logistic-versus-linear test is not computed.** `diag_agent.py` does not fit P(mode ≠ ignore | distance). With the mode distribution at the random-init level, the fit would not change the verdict.
- These diagnostics describe an organism whose evaluation score does not improve over training (section above). Behavioural hypotheses need an organism that learns to act before they are a fair test.

### Line A+ memory, replication on 20 new seeds (28 Sep, 23:05 UTC)

Seeds 10–29, same configuration, AUC at (1, 1). One-sided Welch tests, memory > control. Script: `scripts/analyze_aplus_seeds.py`; file: v5/lineAplus/seeds_analysis.json.

| Seeds | Control | Memory + position | Difference | One-sided p |
|---|---|---|---|---|
| 0–9 (original) | 3.791 ± 0.262 (n 10) | 3.933 ± 0.288 (n 10) | +0.142 | 0.13 |
| 10–29 (replication) | 3.792 ± 0.280 (n 20) | 3.782 ± 0.342 (n 20) | −0.010 | 0.54 |
| 0–29 (pooled) | 3.791 ± 0.270 (n 30) | 3.832 ± 0.328 (n 30) | +0.041 | 0.30 |
| Final checkpoint, 0–29 | 4.679 ± 0.715 | 4.683 ± 0.682 | +0.004 | 0.49 |

- **The memory gain does not replicate.** On the 20 new seeds, memory scores 0.010 below the control. The original +0.14 was seed noise.
- **The control is stable across seed sets.** It scores 3.791 on seeds 0–9 and 3.792 on seeds 10–29.
- The rule-based memory (4 nearest water, ripe plant, table, stone or creature cells) gives no detectable benefit at 1M steps on this backbone.

### H1 rising line, replication on 20 new seeds (28 Sep, 23:50 UTC)

Seeds 10–29 at need pressure 0.25×, 1.5× and 6× (the control, 1.0×, is lineAplus/ctrl_s10), all evaluated at (1, 1), pooled with the original seeds 0–9. Scripts: `scripts/analyze_pressure_rep.py`; files: v5/lineA_rep/pooled_analysis.json and analysis.json.

| Training pressure | AUC, seeds 0–9 | AUC, seeds 10–29 | Pooled AUC (n 30) | Pooled vs 1.0× | Welch p (two-sided) | Evaluation lifespan |
|---|---|---|---|---|---|---|
| 0.25× | 3.430 | 3.282 | 3.331 ± 0.287 | −0.460 | 3e-8 | 197 |
| 1.0× | 3.791 | 3.792 | 3.791 ± 0.270 | | | 184 |
| 1.5× | 4.037 | 3.800 | 3.879 ± 0.296 | +0.088 | 0.24 | 173 |
| 6× | 3.862 | 4.128 | 4.039 ± 0.386 | +0.248 | 0.006 | 154 |

- **Low pressure slows learning, and this replicates.** 0.25× scores 0.51 below 1.0× on the new seeds (p 7.5e-7) and 0.46 below it when pooled.
- **The 1.5× peak does not replicate.** On the new seeds 1.5× ties 1.0× (+0.008, p 0.92). The original +0.25 at 1.5× was seed noise.
- **6× beats 1.0×.** The pooled difference is +0.248 (p 0.006). On the new seeds it is +0.34 (p 0.0036), and 6× also beats 1.5× (+0.33, p 0.0035).
- **The seed sets disagree on the size of the 6× gain.** It is +0.07 on seeds 0–9 and +0.34 on seeds 10–29.
- **The 6× gain comes from rarer achievements.** Against 1.0× it raises make wood sword (11.0% → 15.6%), make wood pickaxe (11.2% → 14.1%), place table (58.8% → 61.7%) and defeat zombie (3.1% → 5.2%). It lowers collect sapling (92.6% → 83.9%) and place plant (86.4% → 77.7%). The geometric-mean score weights the rare gains more than the common losses.
- **6× organisms live shorter at evaluation** (154 against 184 steps) and still score higher.
- **For H1:** across 0.25× to 6×, learning speed rises with need pressure and does not fall. This agrees with the original two-lines result (rising line present, falling line absent) and adds that the rise continues to 6× on these seeds.

### H1 on the extended pressure range, 12× and 24× added (28 Sep, 00:40 UTC)

Seeds 10–29, evaluated at (1, 1). Script: `scripts/analyze_pressure_ext.py` (same two-lines code as `analyze_v5_lineA.py`); file: v5/lineA_rep/h1_extended.json.

| Training pressure | 0.25× | 1.0× | 1.5× | 6× | 12× | 24× |
|---|---|---|---|---|---|---|
| AUC (n 20 each) | 3.282 ± 0.266 | 3.792 ± 0.280 | 3.800 ± 0.253 | 4.128 ± 0.391 | 3.906 ± 0.233 | 3.626 ± 0.293 |

- **The two-lines test finds an inverted U with its breakpoint at 6×.** With x = m_need: rising slope +0.436 (one-sided p 2e-8), falling slope −0.027 per unit (p 2e-7). With x = log2 m_need: +0.215 (p 2e-9) and −0.251 (p 1e-7).
- **12× and 24× are below 6×:** −0.222 (p 0.037) and −0.502 (p 5e-5). 24× is 0.166 below 1.0× (p 0.07).
- **This is a postdiction.** The levels 12× and 24× were chosen after the rise to 6× was seen on these seeds. SPEC_v5's grid stopped at 6×, where no falling side exists.
- **Scope:** one evaluation column, (1, 1). The 9 × 9 cross-evaluation in the spec was not rerun at 12× and 24×.

**Confirmatory test, declared before the runs (00:40 UTC, box clock).** Fresh seeds 30–49, training pressure 1×, 6× and 24×, evaluated at (1, 1). Prediction: AUC(6×) > AUC(1×) and AUC(6×) > AUC(24×), each by one-sided Welch test at p < 0.05. Both must hold for the inverted U to count as confirmed. Output: v5/lineA_conf/.

### H4 development and the predation axis (m_need 1, seeds 0–9; 28 Sep, 00:50 UTC)

Control: v5/lineA/h1_m1 (no development, m_pred 1), 3.791 ± 0.262 (n 10). Script: `scripts/analyze_extras.py`; file: v5/lineA/extras_analysis.json.

- **H4 is not supported on Craftax-Classic.** Development with weaning at T_wean 50k scores 3.731 ± 0.316 (−0.060, one-sided p 0.68). At T_wean 200k it scores 3.625 ± 0.206 (−0.166, p 0.93). Both point estimates are below the control. H4's second part (full Craftax) was not run.

Predation axis, AUC by training m_pred (rows) and evaluation m_pred (columns), n 10 each:

| Train \ eval | 0.5 | 1 | 2 |
|---|---|---|---|
| 0.5 | 4.747 ± 0.448 | 4.125 ± 0.337 | 3.624 ± 0.342 |
| 1 | not evaluated | 3.791 ± 0.262 | not evaluated |
| 2 | 3.984 ± 0.354 | 3.540 ± 0.288 | 3.263 ± 0.182 |

- **Predation pressure slows learning, which is the opposite direction to need pressure.** At evaluation (1, 1), training at m_pred 0.5 gives +0.335 over m_pred 1 (p 0.024), and m_pred 2 gives −0.251 (p 0.057).
- **There is no home advantage on this axis.** Evaluated at m_pred 2, organisms trained at 0.5 still beat those trained at 2 (+0.361, p 0.011).
- **Caveat:** n = 10 per arm, and the memory result at the same n did not replicate. The m_pred 1 control was not evaluated at m_pred 0.5 or 2.

## Line B: why the organism does not learn to act, decomposed (28 Sep, 00:55 UTC)

Size S unless stated, m_need 1, 5 seeds per arm, AUC at (1, 1). Control: Line A model-free PPO + GRU, 3.79 ± 0.26 (n 10). Files: v5/lineB/*/summary.json; decomposition statistics in v5/lineB/decomposition.json (`scripts/analyze_lineB_2x2.py`).

| Arm | What changes | AUC | Eval curve, first → last | Approx. KL per update | One-step accuracy of the world model |
|---|---|---|---|---|---|
| full | all modules, world-model loss c_WM 1, perception frozen at 200k | 2.47 ± 0.08 | 2.53 → 2.71 (max 2.71) | not logged | 0.84 |
| split | full, RL and auxiliary gradients clipped separately | 2.47 ± 0.05 | 2.34 → 2.66 (max 2.75) | 0.0013 | 0.80 |
| wm01 | full, c_WM 0.1 | 2.57 ± 0.25 | 2.43 → 2.49 (max 2.89) | 0.0014 | 0.80 |
| no_wm | full, c_WM 0 | 2.94 ± 0.24 | 2.89 → 3.32 (max 3.54) | 0.0016 | 0.47 |
| full_M | full, size M (d 128, 4 loops, 1,024 slots) | 2.26 ± 0.11 | 1.82 → 2.57 (max 2.57) | 0.0024 | 0.81 |
| full_M_wm01 | size M, c_WM 0.1 | 2.70 ± 0.16 | 2.18 → 2.93 (max 2.95) | 0.0026 | 0.77 |
| nofreeze | full, no freeze | 2.69 ± 0.14 | 2.50 → 3.16 (max 3.16) | 0.0016 | 0.83 |
| nowm_nofreeze | modules on, c_WM 0, no freeze | 3.09 ± 0.28 | 2.89 → 3.37 (max 3.37) | 0.0020 | 0.50 |
| bare_wm | modules off, c_WM 1, no freeze | 2.79 ± 0.33 | 2.62 → 3.31 (max 3.31) | 0.0023 | 0.83 |
| bare | modules off, c_WM 0, no freeze (transformer + PFC GRU, plain PPO) | 3.32 ± 0.11 | 2.44 → 3.52 (max 4.03) | 0.0025 | 0.42 |

"Modules" = memory, path integration, priority map, emotion, halting and curiosity, with their auxiliary losses.

Two-way ANOVA on the four no-freeze arms (modules × world-model loss, n 5 per cell):

| Term | F (1, 16) | p |
|---|---|---|
| World-model loss | 19.39 | 0.0004 |
| Modules | 2.57 | 0.13 |
| Interaction | 0.32 | 0.58 |

The gap from the control to the full organism, −1.32 (p 6e-9), splits into four parts:

- **The transformer backbone costs 0.47.** Bare scores 3.32 ± 0.11 against the MLP-GRU control's 3.79 (Welch p 0.0003). The backbone does learn: its curve rises from 2.44 to a best checkpoint of 4.03.
- **The world-model loss costs 0.46** (main effect, p 0.0004). It costs 0.52 without modules and 0.40 with them. The world model itself learns: one-step accuracy is 0.83 with the loss and 0.42–0.50 without it.
- **Freezing perception at 200k costs 0.22** (full 2.47 against nofreeze 2.69, p 0.023).
- **The modules cost 0.17, which is not significant** (p 0.13).
- The four parts sum to −1.32 by construction. They are steps along one path: control → bare → nofreeze (the two main effects add exactly in a balanced 2 × 2) → full.

Three explanations tested earlier do not hold:

- **Gradient crowding through the shared clip is not the cause.** Split clipping leaves the full organism at 2.47.
- **Capacity is not the cause.** Size M scores 0.21 below size S (2.26 against 2.47, p 0.009).
- **A lighter world-model loss is only a partial fix.** c_WM 0.1 gives 2.57 at size S and 2.70 at size M.

Running now: the world model in its own transformer block on stop-gradient inputs (`--wm_sep true`, with split clipping). In this configuration no world-model gradient reaches the policy trunk (`tests/test_lineB.py::test_wm_sep_blocks_world_model_gradient_to_trunk`). Arms: wmsep_nofreeze (all modules) and bare_wmsep (sanity check, expected to match bare). Add-one arms on bare (priority map, halting, memory) are also running.

### Line B add-one arms: bare + one module (28 Sep, 01:50 UTC)

Bare = transformer + PFC GRU, plain PPO, no world-model loss, no freeze: 3.317 ± 0.111 (n 5). Each arm adds one module with its own auxiliary loss. Welch tests, two-sided, n 5 per arm.

| Arm | AUC | Difference vs bare | p | Eval curve, first → last (max) |
|---|---|---|---|---|
| + priority map | 3.465 ± 0.311 | +0.148 | 0.36 | 2.26 → 4.13 (4.29) |
| + memory | 3.370 ± 0.312 | +0.054 | 0.73 | 2.58 → 3.87 (3.87) |
| + halting | 3.204 ± 0.220 | −0.113 | 0.35 | 2.30 → 3.95 (4.05) |
| + emotion (arousal meta-parameters) | 3.267 ± 0.320 | −0.050 | 0.76 | 2.50 → 3.83 (3.83) |
| + path integration (place code, loop-closure loss) | 3.270 ± 0.246 | −0.047 | 0.72 | 2.34 → 3.77 (3.93) |

- **No single module changes AUC detectably at n = 5.** The priority map has the largest point estimate (+0.15), and its best checkpoint (4.29) and final checkpoint (4.13) are the highest of any Line B arm so far.
- **Halting uses one loop on 59% of steps** (mean loop index 0.41 of 1), and its point estimate is negative.
- **Emotion and path integration have no detectable effect** (−0.05 each). All five add-one differences lie between −0.11 and +0.15, and none has p < 0.3.

### H1 confirmatory test result (28 Sep, 01:50 UTC)

Fresh seeds 30–49, evaluated at (1, 1). Prediction declared above at 00:40 UTC. Script: `scripts/analyze_h1_confirm.py`; file: v5/lineA_conf/confirmatory.json.

| Training pressure | 1× | 6× | 24× |
|---|---|---|---|
| AUC (n 20 each) | 3.750 ± 0.269 | 4.063 ± 0.303 | 3.762 ± 0.315 |

- **The inverted U is confirmed.** 6× beats 1× by 0.313 (Welch t 3.45, one-sided p 0.0007). 6× beats 24× by 0.300 (t 3.07, p 0.002). Both declared conditions hold.
- **The effect is stable across seed sets.** 6× over 1× is +0.34 on seeds 10–29 and +0.31 on seeds 30–49. 6× over 24× is +0.50 and +0.30.
- **Scope:** one evaluation condition, (1, 1), on the model-free organism (Line A). The spec's full H1 needs every column of a cross-evaluation. That was run only on the 0.25×–6× grid, where the falling side does not appear.

### Line B: world model in its own block, no gradient to the policy trunk (28 Sep, 02:25 UTC)

`--wm_sep true --grad_split true`: the prediction pass runs in a second transformer block on stop-gradient inputs, and RL and auxiliary gradients are clipped separately. No freeze, n 5 per arm. File: v5/lineB/wmsep_analysis.json.

| Arm | AUC | Compared with | Difference | Welch p (two-sided) |
|---|---|---|---|---|
| wmsep_nofreeze (all modules) | 3.053 ± 0.197 | nofreeze, shared world model (2.686) | +0.367 | 0.011 |
| wmsep_nofreeze | | nowm_nofreeze, no world model (3.089) | −0.036 | 0.82 |
| bare_wmsep (no modules) | 3.455 ± 0.385 | bare_wm, shared world model (2.795) | +0.661 | 0.020 |
| bare_wmsep | | bare, no world model (3.317) | +0.138 | 0.48 |

- **Isolating the world model removes its cost.** With the modules on, the isolated world model scores 0.37 above the shared one and matches the no-world-model arm. Without the modules it scores 0.66 above the shared one and matches bare.
- **The isolated world model still learns.** One-step accuracy is 0.73 (all modules) and 0.69 (bare), against 0.83 when shared and 0.42–0.50 with no world-model loss.
- **The world-model cost came from its gradient into the shared trunk,** not from the world model's presence or its compute. The isolation test passes on planted data (`tests/test_lineB.py::test_wm_sep_blocks_world_model_gradient_to_trunk`).
- **bare_wmsep has the best final checkpoint of any Line B arm: 4.40.** Its AUC, 3.455, is still 0.34 below the MLP-GRU control (3.79). The backbone gap remains.
- **With the isolated world model, the modules cost 0.40** (wmsep_nofreeze 3.053 against bare_wmsep 3.455, Welch p 0.083). This is larger than their 0.17 cost in the 2 × 2, but it is not significant at n = 5.

### Is the H1 inverted U an effective learning-rate effect? (28 Sep, check requested by Manas)

- **Approximate KL and clip fraction were not logged for Line A.** `ppo_v5.py` records neither; only the Line B agent does. The direct check cannot be made from existing data.
- **The temperature channel rises steadily with pressure.** Line A samples from softmax(logits/τ) with τ = 1/(1 + λ/λ_ref), so 1/τ multiplies the logits. At the median prior price (`scripts/pressure_temperature.py`, summary.json):

| Training pressure | Median λ | τ | 1/τ | 1/τ relative to 1× |
|---|---|---|---|---|
| 1× (seeds 10–29 and 30–49) | 27 | 0.407 | 2.46 | 1.00 |
| 6× (seeds 10–29 / 30–49) | 56 / 55 | 0.248 / 0.252 | 4.03 / 3.97 | 1.64 / 1.61 |
| 24× (both seed sets) | 68 | 0.214 | 4.68 | 1.90 |

- **So the inverted U has a candidate implementation channel.** The logit multiplier rises monotonically (1.0, 1.6, 1.9) while AUC rises then falls. An inverted U in effective step size would give the same curve. This channel is not ruled out for 6× or 24×.
- **Existing evidence covers only the rising side.** In Stage 2B (v3 wrapper), one fixed temperature (τ 0.5) in both arms kept the whole 0.5× → 2.0× effect (+0.625 against +0.610 with price-set τ, p 7.3e-6). No fixed-τ run exists at 6× or 24×.
- **Reward scale is normalized away by design** (per-stream return normalization and per-minibatch advantage normalization). This was not measured.
- **Decisive test, not run:** log approximate KL and clip fraction in `ppo_v5.py`, rerun 1×, 6× and 24×, and add 6× and 24× arms with τ fixed at the 1× median (0.407).

---

## BUILD_v6 Stage 0: temperature, step size, inventory (4 Oct 2026, 06:51–08:58 UTC)

Line A (model-free PPO + GRU), 20 seeds per arm, seed0 200, 1M steps, evaluated at (1, 1). Predictions were declared in `BUILD_v6.md` §2 before launch. Script: `scripts/analyze_build_s0.py`; file: `v6/s0/analysis.json`. All 18 tests passed before the runs.

| Arm | Pressure | Temperature | AUC | Lifespan | Sleep share | Deaths asleep | Approx. KL | Clip fraction |
|---|---|---|---|---|---|---|---|---|
| a1 | 1× | price-set | 3.723 ± 0.285 | 173 | 0.111 | 4.8% | 0.0114 | 0.143 |
| a2 | 6× | price-set | 3.914 ± 0.360 | 132 | 0.319 | 15.5% | 0.0134 | 0.167 |
| a3 | 24× | price-set | 3.624 ± 0.349 | 121 | 0.420 | 46.2% | 0.0133 | 0.166 |
| a4 | 1× | fixed 0.407 | 4.032 ± 0.262 | 175 | 0.117 | 5.8% | 0.0110 | 0.144 |
| a5 | 6× | fixed 0.407 | 4.081 ± 0.250 | 131 | 0.311 | 14.2% | 0.0121 | 0.158 |
| a6 | 24× | fixed 0.407 | 3.775 ± 0.248 | 121 | 0.421 | 54.2% | 0.0118 | 0.151 |
| a7 | 1× | price-set, + inventory | 3.619 ± 0.197 | 174 | 0.111 | 5.1% | 0.0116 | 0.145 |

- **P0.1 holds: the inverted U replicates a third time.** With price-set temperature, 6× beats 1× by 0.191 (one-sided p 0.035) and beats 24× by 0.290 (p 0.007).
- **P0.2 fails: with temperature fixed, the rising side goes away and the falling side stays.** 6× over 1× is +0.049 (p 0.28). 6× over 24× is +0.306 (p 0.0002). Temperature carries 75% of the rise from 1× to 6× (mediation share 0.746). Too much need pressure hurts whatever the temperature.
- **A fixed temperature beats the price-set temperature at every pressure.** At 1× it scores 0.310 higher (two-sided p 0.001; paired by seed p 0.0003), at 6× 0.167 higher (p 0.10), at 24× 0.151 higher (p 0.12). The mean temperature is almost the same at 1× (0.407 against 0.418), so the cost comes from the temperature moving with the body state. Open check: these arms also differ in the temperature used at evaluation, so part of the gap may come from acting rather than learning. Re-evaluating the saved weights with the other temperature separates the two.
- **P0.3: the update size does not rise steadily with pressure.** Approximate KL per update is 0.0114, 0.0134 and 0.0133 at 1×, 6× and 24× (ratio 24×/1× = 1.17, against the declared bar of 1.5). Clip fraction is 0.143, 0.167 and 0.166. Under Manas's rule of 28 Sep, pressure is unlikely to act as a steady learning-rate change. There is an 18% rise from 1× to 6× that then levels off; with fixed temperature it is 10%.
- **P0.4 fails: the inventory as input does not help.** −0.104 (one-sided p 0.91).
- **Parent weights are saved** (`params.msgpack` in every arm, on S3). Candidates from a1: survivor = seed index 7 (evaluation life 236.8 steps), achiever = seed index 8 (AUC 4.54). From a2: survivor = seed index 8, achiever = seed index 5 (AUC 4.94).
- **Deaths while asleep rise with pressure** to 46–54% at 24×, as on 28 Sep.

## BUILD_v6 Stage 1 screen: backbone parity (4 Oct, 06:51–09:35 UTC)

The bare organism network (transformer + prefrontal GRU, plain PPO, no world model, no modules, no freeze), 10 seeds per arm, seed0 100. Script: `scripts/analyze_build_s1.py`; file: `v6/s1/analysis.json`. The world model's passes are now skipped when nothing consumes them.

| Arm | Change | AUC | vs bare | p (two-sided) | Parameters | Eval curve, first → last |
|---|---|---|---|---|---|---|
| bare | none | 3.198 ± 0.208 | | | 166,513 | 2.31 → 3.74 |
| ln | LayerNorm on the summary | 3.174 ± 0.268 | −0.024 | 0.82 | 166,641 | 2.43 → 3.69 |
| pool | heads also read the mean cell token | 3.348 ± 0.201 | +0.150 | 0.12 | 188,209 | 2.41 → 3.99 |
| skip | MLP on the flat view into the prefrontal token | 3.675 ± 0.270 | +0.477 | 0.0004 | 531,889 | 2.68 → 4.42 |
| all | ln + pool + skip | 3.696 ± 0.436 | +0.498 | 0.006 | 553,841 | 2.43 → 4.52 |

- **The flat-view path closes the backbone gap.** It adds 0.48 to 0.50 AUC over bare. LayerNorm does nothing. Pooling adds a little, not significantly.
- **`all` is the candidate** by the declared rule (highest mean). It scores 3.696 against the control's 3.723 (Stage 0 a1, other seeds). `skip` is within 0.02 of it.
- **Confirmation is running:** `all` and `bare`, 20 seeds each, seed0 200. Gate: candidate ≥ control − 0.25 and candidate > bare (one-sided p < 0.05).

## Does homeostasis trade variance for bias? (4 Oct, Manas's hypothesis; existing curves, no new runs)

Script: `scripts/bias_variance_curves.py` (reads each arm's 8-checkpoint evaluation curve from summary.json). A pure variance-for-bias trade predicts an early lead that shrinks or reverses by 1M steps.

| Pair | Lead, checkpoints 1–4 | Lead, checkpoints 5–8 | Change, p | Late-half SD (between seeds) |
|---|---|---|---|---|
| Dense vs sparse reward, death possible (n 10, 10) | +0.40 (p 0.004) | +0.63 (p 0.0002) | grows, p 0.044 | 0.33 vs 0.28 |
| 6× vs 1× pressure, seeds 30–49 | +0.14 (p 0.09) | +0.48 (p 0.002) | grows, p 0.026 | 0.46 vs 0.44 |
| 6× vs 1× pressure, seeds 200–219 | +0.04 (p 0.60) | +0.34 (p 0.038) | grows, p 0.033 | 0.53 vs 0.48 |
| 6× vs 24× pressure, seeds 200–219 | +0.16 (p 0.18) | +0.42 (p 0.016) | grows, p 0.15 | 0.53 vs 0.53 |
| Fixed vs price-set temperature at 1×, seeds 200–219 | +0.17 (p 0.016) | +0.45 (p 0.003) | grows, p 0.041 | 0.39 vs 0.48 |

- **In every pair the lead grows over training, and in none does it shrink.** Within 1M steps, neither dense body reward nor need pressure behaves like a variance-for-bias trade.
- **The update size per step is nearly the same across arms** (approximate KL 0.011–0.013, clip fraction 0.14–0.17, Stage 0). The arms differ in the direction of their updates, not the amount.
- **Limits.** A bias could still appear after 1M steps. Between-seed SD is not gradient variance; gradient variance per update was not measured.

### Stage 1 confirmation and gate (4 Oct, 09:40–10:59 UTC)

20 seeds per arm, seed0 200, the same seeds as the Stage 0 control.

| Arm | AUC | Eval curve, first → last |
|---|---|---|
| bare | 3.323 ± 0.239 | 2.42 → 3.89 |
| all (ln + pool + flat-view path) | 4.013 ± 0.367 | 2.77 → 4.91 |
| Control: Line A, price-set temperature (Stage 0 a1) | 3.723 ± 0.285 | 2.33 → 4.34 |
| Line A, fixed temperature (Stage 0 a4) | 4.032 ± 0.262 | |

- **The gate passes.** `all` beats bare by 0.690 (one-sided p 2.4e-8) and is above the control, not just within 0.25 of it.
- **The organism backbone now beats the matched control.** 4.013 against 3.723 (+0.290, two-sided p 0.008), both with price-set temperature. Against Line A with fixed temperature (4.032) it ties.
- **Its curve is still rising at 1M steps** (4.79 → 4.91 over the last two checkpoints).
- Provenance note: the code of both confirmation arms is the 06:38 UTC sync (organism_agent.py md5 9aa1d92c…). Their `code_sha` field was computed at save time, after the fix code was synced at 10:15, so it does not describe the code they ran.

### Stage 2, interim (4 Oct, to 16:30 UTC): F1 collapse traced to a learning-rate bug

20 seeds per arm planned, seed0 300. Arms finished so far, AUC at (1, 1):

| Arm | AUC | n | Eval curve, first → last |
|---|---|---|---|
| ctrl (Line A, fixed temperature) | 3.972 ± 0.258 | 20 | 2.71 → 4.79 |
| B (Stage 1 backbone + world model in its own block) | 4.143 ± 0.362 | 10 | 2.55 → 5.13 |
| F1 (B + modules + fixes 1, 2, 4 + world-model passes) | 2.702 ± 0.213 | 10 | 2.10 → 3.67 at 750k → 1.73 |

- **B leads ctrl by 0.172.** One-sided Welch p 0.101, so not significant at n 10. The second B block is running.
- **F1 fails.** It trails B by 1.442 (two-sided Welch p 2.2e-8). All 10 seeds drop between the 750k and 875k checkpoints.
- **The cause is a bug in the learning-rate schedule, not a mechanism.** The schedule divided the optimizer step count by `n_minibatches × epochs`. The world-model-only pass (`--wm_epochs 1`) adds 8 optimizer steps per update that the schedule did not count. The rate therefore reached zero at update 172.8 of 216 and then turned negative, so Adam climbed the loss for the last 20% of training.
- **The logs match this timing.** Approximate KL falls to 0.0002 at updates 172–175. The world model breaks first (one-step accuracy 0.64 → 0.42), then the local-value loss diverges (0.09 → 44), then the policy (KL 0.11, entropy 1.58 → 2.37). The break is synchronized across seeds, although the price gate opened at different times (updates 11 to 56).
- **F1's lead before the collapse is also affected.** Over the first 6 checkpoints F1 scores 3.003 against B 3.811. With the bug, F1's rate at update 160 was 0.074 × lr against B's 0.259 × lr. This deficit is therefore not a clean measure of the fixes either.
- **F2 carries the same bug** (it also uses `--wm_epochs 1`). B, F0 and ctrl do not.
- **Fix.** `organism_agent.py` `lr_schedule` now counts `epochs + wm_epochs` and clips the rate at 0. Test `test_lr_schedule_counts_world_model_passes` fails on the old schedule and passes on the new one.
- **Not affected:** Stages 0 and 1, and every earlier run. None of them used `wm_epochs`.
- **Cut.** F1's second block was stopped at 16:04 UTC and replaced by an F0 block (10 seeds). F0 at 10 seeds is a screen, not a claim.

### Stage 2 final (runs ended 4–5 Oct; box stopped by the idle guard)

All arms seed0 300, evaluated at (1, 1), 1× need pressure. Read from S3 `organism-crafter/results/v6/s2/*/summary.json`.

| Arm | AUC | n | Eval curve, first → last |
|---|---|---|---|
| ctrl (Line A, fixed temperature) | 3.972 ± 0.258 | 20 | 2.71 → 4.79 |
| B (backbone, no modules), two blocks pooled | 4.013 ± 0.385 | 20 | |
| F0 (B + all modules, unrepaired) | 3.645 ± 0.382 | 10 | 2.14 → 4.41 |
| F1_lrfix (F0 + five fixes, lr bug fixed) | 3.125 ± 0.221 | 10 | 2.25 → 3.91 |
| F2_lrfix (F1 + planning) | 2.170 ± 0.386 | 10 | 2.22 → 2.56 → 1.74 |
| W_wire (F1 + wiring fixes) | 1.734 ± 1.512 | 10 | 4 of 10 seeds diverged to NaN |
| W_wire, 6 finite seeds only | 2.890 ± 0.330 | 6 | |

Pre-registered predictions:
- **F1 > F0 fails.** F1 trails F0 by 0.520 (one-sided p 0.999).
- **F2 > F1 fails.** F2 trails F1 by 0.955 (one-sided p 1.0).
- **F2 ≥ ctrl − 0.25 fails.** F2 trails ctrl by 1.802 (two-sided p 5.0e-9).
- **W > F1_lrfix fails.** W trails F1 by 1.391 (one-sided p 0.991). Even the 6 finite seeds (2.890) are below F1.
- **B ≥ ctrl − 0.25 passes.** B ties ctrl, +0.042 (two-sided p 0.69).

Findings:
- **Every module layer lowers the score.** B 4.013 → F0 3.645 (−0.368, two-sided p 0.023) → F1 3.125 → F2 2.170. The modules, as built, cost performance on the repaired backbone.
- **Planning makes the policy worse as training goes on.** F2's curve peaks at 2.56 at 500k steps and falls to 1.74 at 1M. Planned steps were 25% of actions at the end.
- **W has a numerical fault.** Seeds 1, 2, 6 and 7 hit non-finite values at updates 2, 14, 8 and 6 (every logged quantity at the same update). The fault is in the wiring-fix code, not in training dynamics. Candidate: `att_bias = log(63·att + 1e-8)`, whose gradient is near 1/att and is unbounded when the softmax underflows. A log-softmax of the priority logits avoids it. Not yet tested.
- **In W the price gate opened late or not at all.** The seed-median zeta is 0 at every logged update; the mean zeta over the last 20 updates is 0.30. The seed-median snr_ema reaches 2.66, against the new threshold 2.5, only near the end.
- **Curiosity in F1 and F2 behaves as a constant bonus:** I averages 0.999 and the controller holds its share at 0.30 (`last` in summary.json), as the audit predicted.

### Why the modules lower the score: log analysis (5 Oct, no new runs)

Source: `logs.npz` and `summary.json` of B_s300, F0_s300, F1_lrfix_s300, F2_lrfix_s300 on S3; means over the last 40 updates.

| Quantity | B | F0 | F1 | F2 |
|---|---|---|---|---|
| Share of steps that use loop 2 (halting) | 1.00 | 0.41 | 0.45 | 0.44 |
| Arousal u | 0.30 (off) | 0.69 | 0.70 | 0.68 |
| Curiosity share of return | 0 | 0.04 | 0.30 | 0.31 |
| Price gate zeta | 0 | 0 | 1 | 1 |
| Total price lambda | 38.2 | 37.9 | 19.5 | 18.2 |
| Planned share of actions | 0 | 0 | 0 | 0.24 |
| Episodes ended per update | 21.6 | 21.6 | 21.5 | 27.4 |
| Training lifespan (steps) | 181.9 | 182.6 | 181.3 | 166.2 |

- **Halting is a coin flip that never learns.** The share of steps on loop 2 is 0.51 at update 0 and stays between 0.40 and 0.59 for all of training in every arm and seed. Each step's policy therefore comes from a random depth. Most steps (about 55–60%) use one loop, where the pre-LayerNorm also removes the attention gain. B always uses two loops. This confound sits inside every F arm.
- **Deaths do not explain F0 or F1.** Lifespan and the mix of death causes match B (zombies 84–86% in all three). The loss is in achievements: the late training rates of the harder achievements fall from B to F0 to F1 (for example 18 → 11 → 6 and 12 → 10 → 3 on two of them).
- **F1's extra loss matches the curiosity bonus and the learned price.** The curiosity controller holds 30% of the return on a signal that averages 0.999 per step, a constant bonus that dilutes achievement reward. The opened price gate halves lambda (37.9 → 19.5), which changes halting and memory-write costs.
- **F2's collapse comes with planning.** Planned actions reach 24%, episodes end 27% more often, and lifespan falls 16 steps. Achievement rates fall broadly (for example 94 → 55 and 75 → 14).
- **Not shown by these logs:** whether halting, arousal, memory or curiosity carries most of F0's −0.368. That needs ablations.

Candidate tests, cheapest first:
1. Evaluation only: F0 saved weights acting with two loops forced. Minutes of GPU. Separates acting depth from learning.
2. F0 with `--use_halting false`, 10 seeds, about $8.
3. Add one module at a time onto B, keeping only those that raise AUC.

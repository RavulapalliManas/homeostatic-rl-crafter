# Compute log: organism-crafter

## Life-end diagnostic lease, 10 Dec 2026

The times in this entry are UTC on 10 Dec 2026.

**Record before the launch.** Written at 07:24.

| Field | Value |
|---|---|
| Experiment | `life_ends_itc_mfrl`. Protocol: `BUILD_v6.md` section 13.9 and `organism-crafter/scripts/drive_reward/protocol_life_ends.json` |
| Runs | `life_ends_2026-12-10`: 10 runs on one instance. Plain and Drive on seeds 20 to 24, each with the life log |
| Question | In the reproduced model-free baseline at 1M environment steps, what takes the health of the agent and what ends its lives? Does the drive-reduction reward change the share of lives that end while the agent sleeps? |
| Owner | Manas |
| Comparison | Primary value: `needs_loss_share` in the Plain arm, 95% t interval over 5 seeds. Registered contrast: `end_asleep_share`, Drive minus Plain. Section 13.9 holds the label rules |
| Baseline | The Plain arm of this run |
| Selection rule | None. No seed is dropped or replaced. A crashed seed is rerun with the same seed number, and the crash is recorded |
| Code | Repository commit `21f599fc1977c3d5ace244a074aceaedada2e892`. The instance clones the public repository at that commit |
| Command | `PLAN=life_ends CONFIRM_LAUNCH=yes bash organism-crafter/scripts/drive_reward/run_arms.sh /workspace/life_out` |
| Queues | Two queues, one for each GPU. Each run sees one GPU through `CUDA_VISIBLE_DEVICES`. Each queue holds 5 runs |
| Image | `nvidia/cuda:12.8.1-base-ubuntu22.04` |
| Offer rule | 2 RTX 3090 on one machine, on-demand, verified, reliability above 0.98, 32 GB of RAM or more, 8 CPU cores or more, 60 GB of disk, at most $0.42 for each hour, not in China. `launch_life.sh` takes a machine id and refuses an offer that fails the rule |
| Memory | Measured in the 31 runs of 9 Dec 2026: GPU 16,744 MiB at most on a 24,576 MiB card; host RAM 5.16 GiB at most for one run. Two runs at a time need 10.3 GiB of host RAM. The instance must have 32 GB of RAM or more. The life log adds 6 arrays of 48 × 96 values for each rollout, which is under 1 MB |
| Disk | 60 GB. The run writes no checkpoints |
| Outputs | Metrics files, body files, logs, a GPU memory trace, timing files and `result.json`. They go to Contabo, `~/organism/results/life_ends_2026-12-10/`. Nothing goes to the RunPod volume. Nothing on the instance is kept after the destroy request |
| Time limits | 7,200 s for each run, in the script. For the lease: 6 hours after the creation, or the time at which the cost reaches $2.52, whichever is earlier, minus 10 minutes. The watch unit on Contabo holds this limit |
| Watch unit | `lease_watch.sh`. It reads the address of the instance from the provider before each poll. This is the required change of the entry "Drive-reward lease, 9 Dec 2026". Its stub test passed, 2 of 2 cases |
| Pricing type | On-demand. The run writes no checkpoint, so an interruptible instance cannot resume a seed |
| Credentials on the instance | None. The instance clones the public repository. Contabo holds one SSH key for this lease |

**Quote and approval.**

- Offer read at 07:23: machine 27657, Oman, 2 RTX 3090, on-demand, $0.4033 for each hour with 60 GB of disk. That is $0.202 for each GPU-hour.
- Estimate: 4.36 hours and $1.76. It uses 5 rounds at the median run time of the lease of 9 Dec 2026 (2,890 s) and the setup time of that lease (1,231 s). With the longest run time of that lease (3,222 s) the estimate is 4.82 hours.
- Quoted: 4.4 hours and $1.76. Hard stop: 6 hours and $2.52. No launch above $0.42 for each hour.
- An earlier message of this session gave 0.3881 USD for each hour and $1.70. That read did not set the disk size. The approved quote uses the price with 60 GB of disk. The cause of the difference was not tested.
- Manas approved the option "Machine 27657 (Recommended)" in the chat after the quote of 07:23.
- Not measured: the run time with the life log on a GPU. The hard stop leaves 3,954 s for each of the 5 rounds. A round above that time loses runs at the hard stop.

**Launch.** Added after the launch. Source: `launch.log` and `offer_record.json` in the lease folder.

- Dry run before the creation: offer on machine 27657, Oman, $0.4033 for each hour with 60 GB of disk (GPUs $0.3867). Transfer from the instance: $0.0521 for each GB.
- Contract `65065277`. Created at 07:25:15. Running at 07:25:54. The job started at 07:26:21.
- Machine check: 2 RTX 3090 with 24,576 MiB each, driver 580.126.09, Ubuntu 22.04.5, 60 GB of disk, container memory limit 562.2 GB.
- Hard stop of the watch unit: 13:15:15, which is 21,000 s after the creation.
- First poll of the watch unit at 07:26:37: the launcher runs, and the pull passed.
- Lease folder on Contabo: `~/organism/results/life_ends_2026-12-10/`. Its `endpoint` file has mode 600. This record holds no address.
- The account listed one other instance at 07:23, `suw-confirm-1-seed1-try2`. This lease did not create or change it.

**Result and teardown.** Added at 12:11. The lines above are unchanged.

- The launcher ended at 11:52:59 with exit code 0. Each of the 10 runs ran 999,936 steps and ended with exit code 0. Each run reports 1 device.
- Launcher time: 15,998 s, which is 4.44 hours. The quote estimated 4.36 hours.
- Setup time: 636 s. This value is the launcher time minus the 15,362 s of the longer queue. The estimate used 1,231 s.
- Run times: 2,932 s to 3,224 s for the 10 runs, median 2,970 s. Source: `timing_gpu0.txt` and `timing_gpu1.txt`. The queue of GPU 0 held 14,773 s. The queue of GPU 1 held 15,362 s.
- The estimate used a run time of 2,890 s. The median with the life log is 80 s above that value. The comparison is not controlled: the two leases ran on different days.
- GPU memory: 16,746 MiB at most in the 1,026 samples of `gpu_memory_trace.csv`.
- Host RAM: the maximum resident set size of a run was 5.17 GiB to 5.29 GiB over the 10 runs.

Watch unit:

- 53 polls. 0 polls could not reach the instance, and the provider reported 0 address changes. The address read at each poll was not exercised by a real address change in this lease.
- 3 pulls failed while the instance answered. Each has the message `tar: … file changed as we read it` on a file that a run was writing (3 messages). The next pull passed in each case.
- This message is a candidate cause for the 4 failed pulls of the lease of 9 Dec 2026. That lease did not record the message, so the cause of those 4 stays untested.

Teardown:

- Final pull: at 11:57:13, the hash of the outputs on the instance equalled the hash of the copy on Contabo (`992db9c4…32a8`). The copy holds 46 files and 5,681,496 bytes.
- The script requested the destroy after the verified pull. At 11:57:49, the provider listed 0 instances with this id. The hard stop was 13:15:15.
- Lease time: 4.54 hours from the creation to that check. The provider charged 4.509 GPU hours and 4.514 storage hours.
- Charge: $1.99, from the provider's charge rows at 12:01:49 and at 12:06:50. The 2 reads are identical. GPU $1.744, storage $0.075, download $0.161 for 3.090 GB, upload $0.010 for 0.200 GB. The run folder holds the reads as `charge_reads.json`. The provider can still change a charge after these reads.
- Against the quote: the charge is $0.23 above the estimate of $1.76 and $0.53 below the hard stop of $2.52. The estimate missed.
- The estimate held no transfer charge. Transfer accounts for $0.171. The GPU and storage charge is $1.819 for 4.514 hours against 4.36 estimated hours.
- A status message during the run projected about 3,590 s for each run and a charge near $2.1. That projection used the first 1,224 s of the first runs. Its run time was wrong: the longest run took 3,224 s. Source of this line: the session record, not a file.
- Keys: the lease key was attached to the instance only. At 12:06:53, the account listed 1 key (id `1653035`). Contabo no longer holds the key files of the lease.
- At 12:06:53, the account listed 36 instances. None has the id of this lease. This work did not create them and did not change them.
- Outputs: `~/organism/results/life_ends_2026-12-10/` on Contabo holds `pull/` (the verified copy), `result.json`, `independent_recount.json`, `life_end_extra.json`, `charge_reads.json`, `account_read.json`, `watch.log` and the lease scripts. The outputs are on Contabo only. No second copy existed at the time of this record.
- Result: the STAGE_REPORT entry "Life-end diagnostic: result, 10 Dec 2026" holds the label and the values.

## Drive-reward lease, 9 Dec 2026

The times in this entry are UTC on 9 Dec 2026.

**Record before the launch.**

| Field | Value |
|---|---|
| Experiment | `drive_reward_itc_mfrl`. Protocol: `BUILD_v6.md` section 13.8 and `organism-crafter/scripts/drive_reward/protocol.json` |
| Runs | `drive_reward_2026-12-09`: 31 runs on one instance. Plain, Drive and Yoked on seeds 10 to 19, and one replay of the Plain arm on seed 0 |
| Question | Does a drive-reduction reward on food, drink and energy change the Crafter score of the reproduced model-free baseline at 1M environment steps? |
| Owner | Manas |
| Comparison | Drive minus Plain on the cumulative Crafter score (primary). Drive minus Yoked and the manipulation check decide the label. Section 13.8 holds the label rules |
| Baseline | The Plain arm of this run. The 10 stored seeds of the baseline reproduction (16.13 ± 0.61 score) are a descriptive reference |
| Selection rule | None. No seed is dropped or replaced. A crashed seed is rerun with the same seed number, and the crash is recorded |
| Code | The repository commit that adds this entry. The launch record below names its hash. The instance clones the public repository at that commit |
| Command | `CONFIRM_LAUNCH=yes bash organism-crafter/scripts/drive_reward/run_arms.sh /workspace/drive_out` |
| Queues | Two queues, one for each GPU. Each run sees one GPU through `CUDA_VISIBLE_DEVICES`. Each queue holds 5 Plain, 5 Drive and 5 Yoked runs. The second queue ends with the replay |
| Image | `nvidia/cuda:12.8.1-base-ubuntu22.04` |
| Offer rule | 2 RTX 3090 on one machine, on-demand, verified, reliability above 0.98, 32 GB of RAM or more, 8 CPU cores or more, 60 GB of disk, at most $0.42 for each hour, not in China. `launch_drive.sh` takes a machine id and refuses an offer that fails the rule |
| Reason for "not in China" | An assumed risk for the access to GitHub and PyPI. The risk was not tested |
| Memory | Measured in the 10 baseline seeds: GPU 16,753 MiB at most for one run on a 24,576 MiB card; host RAM 5.34 GiB at most for one run. Two runs at a time need 10.7 GiB of host RAM. The instance must have 32 GB of RAM or more. The patch adds body arrays of 48 × 96 values for each rollout, which is under 1 MB |
| Disk | 60 GB. The run writes no checkpoints |
| Outputs | Metrics files, body files, logs, a GPU memory trace, timing files and `result.json`. They go to Contabo, `~/organism/results/drive_reward_2026-12-09/`. Nothing goes to the RunPod volume. Nothing on the instance is kept after the destroy request |
| Time limits | 7,200 s for each run, in the script. For the lease: 18 hours after the creation, or the time at which the cost reaches $7.02, whichever is earlier, minus 10 minutes. The watch unit on Contabo holds this limit |
| Pricing type | On-demand. The run writes no checkpoint, so an interruptible instance cannot resume a seed |
| Credentials on the instance | None. The instance clones the public repository. Contabo holds one SSH key for this lease |

**Quote and approval.**

- Quote at about 03:01 (the time of `quote.json`): one instance with 2 RTX 3090, on-demand, $0.39 for each hour, 31 runs.
- Estimate: 10.62 to 13.79 hours of wall-clock time. The estimate uses the range of the 10 baseline seed times (2,338 to 2,993 s) for the 16 runs of the longer queue, a setup time of 209 to 1,144 s and 600 s for the teardown. Source: `~/organism/results/checks/homeostatic_design_inputs_2026-12-09/quote.json` on Contabo, written by `quote.py` in that folder.
- Quoted: 14 hours and $5.46. Hard stop: 18 hours and $7.02.
- Price rule of the quote: no launch above $0.42 for each hour. A higher price needs a new quote.
- Manas approved the option "3 arms x 10 seeds" in the chat between 03:01 and 03:05.
- The other options were 2 arms with 10 seeds (10 hours, $3.90) and 3 arms with 3 seeds (5 hours, $1.95).
- The speed of two runs at the same time on one host was not measured. The estimate assumes the speed of one run.
- The run time of a seed with the patch was not measured on a GPU before the launch. If a run takes more than about 3,900 s, the 16 runs of the longer queue pass the hard stop, and the lease needs a new quote.

**Account key removed before the launch.**

- The Vast.ai account held an SSH key of the evicted host `cpu-angad` (key id `1816002`). Each new instance accepts every account key.
- Manas approved the removal in that chat. The key was deleted at 03:05:32. After the deletion, the account lists 1 key (id `1653035`).

**Checks before the launch.** `BUILD_v6.md` section 13.8, "Checks before the launch", holds the results. They ran on the Contabo CPU. No check ran on a GPU.

**Launch.** Written at 22:44 with the result. The launch itself was at 05:15:49.

- Code: commit `50f8966`. The push to the public repository was at 05:14:24, before the launch.
- The quote named machine `140986`. The launch used machine `27657`, which passed the offer rule. The offer listing of 05:14:46 was not saved to a file. `offer_record.json` in the run folder holds the selected offer.
- A dry run of `launch_drive.sh` for machine `27657` passed at 05:15:33.
- Contract `64877415` on machine `27657`, Oman. 2 RTX 3090 with 24,576 MiB each, on-demand, $0.3687 for each hour with 60 GB of storage ($0.3520 for the GPUs). A download or an upload costs $0.0521 for each GB.
  CPU: EPYC 7352. The container sees 96 cores. Container memory limit: 562.2 GB. Driver: 580.126.09.
  The contract was created at 05:15:49. The instance ran at 05:16:18. The job started at 05:17:35.
- The price is below the $0.39 of the quote and below the price rule of $0.42.
- Hard stop: 23:05:49, which is 64,200 s after the creation and $6.57 at this hourly price.
- The watch unit `organism-drive-watch` on Contabo pulled the outputs every 5 minutes. Its rule: destroy the instance when the launcher ends and the final pull is verified, or at the hard stop.
- At the launch, the account listed one more instance, id `64875533`, label `suw-pilot-1-try4`. This work did not create it and did not change it.

**Result and teardown.** Added at 22:44. The lines above the launch record are unchanged.

- The launcher ended at 18:25:26 with exit code 0. Each of the 31 runs ran 999,936 steps and ended with exit code 0. Each run reports 1 device.
- Launcher time: 47,271 s, which is 13.13 hours. The quote estimated 10.62 to 13.79 hours with 600 s for the teardown.
- Setup time: 1,231 s. This value is the launcher time minus the 46,040 s of the longer queue. The estimate assumed 209 to 1,144 s.
- Run times: 2,787 s to 3,222 s for the 31 runs, median 2,890 s. Source: `timing_gpu0.txt` and `timing_gpu1.txt`. The queue of GPU 0 held 15 runs and 44,972 s. The queue of GPU 1 held 16 runs and 46,040 s.
  The 3 baseline seeds on a machine with the same CPU model took 2,853 s to 2,993 s with one run at a time (entry below).
- GPU memory: 16,744 MiB at most in the 3,070 samples of `gpu_memory_trace.csv`, for each card.
- Host RAM: the maximum resident set size of a run was 4.96 GiB to 5.16 GiB over the 31 runs.

Failure of the watch unit:

- From 10:56:01, each SSH connection from Contabo to the stored address of the instance timed out. The last good pull was at 10:50:21. 123 polls in a row failed.
- The watch unit holds the address of the launch. It does not read the provider's record again.
- At 22:30, the provider's record of contract `64877415` held a different public address and the same SSH port. The ed25519 host key at the new address equals the key that Contabo stored at the launch. The cause of the address change was not tested.
- The instance stayed up with no job from 18:25:26 to the destroy request at 22:33:39. That is 4.14 idle hours and $1.53 at the hourly price.
- At the last good pull, Contabo held the complete outputs of 12 of the 31 runs. The outputs of the other 19 runs were on the instance only. The hard stop at 23:05:49 destroys the instance without a verified pull. The operator found the problem 35 minutes before that time.
- 4 more pulls failed while the instance answered (07:51:03, 08:37:04, 08:42:10 and 08:57:28). The next pull passed in each case. The cause was not tested.
- Required change before the next lease: the watch script reads the address from the provider's record at each poll.

Recovery and teardown:

- At 22:33:24, the operator stopped the unit and started the same watch script with the new address. `watch.log` holds a note at that time.
- Final pull: at 22:33:39, the hash of the outputs on the instance equalled the hash of the copy on Contabo (`650930a8…6805`). The copy holds 108 files and 12,973,404 bytes.
- Teardown: the script requested the destroy after the verified pull. At 22:34:15, the provider listed 0 instances with this id.
- Lease time: 17.31 hours from the creation to that check. The provider charged 17.227 GPU hours and 17.227 storage hours.
- Charge: $6.528, from the provider's charge rows at 22:39:22 and at 22:41:09. The two reads are identical. GPU $6.064, storage $0.287, download $0.164 for 3.140 GB, upload $0.013 for 0.243 GB. The run folder holds the reads as `charge_reads.json`. The provider can still change a charge after these reads.
- Against the quote: the quote gave 14 hours and $5.46. The charge is $1.07 above the quote and $0.49 below the hard stop of $7.02. The idle time accounts for $1.53.
- Keys: the lease key was attached to the instance only. At 22:41:00, the account listed 1 key (id `1653035`). Contabo no longer holds the key files of the lease. They were deleted at 22:39.
- At 22:41:27, the account listed 3 instances (ids `65002763`, `65002784`, `65002797`, each with 1 RTX 4090, started at 22:38). This work did not create them and did not change them. None has the id or the label of this lease.
- Outputs: `~/organism/results/drive_reward_2026-12-09/` on Contabo holds `pull/` (the verified copy), `result.json`, `independent_recount.json`, `charge_reads.json`, `watch.log` and the lease scripts. The outputs are on Contabo only. No second copy existed at the time of this record.
- Scores: the STAGE_REPORT entry "Drive-reward screen: result, 9 Dec 2026" holds the label and the values.
- Recount: `python3 score_arms.py --runs <pull> --protocol protocol.json --baseline-result <all10>/result.json --baseline-seeds <all10>/metrics` and `python3 independent_recount.py <pull> <result.json> <out.json>`, both in `organism-crafter/scripts/drive_reward/`.

## Baseline reproduction leases for seeds 3 to 9, 9 Dec 2026

The times in this entry are UTC on 8 Dec 2026. That day is 9 Dec 2026 on the laptop clock.

**Record before the launch.**

| Field | Value |
|---|---|
| Experiment | `baseline_repro_dedieu_mfrl`, the experiment of the lease for seeds 0 to 2 |
| Runs | `baseline_repro_2026-12-09_s3-6`: seeds 3, 4, 5 and 6. `baseline_repro_2026-12-09_s7-9`: seeds 7, 8 and 9 |
| Question | The question of the lease for seeds 0 to 2. These seeds complete the 10 seeds of `pass_rule.json` |
| Owner | Manas |
| Comparison, metrics, data | As in the lease for seeds 0 to 2 |
| Selection rule | None. No seed is dropped or replaced. The 10 metrics files go into one folder, and `score.py` gives the verdict |
| Evidence known at approval | Seeds 0 and 1 were finished: 56.57 % and 55.24 % reward, 17.90 and 17.52 score. Seed 2 was running. The rule, the seeds and the windows did not change |
| Code | Repository commit `ba8b7f6`, the commit of seeds 0 to 2. `git diff ba8b7f6 f6d6d43 -- organism-crafter/scripts/baseline_repro` is empty |
| Command | `CONFIRM_LAUNCH=yes SEEDS="3 4 5 6" bash run_repro.sh /workspace/repro_out` on one instance; `SEEDS="7 8 9"` on the other |
| Image | `nvidia/cuda:12.8.1-base-ubuntu22.04` |
| Offer rule | 1 RTX 3090, on-demand, verified, reliability above 0.98, 32 GB of RAM or more, 8 CPU cores or more, 40 GB of disk, at most $0.35 for each hour, not in China. The rule takes the two offers with the lowest estimated cost on two different machines. The offer with the lower hourly price runs 4 seeds |
| Reason for "not in China" | An assumed risk for the access to GitHub and PyPI. The risk was not tested |
| Memory | Measured in seeds 0 and 1: GPU 16,744 MiB at most on a 24,576 MiB card; host RAM 5.34 GiB at most, with no rise. Each instance must have 32 GB of RAM or more |
| Disk | 40 GB. The run writes no checkpoints |
| Outputs | Metrics, logs and memory traces. They go to Contabo, `~/organism/results/baseline_repro_2026-12-09_s3-6/` and `~/organism/results/baseline_repro_2026-12-09_s7-9/`. Nothing goes to the RunPod volume |
| Time limits | 5 hours for each seed, in the script. 8 hours for each lease, in its watch unit on Contabo |
| Pricing type | On-demand. The run writes no checkpoint, so an interruptible instance cannot resume a seed |
| Credentials on the instances | None. Each instance clones the public repository. Contabo holds one SSH key for each instance |

**Quote and approval.**

- Quote at 19:14: 2 instances with 1 RTX 3090 each, on-demand, in parallel, with 4 and 3 seeds. The offers at that time cost $0.16 to $0.26 for each hour. Price cap: $0.35 for each hour.
- Estimate: 3.7 hours of waiting and $1.60 in total. The estimate uses the mean time of seeds 0 and 1 (2,978 s), the setup time of the first lease (1,144 s) and the prices of the first lease.
- Hard stop: 8 hours for each instance, which is $5.60 at the price cap in total.
- Manas approved the option "7 seeds, 2 instances" in the chat between 19:14 and 19:34.
- The other options were 1 instance (6.2 hours, $0.99 to $1.65) and no more seeds.

**Launch.**

- The offer rule ran three times, at 19:34, 19:38 and 19:41, because the offers changed within minutes.
  Two selected offers were gone before the creation. No contract exists for them, and they cost nothing.
  A search by offer id returned no row, so the launch script selects the offer by machine id.
- Seeds 7 to 9: contract `64815110` on machine `35768`, Quebec. 1 RTX 3090 with 24,576 MiB, on-demand, $0.1978 for each hour with 40 GB of storage ($0.1867 for the GPU). A download costs $0.0065 for each GB.
  CPU: Xeon E5-2690 v4. Container memory limit: 168.9 GB. Driver: 570.169.
  The contract was created at 19:38:51. The instance ran at 19:41:32. The job started at 19:41:51. Hard stop: 9 Dec 2026, 03:38:51 UTC.
- Seeds 3 to 6: contract `64815377` on machine `144797`, Vietnam. 1 RTX 3090 with 24,576 MiB, on-demand, $0.1951 for each hour with 40 GB of storage ($0.1840 for the GPU). A download costs $0.0013 for each GB.
  CPU: Xeon E3-1245 V2 with 8 logical cores. Container memory limit: 32.3 GB. Driver: 595.91.07.
  The contract was created at 19:41:14. The instance ran at 19:44:17. The job started at 19:44:55. Hard stop: 9 Dec 2026, 03:41:14 UTC.
- The machine with the lower hourly price runs 4 seeds, as the offer rule requires.
- Both machines differ from the machine of seeds 0 to 2 (EPYC 7352). The estimate of 3.7 hours uses the seed time of that machine. The seed time on the two new machines was not measured at the time of this record.
- The watch units `organism-repro-watch-s7-9` and `organism-repro-watch-s3-6` on Contabo pull the outputs every 5 minutes. Each unit destroys its instance when the launcher ends and the final pull is verified, or at the hard stop.
- Teardown: pending at the time of this record.

**Result and teardown.** Added at 01:55 UTC on 9 Dec 2026. The lines above are unchanged.

Seeds 7 to 9, contract `64815110`:

- The launcher ended at 21:54:25 with exit code 0. Each of the 3 seeds ran 999,936 steps and ended with exit code 0.
- Setup time: 361 s. This value is the launcher time of 7,954 s minus the 3 seed times.
- Seed times: 2,771 s, 2,385 s and 2,437 s for seeds 7, 8 and 9. Source: `timing.txt`.
- Mean time for each cycle after cycle 2: 10.71 s, 9.80 s and 9.83 s. Source: `measure_run.py`, from the progress bar in each seed log.
- GPU memory: the process held 16,753 MiB at most in 254 `nvidia-smi` samples, which is 17.57 GB.
- Host RAM: the maximum resident set size was 4.88 GiB, 4.63 GiB and 4.60 GiB. In each seed, the value at cycle 217 equals the value at cycle 4.
- Final pull: at 21:59:40, the hash of the outputs on the instance equalled the hash of the copy on Contabo. The copy holds 18 files.
- Teardown: the watch unit requested the destroy after the verified pull. At 22:00:17, the provider listed 0 instances with this id.
- Lease time: 2.36 hours from the creation to that check. The provider charged 2.268 GPU hours and 2.304 storage hours.
  Failed check: the record script expects storage hours within 0.05 hours of the lease time. The lease time is 2.357 hours and the charged storage time is 2.304 hours, a difference of 0.053 hours. The cause was not tested.
- Charge: $0.468 for `instance-64815110`, from the provider's charge record at 01:52:29 on 9 Dec 2026. GPU $0.423, storage $0.026, download $0.019, upload $0.000. The run folder holds the record as `charge_record.json`.

Seeds 3 to 6, contract `64815377`:

- The launcher ended at 22:24:50 with exit code 0. Each of the 4 seeds ran 999,936 steps and ended with exit code 0.
- Setup time: 209 s. This value is the launcher time of 9,595 s minus the 4 seed times.
- Seed times: 2,366 s, 2,342 s, 2,340 s and 2,338 s for seeds 3, 4, 5 and 6. Source: `timing.txt`.
- Mean time for each cycle after cycle 2: 9.61 s, 9.61 s, 9.60 s and 9.59 s. Source: `measure_run.py`, from the progress bar in each seed log.
- GPU memory: the process held 16,744 MiB at most in 313 `nvidia-smi` samples, which is 17.56 GB.
- Host RAM: the maximum resident set size was 4.33 GiB, 4.08 GiB, 4.08 GiB and 4.07 GiB. In each seed, the value at cycle 217 equals the value at cycle 4.
- Final pull: at 22:29:25, the hash of the outputs on the instance equalled the hash of the copy on Contabo. The copy holds 20 files.
- Teardown: the watch unit requested the destroy after the verified pull. At 22:30:09, the provider listed 0 instances with this id.
- Lease time: 2.82 hours from the creation to that check. The provider charged 2.754 GPU hours and 2.801 storage hours.
- Charge: $0.542 for `instance-64815377`, from the provider's charge record at 01:52:29 on 9 Dec 2026. GPU $0.507, storage $0.031, download $0.004, upload $0.000. The run folder holds the record as `charge_record.json`.

Both leases:

- Contabo no longer holds the SSH keys of the two instances. The deletion was at 01:26:04 on 9 Dec 2026.
- At 01:22:02 on 9 Dec 2026, the account listed 0 instances.
- Charge reads: the charge rows of the two contracts were identical at 01:22:16 on 9 Dec 2026 and at 01:52:29 on 9 Dec 2026.
  An earlier read at 22:01:59, 102 s after the 0-instance check of contract `64815110`, gave $0.457 and 2.247 storage hours for that contract.
  The provider can still change a charge after these reads.
- The quote gave 3.7 hours of waiting and $1.60 in total. The longer lease took 2.82 hours. The two charges add up to $1.010.
- The estimate of 3.7 hours used the seed time of the first machine. The seeds on the two later machines took 2,338 s to 2,771 s. The seeds on the first machine took 2,853 s to 2,993 s.
- The three leases of this experiment ran the 10 seeds. Their charges add up to $1.714.
- Scores: the STAGE_REPORT addendum of 01:55 UTC on 9 Dec 2026 holds the 10-seed values and the verdict.
- The 10 metrics files are in `~/organism/results/baseline_repro_2026-12-09_all10/metrics/` on Contabo. `manifest.json` in that folder holds the source folder and the SHA-256 of each file.
- The outputs are on Contabo only. No second copy existed at the time of this record.
- Recount: `python3 score.py --runs <all10>/metrics --pass-rule pass_rule.json` and `python3 measure_run.py <pull>` for each lease, both in `organism-crafter/scripts/baseline_repro/`.

---

## Baseline reproduction lease, 9 Dec 2026

The times in this entry are UTC on 8 Dec 2026. That day is 9 Dec 2026 on the laptop clock.

**Record before the launch.**

| Field | Value |
|---|---|
| Experiment | `baseline_repro_dedieu_mfrl`: reproduction of one published 1M-step Craftax-Classic baseline |
| Run | `baseline_repro_2026-12-09`: seeds 0, 1 and 2 |
| Question | Does the pinned ITC code in the model-free configuration reach the values of Dedieu et al. 2025, Table 1, "Our best MFRL"? |
| Owner | Manas |
| Comparison | This code against the published row: 55.49 ± 1.33 % reward and 16.77 ± 1.11 score, mean and standard error over 10 seeds |
| Primary metrics | Reward % over the final 50,000 steps and the cumulative Crafter score, both from the ITC logger counts |
| Data | Craftax-Classic 1.4.5, pixels, 1M environment steps for each seed. No held-out split applies |
| Selection rule | None. `pass_rule.json` is fixed. This lease runs 3 of the 10 seeds of the rule |
| Verdict from this lease | None. The rule returns INVALID below 10 seeds. The lease measures time and memory and can show a gross miss |
| Code | Repository commit `ba8b7f6`; `organism-crafter/scripts/baseline_repro/run_repro.sh`; ITC commit `4dfa22a` |
| Command | `CONFIRM_LAUNCH=yes SEEDS="0 1 2" bash run_repro.sh /workspace/repro_out` |
| Image | `nvidia/cuda:12.8.1-base-ubuntu22.04`, the image of the earlier leases |
| Memory | GPU: estimate 10.3 GB on a 24 GB card. Host RAM: not measured on a GPU; the instance must have 90 GB or more |
| Disk | 40 GB. The run writes no checkpoints |
| Outputs | Metrics, logs and memory traces, under 5 MB. They go to Contabo, `~/organism/results/baseline_repro_2026-12-09/`. Nothing goes to the RunPod volume |
| Time limits | 5 hours for each seed, in the script. 15.3 hours for the lease, in the watch unit on Contabo |
| Credentials on the instance | None. The instance clones the public repository. Contabo holds an SSH key for this instance only |

**Quote and approval.**

- Quote at 16:54: 1 RTX 3090, on-demand, $0.1871 for each hour at that time, price cap $0.35 for each hour, 90 GB of RAM or more.
- Estimate for 3 seeds: 1.5 to 5.2 hours and $0.28 to $0.97. The estimate comes from published times. It is not a measurement.
- Hard stop: 15.3 hours, which is $5.35 at the price cap. Bandwidth: up to $0.52.
- Manas approved the 3-seed run in the chat between 16:55 and 16:59.
- A run of seeds 3 to 9 needs a new quote and a new yes.

**Launch.**

- Vast offer `64481451` became contract `64795700`: 1 RTX 3090 with 24,576 MiB, on-demand, Oman, $0.1871 for each hour ($0.1760 for the GPU and $0.0111 for 40 GB of storage). Bandwidth costs $0.0521 for each GB.
- The contract was created at 17:01:11. The instance ran at 17:01:43. The job started at 17:02:55.
- The container memory limit is 397.6 GB. The driver version is 580.126.09.
- The watch unit `organism-repro-watch` on Contabo pulls the outputs every 5 minutes. It destroys the instance when the launcher ends and the final pull is verified. Hard stop: 9 Dec 2026, 08:19:15 UTC.
- Teardown: pending at the time of this record.

**Result and teardown.** Added at 20:08 UTC. The lines above are unchanged.

- The launcher ended at 19:48:48 with exit code 0. Each of the 3 seeds ran 999,936 steps and ended with exit code 0.
- Setup time: 1,144 s. This value is the launcher time of 9,953 s minus the 3 seed times.
- Seed times: 2,963 s, 2,993 s and 2,853 s for seeds 0, 1 and 2. Source: `timing.txt`.
- Mean time for each cycle after cycle 2: 12.05 s, 12.26 s and 11.61 s. Source: `measure_run.py`, from the progress bar in each seed log.
- GPU memory: the process held 16,744 MiB at most in 294 `nvidia-smi` samples, which is 17.56 GB. The estimate before the launch was 10.3 GB. The measured value is 7.3 GB above the estimate. The cause was not tested.
- Host RAM: the maximum resident set size was 5.34 GiB, 5.07 GiB and 5.09 GiB. In each seed, the value at cycle 217 equals the value at cycle 4.
- The CPU smoke run with 8 environments showed a rise of 0.24 GiB for each cycle (`run_repro.sh` header). That rise did not occur in this run. The cause was not tested.
- The record above requires 90 GB of RAM or more. The training process used 5.34 GiB at most.
- Final pull: at 19:51:42, the hash of the outputs on the instance equalled the hash of the copy on Contabo. The copy holds 18 files.
- Teardown: the watch unit requested the destroy after the verified pull. At 19:52:17, the provider listed 0 instances with this id.
- Contabo no longer holds the SSH key of this instance. The deletion was at 20:06.
- Lease time: 2.85 hours from the creation to the check at 19:52:17. The provider charged 2.857 hours.
- Charge: $0.704 for `instance-64795700`, from the provider's charge record at 20:06. GPU $0.503, storage $0.032, download $0.164, upload $0.005. The run folder holds the record as `charge_record.json`.
- The quote gave 1.5 to 5.2 hours, $0.28 to $0.97, and up to $0.52 for bandwidth. The lease used 2.85 hours, $0.535 for the GPU and the storage, and $0.169 for bandwidth.
- Scores: the STAGE_REPORT addendum of 20:08 UTC holds the 3-seed values. `score.py` returns INVALID, because the rule needs 10 seeds.
- The outputs are on Contabo only, in `~/organism/results/baseline_repro_2026-12-09/pull/`. No second copy existed at the time of this record.
- Recount: `python3 score.py --runs <pull>/metrics --pass-rule pass_rule.json` and `python3 measure_run.py <pull>`, both in `organism-crafter/scripts/baseline_repro/`.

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

## Feedback identity and unchanged rate rechecked, 17 Nov 2026

Status: feedback remains running; final recovery and teardown remain pending.
The unfiltered all-page provider query returned only contract `60971918` near 08:08 UTC.
US$0.47333333333333333 remains its returned hourly compute-plus-storage rate.
One hundred gigabytes remains its selected disk allowance.
US$22.8892708333 remains the projected full-lease cost including declared transfer, not an invoice.
US$35 remains its separate cap.
The original guard, watcher, relay, bootstrap, and training process retain their recorded identities.
The CPU status content matched the GPU status content through the existing relay.
The stage report records the execution counters and unstarted evaluations.

Attention contract `60911980` remains absent.
Its original local controllers remain absent.
Its verified recovery receipt and frozen analyzer accounting remain preserved.
The failed attention target and unstarted branches remain recorded.
Actual invoiced charges remain unmeasured.

The feedback shared runner cutoff remains epoch `1795005970.4417331`.
Its recovery margin remains epoch `1795027305.743412`.
Its creation-anchored hard deadline remains epoch `1795034505.743412`.
No new lease, restart, extension, rate increase, source change, or competing backup writer occurred.
Both approvals remain consumed; no third instance or replacement is authorized.
The watcher retains sole ownership of recovery, verification, own-instance destruction, and frozen CPU analysis.
Both CPU operations records preserve the appended checks and every prior entry.

The existing one-shot is rearmed for 17 November at 10:30 UTC.
Its identifier remains `scheduled-task:1f7432c4-4dcd-49cd-a9f3-9f9bc5b245b1`.
The next review covers feedback phase progress within the original deadlines.
No training or model construction ran on the CPU or Mac.

---

## Attention rental closed after timeout; feedback unchanged, 17 Nov 2026

Status: attention timed out, recovered, and was destroyed; the approved feedback rental remains running.
Contract `60911980` failed its training target at the unchanged shared runner cutoff.
Its bootstrap exit marker records failure.
The stage report records retained interactions, incomplete training, and unstarted evaluations and legacy branches.
The original watcher completed stable size/SHA verification and NPZ CRC checks before destruction.
`continuing_001/operations/recovery_verified.json` owns the verified inventory.
`continuing_001/operations/recovered_ops/watch_report.json` records destruction and successful frozen CPU analysis.
Provider absence passed at epoch `1794897437.666971`.
An independent unfiltered, all-page provider query confirmed attention absent and only feedback present.
The attention guard, watcher, and relay ended without a restart.
Its original spending cap and creation deadline were not extended.
Actual invoiced attention charges remain unmeasured.

Contract `60971918` retains its recorded L40S and selected storage.
US$0.47333333333333333 remains its returned hourly compute-plus-storage rate.
US$22.8892708333 remains its projected full-lease cost including declared transfer, rather than an invoice.
US$35 remains its separate spending cap.
Its original guard, watcher, relay, and live bootstrap identity remain verified.
Its shared runner cutoff remains epoch `1795005970.4417331`.
Its recovery margin begins at epoch `1795027305.743412`.
Its creation-anchored hard deadline remains epoch `1795034505.743412`.
Final stable feedback recovery and teardown remain pending.
The stage report records its latest execution counters and status-copy limitations.

The CPU `operations/live_continuation_check.json` files preserve appended checks and their earlier fields.
The corrected raw-command diagnostic supersedes a false feedback identity mismatch caused by stripping the terminal space.
No new lease, restart, extension, rate increase, architecture change, source change, or competing recovery writer occurred.
Both approvals remain consumed.
The same single one-shot is rearmed for 17 November at 08:00 UTC.
Its identifier is `scheduled-task:1f7432c4-4dcd-49cd-a9f3-9f9bc5b245b1`.
The next review covers feedback progress and its existing recovery controller within the original limits.

---

## Existing contracts unchanged; automatic sync resumed, 17 Nov 2026

Status: both existing rentals report running at the read-only review near 06:01 UTC.
The unfiltered all-page listing returned only the approved attention and feedback contracts.
Contract `60911980` retains its recorded L40 and selected storage.
US$0.5251851851851851 remains its returned hourly compute-plus-storage rate.
US$15 remains its spending cap.
Contract `60971918` retains its recorded L40S and selected storage.
US$0.47333333333333333 remains its returned hourly compute-plus-storage rate.
US$22.8892708333 remains its projected full-lease cost including declared transfer, rather than an invoice.
US$35 remains its separate spending cap.
Both guards, watchers, relays, and live bootstrap identities match the recorded processes.
No creation, restart, extension, rate increase, source change, or competing backup writer occurred.

Both automatic watchers resumed completed periodic syncs without controller changes.
The CPU status contents matched the live GPU status contents through each existing relay.
The stage report records the current progress, exact sync times, and remaining backup limitations.
The CPU `operations/live_continuation_check.json` records preserve the appended metadata checks and all prior fields.
Final stable byte/hash verification and provider absence remain pending.
Watchers retain sole ownership of backup, destruction, and frozen CPU analysis.

The attention shared runner cutoff remains epoch `1794897129.2674532`.
Its recovery margin begins at epoch `1794903724.638782`.
Its hard deadline remains epoch `1794910924.638782`.
The feedback shared runner cutoff remains epoch `1795005970.4417331`.
Its hard deadline remains epoch `1795034505.743412`.
The same single one-shot continuation is rearmed for 17 November at 06:35 UTC.
It must inspect attention's runner exit and recovery while preserving incomplete and unstarted branches.
Both approvals are consumed; no third instance or replacement is authorized.

---

## Existing contracts reviewed without new spend authorization, 17 Nov 2026

Status: both existing contracts report running; training continues; final recovery remains unverified.
The all-page unfiltered provider query returned only contracts `60911980` and `60971918`.
Their returned compute-plus-storage rates match the existing recorded rates.
Both selected disks remain one hundred gigabytes.
Both external guards, watchers, and isolated relays retain their recorded identities.
Both live bootstrap identities and frozen source bundle hashes matched their saved records.
`operations/live_continuation_check.json` under each CPU job owner records the live check.
The stage report owns the current progress counters and unresolved recovery interruption.

The attention shared runner cutoff remains epoch `1794897129.2674532`.
Its creation-anchored hard deadline remains epoch `1794910924.638782`.
US$15 remains its spending cap.
The feedback shared runner cutoff is epoch `1795005970.4417331`, reconstructed from its saved runner start and execution allowance.
Its creation-anchored hard deadline remains epoch `1795034505.743412`.
US$35 remains its separate spending cap.
US$22.8892708333 remains the projected feedback full lease and declared transfer cost, not an invoice.
The next bounded review is 17 November at 06:00 UTC.
No creation, restart, extension, rate change, transfer writer, or code optimization occurred.
Final stable recovery, own-instance destruction, provider absence, and frozen source-row analysis remain pending.
The two existing approvals provide no authorization for a third instance.

---

## Additional feedback rental running, 17 Nov 2026

Status: created; GPU setup passed; fresh feedback collection started; no optimizer update verified at launch check.
Manas requested another attempt after approving the separate additional spending cap.
The unavailable offer's failed requests remain preserved below.
An all-page provider check prevented a duplicate before the successful request.
Contract `60971918` uses refreshed offer `57396513` on machine `155008`.
The instance uses one NVIDIA L40S with the same required resource minima.
US$0.44 is the actual hourly GPU rate.
US$0.4733333333 is the actual hourly rate including the selected storage.
Selected storage remains one hundred gigabytes.
US$22.89 is the projected full-lease cost including the declared transfer allowance.
US$35 remains the additional spending cap.
US$0.0016927083 is the returned upload rate per gigabyte.
US$0.0015625 is the returned download rate per gigabyte.
Transfer unit rates exceed the unavailable listing's rates, while the projected total remains below the approved estimate.
The original aggregate transfer allowance remains one hundred gigabytes.
These are estimates and provider rates, rather than invoiced costs.

Creation began on 16 November at 20:41:45 UTC.
The creation-anchored hard deadline is 18 November at 20:41:45 UTC.
The external guard triggers before that deadline.
The recovery watcher reserves the final two hours for recovery.
The training and evaluation runner retains its shared forty-hour execution limit.
The original attention rental retains its separate spending cap and deadline.
No replacement, third rental, deadline extension, or source change is authorized.

The CPU job owner remains `/mnt/data/organism-crafter/mantle/jobs/feedback_001/`.
Its frozen source hash remains `91d945d37ce492319465643c9a0e8eb481ee762b8d2c8711d63e87999a3a91fd`.
The bootstrap passed the GPU known-answer check and entered the fresh feedback training child.
`operations/launch_check.json` records collection entry with no completed rounds or optimizer updates.
The source, schedules, interaction target, and frozen evaluation conditions remain unchanged.
The factual output directory is `/workspace/mantle-feedback-results` on the rental.
No completed training comparison is available.

The separate destruction guard armed before source staging.
The direct backup test passed and the recovery watcher is active.
`operations/create.json` contains the public success receipt without credentials.
`operations/guard.json`, `watch_controller.json`, `live_sync_check.json`, and `bootstrap_identity.json` preserve the operational checks.
Only the watcher writes recovered results and performs final recovery.
Final byte verification and provider absence remain pending.

---

## Additional feedback rental approved but unavailable, 17 Nov 2026

Status: approved; create requests rejected; no second rental verified.
Manas approved with the message, "Approve the additional rental within $35."
This approval is separate from the original attention rental's unchanged limits.
The prepared job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/feedback_001/`.
Its source bundle is byte-identical to the original job's frozen bundle.
The source hash is `91d945d37ce492319465643c9a0e8eb481ee762b8d2c8711d63e87999a3a91fd`.
`manifest.json`, `commands.json`, `resource_plan.json`, `offer.json`, and `quote.json` define the job.
The job-specific guard and recovery templates are prepared for the longer lease.
No production training code or active process was changed.

The quote selects offer `24964701` for one NVIDIA L40S.
US$0.60 is the quoted hourly GPU rate.
US$0.618519 is the hourly rate with the selected storage.
Selected storage is one hundred gigabytes.
Expected wall time is twenty-four to forty-eight hours.
The creation-anchored lease limit is forty-eight hours.
The shared execution limit is forty hours, leaving setup and recovery allowance.
US$30 is the estimated total.
US$35 is the additional spending cap.
The returned transfer rate is US$0.000651042 per gigabyte in each direction.
The estimate allows one hundred gigabytes of aggregate transfer.
This uses on-demand pricing because exact trainer resume remains absent.

The fresh feedback agent uses the original training schedules and development seed.
It trains to the same declared complete-round interaction budget as the attention agent.
Final evaluation includes normal memory, empty memory, and zero control.
The completed pilots are not repeated.
The million-interaction benchmark and new seeds are not included.
The L40S differs from the attention rental's L40; disclose hardware and wall-time differences.
This does not establish matched compute or a scientific performance gain.

The listing remained searchable, but the create endpoint rejected it as unavailable.
CLI failures returned no valid creation receipt.
The official endpoint returned HTTP 400 with `invalid_args` and `no_such_ask` in its message.
Provider-state checks found only the existing attention rental before that final diagnostic.
Preserve public error metadata without API keys in the operations records.
Verify current provider state before another request; do not infer creation success from a zero CLI exit.
The same approved job may use a refreshed equivalent L40S listing at the quoted rates or lower.
Do not increase rates, alter the GPU model, restart the original rental, or extend its deadline.
Arm the separate creation-anchored destruction guard before staging any newly created rental.
The final unfiltered provider check found only the original attention rental.
`availability_state.json` records that no feedback contract was created.
The approved request remains pending at unchanged terms.
The stage report owns the earlier scheduled availability review.

---

## Continuing training rental approved and running, 16 Nov 2026

Status: all pilots completed; feedback checkpoint evaluation running; guard and recovery watcher active.
Manas approved with the message, "Approve this job within the $15 cap."
Contract `60911980` uses the approved offer and unchanged rates.
The first availability check found the listing temporarily absent.
The subsequent same-machine check returned the original approved listing before creation.
No replacement rental, increased rate, or expanded scope occurred.
The existing global launch rule requires a fresh quoted yes.
The previous approved leases remain destroyed.
The job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/continuing_001/`.
`manifest.json`, `source.tar.gz`, `commands.json`, `resource_plan.json`, `offer.json`, and `quote.json` define the proposal.
The source bundle hash is `91d945d37ce492319465643c9a0e8eb481ee762b8d2c8711d63e87999a3a91fd`.
`BUILD_v6.md` section 12.9 owns its frozen development scope.

The refreshed provider search returned offer `51528883` for one NVIDIA L40.
The card has the nominal larger-memory configuration required by the continuing allowance.
US$0.506667 is the hourly GPU rate.
US$0.525185 is the hourly rate including the selected storage.
Selected storage is one hundred gigabytes.
The expected wall time is twelve to twenty-four hours, including setup and recovery.
The creation-anchored lease limit is twenty-four hours.
US$13 is the estimated total including storage and transfer.
US$15 is the proposed spending cap.
The returned transfer rate is US$0.001302083 per gigabyte in each direction.
The estimate allows one hundred gigabytes of aggregate transfer.
Offer availability and rates remain mutable; changed terms require another quote.

Exact trainer recovery is absent.
That blocks reliable continuation after an interruptible stop.
This quote therefore uses on-demand pricing.
The proposed base image remains `nvidia/cuda:12.8.1-base-ubuntu22.04`.
The full dependency recipe remains pinned to the successful full-cycle environment.

The job first runs the continuing pilot for all four readers.
Each pilot collects two complete production-batch rounds with the declared debug replay and warmup overrides.
The feedback pilot must pass fresh-process checkpoint restoration before longer training starts.
The job then trains fresh attention and feedback-control agents under the original schedules.
Each learning run has the exact complete-round interaction budget recorded in the protocol.
Both use development seed zero.
Final frozen-policy evaluation includes ordinary access, empty memory, and the applicable zero-control intervention.
The full million-interaction benchmark and later independent training seeds are not included.

The shared runner limit covers all child construction, compilation, training, and evaluation.
It stops the process group after the first failure or deadline.
Log-drain cleanup has a separate bounded allowance.
Setup retains its own earlier limit.
The external guard must use its checked explicit lease ceiling and arm before staging.
Its creation-anchored deadline includes readiness, setup, training, evaluation, and recovery.
The Mac performs provider orchestration because its authenticated CLI is configured there.
Source, synthetic environment data, and public dependencies are the rental inputs.
Credentials and datasets of record remain off the rental.

The source-based GPU planning envelope is thirty-four GiB, rather than a measured peak.
The host planning envelope is twenty-four GiB.
The continuing CLI requires its declared allocator allowance before construction.
Compiled world-model gradient accounting must pass before execution.
The aggregate job artifact cap is separate from its disk reserve.
The runner bounds each child log and checks aggregate output after every child.
Archive growth, missing causal views, nonfinite values, invalid counters, and source mismatches stop execution.
Recover outputs directly to cpu-angad, verify identities, destroy the rental, and verify all-page provider absence.
The stage report records completed independent CPU checks and the unverified GPU gates.

Source staging and setup passed before the runner started.
The first copy failed on the missing workspace directory; the corrected copy verified all runtime checksums.
The GPU arithmetic check passed.
The first baseline round completed its real-policy and world-model schedules.
The source-based initialization equality and compiled gradient allowance checks passed on GPU.
The remaining modes, checkpoint restoration, and learning comparisons remain unverified.
`operations/` preserves creation, guard, source-transfer, watcher, and failure records.
Unused instance-credential fields were removed from receipt exports; public contract identity remains preserved.
The watcher copies model and acquisition outputs directly between the rental and cpu-angad.
Its live backup check passed before automatic monitoring started.
The quoted spending cap and creation-anchored deadline remain unchanged.
The current source bundle is unchanged.
The scheduled continuation in the stage report will review results without authorizing another lease.

---

## Full-cycle integration rental closed, 16 Nov 2026

Status: destroyed after verified recovery.
Manas approved the quoted job with the message, "do it dw about money."
The launch retains the quoted dollar cap and creation-anchored deadline.
Contract `60897874` uses the same quoted offer and rates.
The external destruction guard armed before source staging.
Its provider commands run on the Mac because Vast authentication is configured there.
Training runs on the rental; outputs belong on cpu-angad.
The first staging command returned a nonzero status before training; its cause remains unverified.
The diagnostic found extracted source and a working GPU.
Every remote source checksum then matched the prepared bundle.
`staging_diagnostic.json` and `run_started.json` preserve those observations and the subsequent bootstrap start.
The proposed job owner is cpu-angad `/mnt/data/organism-crafter/mantle/jobs/full_cycle_001/`.
Its `source.tar.gz`, `manifest.json`, `offer_search.json`, `offer.json`, and `quote.json` define the concrete job.
The final source bundle hash is `8e0d9b62b5f2d812e557549a724927a55086cbe4102e896feacb27bd8aa0ce0d`.
The prior prepared bundle remains preserved after a documentation-only memory amendment.

The read-only search returned offer `60278159` for one on-demand RTX 3090.
GPU memory is twenty-four gigabytes.
The GPU rate is US$0.18 per hour.
The selected storage is thirty gigabytes.
Compute and storage together cost approximately US$0.196667 per hour.
The expected total wall time is two to four hours, including setup and recovery.
The creation-anchored lease limit is four hours.
The estimate is US$0.90, including storage and a conservative transfer allowance.
The proposed new spending cap is US$1.
The provider charges at most US$0.00390625 per gigabyte under the returned transfer rates.
The estimate allows twenty gigabytes of aggregate transfer.
The current rates remain subject to availability; changed terms require another quote.

Exact trainer recovery is absent.
That blocks dependable continuation after an interruptible stop.
The proposed lease therefore uses on-demand pricing.
The earlier approved rental is destroyed and supplies no authorization for this launch.

Each arm collects ninety-six real interactions from one stream.
Each arm then completes a real policy update, tokenizer/world-model fitting, and an imagined policy update.
All update and minibatch counts are one.
The runner executes arms sequentially and stops after the first failure.
This gate tests integration and supplies no benchmark or learning claim.
`BUILD_v6.md` section 12.7 owns its scope.
The current stage report records completed CPU checks and their limits.

The memory plan permits the exact default shape, not expanded flags or a production batch.
12 GiB is its prospective envelope, from `mantle/full-cycle/checks/memory_plan.json`.
Actual full-cycle GPU peak memory remains unmeasured.
The physical and allocator checks remain mandatory before model construction.
The existing bootstrap caps setup separately from the runner.
The existing external guard must arm before staging and destroy within the creation-anchored deadline.
Recover outputs to cpu-angad before destruction; verify all-page provider absence afterwards.
No credentials or datasets of record go to the rental.
`approval.json`, `create.json`, `controller.json`, and `guard.json` record approval and guarded creation.
No later benchmark, replacement rental, restart, or expanded schedule is included in this launch.

All four arms completed the declared cycle, and the job exited successfully.
Each arm collected the quoted real-data budget and completed the declared stage counts.
No real episode completed, so no achievement comparison follows.
The frozen runtime source remained unchanged throughout execution.
The current stage report records the independent reconstruction and its coverage limits.

`recovery_manifest.json` verifies every recovered file against the final GPU manifest.
All NPZ CRC checks passed.
SSH closures required resumable transfer retries.
The first staging command failed before training; the later source checksum check passed.
A transfer-help pipeline failed before copying and remains preserved.
The initial metadata copy omitted parent logs; the completeness check failed before any destruction request.
The corrected copy and complete checksum check then passed.
The earlier proxy-route description was incorrect; `transport_route_correction.json` preserves its withdrawal.

The final transfers ran directly between the rental and cpu-angad through authenticated SSH.
The temporary agent forwarded authentication to the trusted CPU host, with onward forwarding disabled.
The private key remained on the Mac.
The agent stopped after provider absence was verified.
No private key, provider credential, or dataset of record was staged on the rental.
Model and dataset transfers created no Mac files.
Temporary orchestration metadata reached cpu-angad before local cleanup.

`destruction.json` records successful unfiltered all-page absence verification for contract `60897874`.
`guard_cleanup.json` and `relay_cleanup.json` verify that the associated local processes stopped.
US$0.131 is the provider charge snapshot reconstructed from `charges_snapshot.json`.
The final invoice remains unverified.
The creation-anchored deadline and quoted cap remained unchanged.
No rental remains active for this gate.

---

## Mantle policy rental closed, 16 Nov 2026

Status: destroyed after verified output recovery.
The approved restart completed the constant-control and feedback-control checks in new output paths.
The initial interrupted attempt remains preserved with unknown interaction and update counts.
Its stop cause remains unverified.
No replacement rental, bid increase, deadline extension, or benchmark training occurred.

Contract `60886760` used one RTX 3090 under the approved ten-cent GPU-hour ceiling.
The restart assigned another physical card of the same model.
The original dollar cap and creation-anchored deadline remained controlling.
All recovered records live on cpu-angad under `/mnt/data/organism-crafter/mantle/jobs/policy_integration_001/`.
`recovery_manifest.json` records checksums and completed-arm summaries.
`destruction.json` records successful unfiltered all-page provider absence verification.
The guard stopped after that verification.
Temporary recovered checkpoints and rollouts were removed from the Mac after CPU recovery.

US$0.078 is the provider charge snapshot reconstructed from the returned charge rows in `charges_reconstruction.json`.
The final invoice remains unverified.
The first metadata transfer timed out during bulk recovery; its later retry completed.
Setup, CUDA arithmetic, and each completed policy update passed their recorded checks.
No episode completed, so the job supplies no achievement or survival comparison.
The current stage report records independent raw-output and checkpoint reconstruction.

The next proposed job tests a complete bounded scheduler cycle with world-model and imagined policy updates.
It requires a fresh offer, quote, and explicit yes under the global launch rule.
No new rental is authorized.
The earlier quote and continuation record below remain historical.

---

## Mantle policy integration quote, 16 Nov 2026

This entry preserves the original quote and interrupted status; the closure entry above supersedes its open operations.

Status: provider-stopped during the controlled-reader check; recovery is in progress.
Manas approved the quoted dollar rental before creation.
Contract `60886760` uses the approved offer and unchanged GPU bid ceiling.
The provider reports the quoted compute and storage rates.
The external creation-anchored destruction guard is armed.
It runs on the Mac because cpu-angad lacks the Vast CLI; no provider authentication goes to the rental.
Creation, approval, guard, and source receipts live under `/mnt/data/organism-crafter/mantle/jobs/policy_integration_001/` on cpu-angad.
Setup and the CUDA known-answer operation passed.
The raw run record marks B0 and ordinary attention complete.
Constant control remains attempted without a completed checkpoint.
Feedback control did not start.
The interrupted arm's interaction and optimizer counts remain unverified.
The provider stop cause remains unverified.
The external guard remains armed and did not request this stop.
Stopped-instance copy recovered the available files without restarting.
Transfer into cpu-angad remains in progress.
Measured charges remain pending.

The continuation proposal restarts this same contract with unchanged source, environment, bid ceiling, lease deadline, and total spending cap.
It retries the interrupted constant-control check and then runs feedback control in new output directories.
Expected additional wall time is fifteen to thirty minutes.
The additional estimate is ten cents.
`continuation_plan.json` records the exact commands under the job owner.
Manas approved the quoted restart within the original limits.
The same contract restarted successfully.
No previous training process survived, so the remaining modes use the recorded new output paths.
The provider assigned another physical RTX 3090 after restart.
The GPU count, model, rates, source, and package environment remain unchanged.
The original creation deadline still controls destruction.
No bid increase, deadline extension, or replacement rental occurred.
This quote replaces the symbolic diagnostic proposal for the current request.
It does not authorize benchmark training or a replacement lease.

The read-only offer search returned Vast offer `20130144` for one RTX 3090.
Its device memory is twenty-four gigabytes.
Its minimum GPU bid is nine cents per hour.
The proposed bid ceiling is ten cents per GPU-hour.
Selected storage adds approximately half a cent per hour.
Transfer costs twelve tenths of a cent per gigabyte in either direction.
The proposed lease lasts at most four hours from the creation request.
Expected wall time is two to four hours, including installation, execution, and output recovery.
The estimated total is fifty-five cents with a proposed dollar spending cap.
The allowance includes a conservative transfer estimate; actual provider charges remain unmeasured.

The job runs four policy-integration modes sequentially, with one real PPO update per mode.
It uses the corrected scorer across every mode.
It does not run the full world-model trainer or support an efficacy claim.
`BUILD_v6.md` section 12.7 owns stop rules and scope.
`scripts/run_mantle_smoke.py` owns the exact commands and first-failure stop.
`scripts/bootstrap_mantle_gpu.sh` installs `requirements-mantle-gpu.txt` in a disposable Ubuntu 22.04 CUDA container.
The proposed base image is `nvidia/cuda:12.8.1-base-ubuntu22.04`.
The CUDA stack remains unverified until the GPU known-answer operation and smoke execute.

The existing guard is `research/compute/iclr_final/guard_matched_rental.py`.
Arm it with `--lease-seconds 14400 --action destroy` before setup.
The guard remains outside the rental and requests destruction before its deadline.
No credentials or private data go to the rental.
Outputs belong under cpu-angad `/mnt/data/organism-crafter/mantle/`.
The required quoted yes was received before launch under `~/.claude/CLAUDE.md` section 6.
Offer unavailability or changed terms requires another quote.

CPU checks used the existing cpu-angad host without optimizer updates.
Their environment and outputs live under `/mnt/data/organism-crafter/mantle/`.
The Mac performed source edits and orchestration only.

---

## Mantle specification change, 16 Nov 2026

Manas did not approve the symbolic-only rental quote and subsequently supplied the combined ITC Mantle blueprint.
The earlier quote is not current launch authorization and does not cover the pixel benchmark.
No new instance, training job, or paid compute started.
The official ITC paper reports a substantially longer full-budget run than the old diagnostic smoke allowance.
Price integration smoke and later training separately after the scoring, replay, and package gates are resolved.
Non-training source inspection and component checks ran on cpu-angad.
New evidence lives under `/mnt/data/organism-crafter/mantle/checks/`.

---

## Controlled retrieval preparation, 16 Nov 2026

No GPU instance was created for this request.
The Mac performed source edits and orchestration only.
Non-training checks ran on the existing cpu-angad analysis host.
Evidence belongs to `/mnt/data/organism-crafter/retrieval/checks/`.

The read-only Vast search initially returned interruptible RTX 3090 offer 20130140.
That offer disappeared before approval.
The refreshed search returned equivalent single-GPU offer 20130145 at a minimum GPU bid of $0.08 per hour.
The final quote search returned offer 20130144 at the same terms; it is the quoted candidate, subject to availability.
Selected 30 GB storage adds approximately $0.00556 per hour.
The proposed GPU bid ceiling is $0.10 per hour for a single lease capped at four hours from creation.
The estimated total is $0.55 including a conservative transfer allowance; the proposed total cap is $1.
Expected wall time is two to four hours, subject to the first measured compile and training throughput.
This covers smoke checks and the bounded exploratory screen, not later program milestones or replacement rentals.
The quote requires an explicit yes before creation; changed rates or scope require a new quote.
`BUILD_v6.md` section 11.5 owns deadline, allocator, transfer, and destruction conditions.
No charge or measured GPU usage exists for this preparation.

---

Current status, 7 Nov 2026: benched at Manas's request.
Vast contracts `59541908` and `59543015` were destroyed; an unfiltered provider listing confirmed both absent.
The replacement used one on-demand RTX 3090 at $0.1961111111 per hour including storage, with a three-hour guard.
The project guard was stopped after destruction verification.
Setup was interrupted before optimizer smoke tests or efficacy experiments completed.
The stop receipt belongs at cpu-angad `/mnt/data/organism-crafter/vast-pass/user_stop.json`.
No rental, restart, or experiment remains authorized by this stopped pass.

One row per lease. Historical AWS records below are archival; new work uses the current Vast.ai policy.

## Authorized Vast.ai completion pass, 7 Nov 2026

Manas authorized a total ceiling of $5 for this pass.
The quoted offer was one RTX 4090 at a GPU bid ceiling of $0.26 per hour, with a four-hour lease limit.
Observed compute plus storage is $0.27 per hour.
A conservative transfer allowance put the pre-launch estimate at $2.
Contract: `59541908`; label: `organism-repair-5usd`; disk: 30 GB.
The external destruction guard armed successfully before source staging.
The guard starts its deadline at the creation request and requests destruction early.
No private keys, provider credentials, or datasets of record are sent to the rental.
Job inputs, receipts, source hashes, results, and final destruction evidence belong under cpu-angad `/mnt/data/organism-crafter/vast-pass/`.
The current exploratory design and stop rules are in `BUILD_v6.md` section 10.
Status: instance created; setup and tests pending. Final usage and destruction must be recorded here before closure.

| Instance | Type | Region/AZ | Launched (UTC) | Rate | Guard | Purpose | Status |
|---|---|---|---|---|---|---|---|
| <instance-id-1> (organism-crafter-l40s) | g6e.xlarge, 1x L40S 46 GB, 4 vCPU, 30 GB RAM, 200 GB gp3 | us-east-2a | 2026-09-27 14:12 | $1.861/h | idle auto-stop after 60 min (GPU 0%, no SSH login, load < 0.5); shutdown behavior = stop | Stage 0 and Stage 1 (SPEC_v3.md §10) | running |

Notes:
- us-east-1 had no g6e.xlarge capacity in any AZ at launch (InsufficientInstanceCapacity in 1a to 1d). Spot in us-east-1 was $1.835/h, so on-demand was chosen.
- Access: `ssh -i ~/.ssh/preblock_l40s_ed25519 ubuntu@<public IP>`; security group <security-group-id> (organism-crafter-ssh) allows port 22 from <home-ip-1>/32 only. A new network IP needs a new ingress rule.
- The public IP changes after a stop and start. Look it up with `aws ec2 describe-instances --region us-east-2 --instance-ids <instance-id-1>`.
- Environment: ~/organism/.venv (Python 3.11, jax 0.10.2 with CUDA 12 wheels, craftax 1.6.1). The venv activate script unsets LD_LIBRARY_PATH, because the AMI's CUDA 13.2 libraries shadow the pip cuDNN 9.26 wheels and break every GPU computation.
- Code is synced from research/organism-crafter/ to ~/organism/src/ with rsync.

| Instance | Type | Region/AZ | Launched (UTC) | Rate | Guard | Purpose | Status |
|---|---|---|---|---|---|---|---|
| <instance-id-2> (organism-crafter-l40s-2) | g6e.xlarge, 1x L40S | us-east-2a | 2026-09-27 19:08 | $1.861/h | same idle auto-stop | Overnight SPEC_v5 Line B arms and Line A extras, in parallel with box 1 | running |

Overnight estimate (27–28 Sep): box 1 about 14 h since launch and box 2 about 8 h, about $41 in total at $1.861/h, against the $60 cap proposed for Stages 0–1 and the overnight work Manas approved ("I'll trust you overnight").

Overnight close (28 Sep, 02:55 UTC): all runs finished. Box 2 idle since about 02:25 UTC and box 1 since about 02:52 UTC; both still `running` at 02:55 and left to the 60-min idle auto-stop (not stopped or terminated by hand). Expected stop times about 03:25 (box 2) and 03:52 (box 1). Expected totals: box 1 13.7 h, box 2 8.3 h, 21.9 h in all, about $40.85 at $1.861/h, against the $41 overnight estimate. Recheck the state with `aws ec2 describe-instances --region us-east-2 --instance-ids <instance-id-1> <instance-id-2>`.
Side effect on box 2: a `pip install pandas statsmodels` with the system pip wrote packages (including numpy 2.2.6) to ~/.local. The venv does not see them (include-system-site-packages = false, ENABLE_USER_SITE False; venv numpy stays 2.4.6). pandas and statsmodels were then installed into the venv with uv. The ~/.local copies are left in place.
Confirmed 28 Sep 03:59 UTC: both instances `stopped` (reason "User initiated", which is the in-guest idle shutdown). EBS volumes kept; nothing terminated. Stopped by 03:59 UTC at the latest (polled every 5 min).

## BUILD_v6 (from 4 Oct 2026)

| Instance | Started (UTC) | Rate | Guard | Purpose | Approval |
|---|---|---|---|---|---|
| <instance-id-1> (box 1, restarted; EBS kept from 27 Sep) | 2026-10-04 06:36 | $1.861/h | `/etc/cron.d/idle-stop`: every 10 min; 6 idle ticks in a row (GPU 0%, no SSH login, load < 0.5) → shutdown; shutdown behavior = stop (checked 4 Oct) | BUILD_v6 Stages 0 and 1 (`BUILD_v6.md`) | Manas, 4 Oct: "Stages 0 + 1, cap $30" |

- Cap $30 = 16.1 box-hours. Spend before this lease: $40.85.
- Security group <security-group-id>: added port 22 from <home-ip-2>/32 on 4 Oct (the Mac's address that day). Existing rules kept.
- Public IP this lease: <instance-public-ip> (changes at each start).
- 4 Oct 10:59 UTC: Stages 0 + 1 done; spend this lease 06:36–10:59 = 4.38 h, about $8.2.
- 4 Oct ~11:00 UTC: Manas approved Stage 2 with its own cap of $30. Launched 11:00 UTC on the same box (tmux q1, q2, q3).

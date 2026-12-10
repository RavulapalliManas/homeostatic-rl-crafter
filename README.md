# Homeostatic reinforcement learning on Crafter

A record and a formal theory of the Crafter organism experiments (27 Sep to 5 Oct 2026). It covers why the work started, what held and what failed, a theory that fits the results, and two extensions: homeostasis as a source of sample efficiency, and homeostasis and alignment.

| File | Contents |
|---|---|
| `THEORY.pdf` | The document, typeset (18 pages). |
| `THEORY.tex` | LaTeX source of the PDF. |
| `THEORY.md` | Markdown source. The LaTeX is a format conversion of this file. |
| `PROVENANCE.md` | Check of each citation, with links and the supporting passage. |
| `REVIEW_LOG.md` | What each of five independent reviewers found in draft 1, and what changed. |
| `PROPOSAL.md` | Proposal text for the theory work. |
| `organism-crafter/` | Code: environment wrapper, trainers, models, tests, and run scripts. |
| `plans/organism_crafter_2026-09-27/` | Experiment records: `STAGE_REPORT.md` (results), `BUILD_v6.md` (operating plan), `COMPUTE_LOG.md`, specifications, and the system map. |

Status: draft 2, 9 Oct 2026. The numbers trace to the experiment stage report and were not recomputed from raw runs.

Update, 8 Dec 2026: the code and the experiment records moved into this repository. `THEORY.md` section 10 and `BUILD_v6.md` section 13 hold a plan for evolved meta-parameter schedules. That plan has no code and no result yet. `THEORY.tex` and `THEORY.pdf` are still draft 2 and do not include section 10.

Update, 9 Dec 2026: AWS and the earlier analysis host are gone, and the raw results of the earlier stages are not reachable. On a new host, run `organism-crafter/scripts/setup_test_sources.sh` before the tests. `organism-crafter/scripts/baseline_repro/` holds a package that reproduces one published baseline. It ran its 10 seeds on rented GPUs on 8 Dec 2026 UTC. The verdict of the pass rule is `REPRODUCED`. The stage report entry of 9 Dec 2026 gives the details.

Update, 9 Dec 2026, drive-reward run: `organism-crafter/scripts/drive_reward/` holds a package that adds a drive-reduction reward on food, drink and energy to the code of the reproduced baseline. It compares three arms on 10 seeds each. `BUILD_v6.md` section 13.8 holds the protocol, which was fixed before the launch. The run is a screen. Its label is `NULL_DRIVE_FELL`: the agent lowered its drive, and the score did not change by a detectable amount (Drive minus Plain: −0.24 score points, 95% interval −2.74 to 2.26, 10 seeds for each arm). `STAGE_REPORT.md` holds the result. A screen does not support a claim.

Update, 10 Dec 2026, life-end diagnostic: the same package has a life log (`--life_log=True`) that records what takes the health of the agent and what ends each life. `BUILD_v6.md` section 13.9 holds the protocol, which was fixed before the launch. The run compares Plain and Drive on 5 new seeds each and is a screen. Its label is `NEEDS_MINOR`: in the Plain arm, the needs rule takes 0.0452 of the lost health (95% interval 0.0358 to 0.0546), and creatures cause 0.911 of the life ends. More of the Drive lives end while the agent sleeps (0.195 against 0.158, p = 0.0046). `STAGE_REPORT.md` holds the result. A screen does not support a claim.

Redaction, 8 Dec 2026: this public copy replaces one AWS account number, one security group ID, two instance IDs, and three IP addresses with placeholders such as `<aws-account-id>`. Scripts that name an S3 bucket do not run until you restore the bucket name. No result or number changed.

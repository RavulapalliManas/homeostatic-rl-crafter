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

Update, 9 Dec 2026: AWS and the earlier analysis host are gone, and the raw results of the earlier stages are not reachable. On a new host, run `organism-crafter/scripts/setup_test_sources.sh` before the tests. `organism-crafter/scripts/baseline_repro/` holds a package that reproduces one published baseline. It ran seeds 0 to 2 of its 10 seeds on a GPU on 8 Dec 2026 UTC. The pass rule gives no verdict for 3 seeds. Seeds 3 to 9 were running at the time of this update. The stage report entry of 9 Dec 2026 gives the details.

Redaction, 8 Dec 2026: this public copy replaces one AWS account number, one security group ID, two instance IDs, and three IP addresses with placeholders such as `<aws-account-id>`. Scripts that name an S3 bucket do not run until you restore the bucket name. No result or number changed.

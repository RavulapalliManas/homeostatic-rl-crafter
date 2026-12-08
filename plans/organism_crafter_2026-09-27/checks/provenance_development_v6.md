# Provenance check for DEVELOPMENT_v6 sources

Checked on 2026-09-29. One writer: this file. Each item lists the record check, the claim check, the primary URL, and the quoted sentence.

Two verdict scales are used.
- Record: VERIFIED (title, authors, year, venue match a primary page), WRONG, NOT FOUND, UNREACHABLE.
- Claim: SUPPORTED, OVERSTATED (source is weaker than the draft), NOT FOUND, UNREACHABLE.

## Summary table

| # | Source | Record | Claim | Action needed |
|---|---|---|---|---|
| 1 | Sutton 1990, Dyna | VERIFIED | SUPPORTED | None. Source says "hypothetical experience". |
| 2 | McClelland et al. 1995 | VERIFIED | SUPPORTED | Hedge: the paper is a theoretical account. |
| 3 | Wilson & McNaughton 1994 | VERIFIED | SUPPORTED | None. |
| 4 | Schaul et al. 2016 | VERIFIED | SUPPORTED | Say "absolute TD error". |
| 5 | Mattar & Daw 2018 | VERIFIED | SUPPORTED | Hedge: "propose a normative theory". |
| 6 | Hensch 2005 | VERIFIED | SUPPORTED | Full text is paywalled. Closure is inferred. |
| 7 | Achille et al. 2019 | VERIFIED | OVERSTATED | Rewrite the claim. See item 7. |
| 8 | Elman 1993 | VERIFIED | SUPPORTED | Scope "only" to the two tested regimens. |
| 9 | Oudeyer et al. 2007 | VERIFIED | SUPPORTED | Say "stage-like organization". |
| 10 | Dennis et al. 2020 | VERIFIED | SUPPORTED | Support is in the body, not the abstract. |
| 11 | Jiang et al. 2021 | VERIFIED | SUPPORTED | None. |
| 12 | Laskin et al. 2021 | VERIFIED | SUPPORTED | First name differs: arXiv "Michael", proceedings "Misha". |
| 13 | Doya 2002 | VERIFIED | SUPPORTED | Source calls these hypotheses. |
| 14 | Nikulin et al. 2024 | VERIFIED | SUPPORTED | Venue: NeurIPS 2024 Datasets and Benchmarks. |
| 15 | Pignatelli et al. 2025 | VERIFIED | SUPPORTED | Venue: NeurIPS 2025 Datasets and Benchmarks. |
| 16 | ARC-AGI-3 | VERIFIED (5 facts) | 1 fact NOT FOUND | No official per-step reward found. |

Count per verdict (overall, one per item): VERIFIED 14, OVERSTATED 1 (item 7), VERIFIED with one NOT FOUND sub-fact 1 (item 16), NOT FOUND 0, UNREACHABLE 0.

Items that are not VERIFIED: item 7 (OVERSTATED) and the "no reward signal" sub-fact of item 16 (NOT FOUND in official pages; see the negative-claim note in item 16). No draft claim depends on an UNREACHABLE source.

## Access limits

- OpenReview blocks automated fetches with a browser challenge. ICLR 2016 and ICLR 2019 venues rest on the header line of the paper PDF, not on OpenReview.
- PubMed HTML pages return a cookie wall. The PubMed records were read through the NCBI E-utilities API (efetch), which is the same NLM record.
- ACM Digital Library, ScienceDirect, and IEEE Xplore pages returned 403 or empty pages. Sutton, Doya, and Oudeyer were read from author-hosted or repository copies. Doya's PDF is a third-party host of the publisher PDF (Neural Networks header on page 1).
- Publisher pages for Science, Nature Neuroscience, Psychological Review, and Cognition were not opened. Their records come from PubMed and Crossref.

## Item blocks

### 1. Sutton (1990)

- Record: VERIFIED.
- Title: Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic Programming.
- Author: Richard S. Sutton (sole author), GTE Laboratories.
- Venue and year: header line reads "Appeared in Proceedings of the Seventh Int. Conf. on Machine Learning, pp. 216-224, Morgan Kaufmann, 1990."
- URL: http://incompleteideas.net/papers/sutton-90.pdf (author-hosted scan, 9 pages, read as page images).
- Claim: SUPPORTED.
- Abstract: "Dyna architectures integrate trial-and-error (reinforcement) learning and execution-time planning into a single process operating alternately on the world and on a learned model of the world."
- Page 1: "Intuitively, Dyna is based on the old idea that planning is like trial-and-error learning from hypothetical experience".
- Page 2: "Thus we can generate any number of training examples for the process that learns the evaluation function".
- Figure 1 caption: "with the world model switched in place of the world we have planning."
- Note: the source says "hypothetical experience", not "simulated experience".

### 2. McClelland, McNaughton, O'Reilly (1995)

- Record: VERIFIED.
- Title: Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory.
- Authors: James L. McClelland, Bruce L. McNaughton, Randall C. O'Reilly.
- Venue and year: Psychological Review 102(3):419-457, 1995. DOI 10.1037/0033-295X.102.3.419.
- URLs: https://pubmed.ncbi.nlm.nih.gov/7624455/ and full text https://web.stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf
- Claim: SUPPORTED, with a hedge.
- Abstract: "The hippocampal system permits rapid learning of new items without disrupting this structure, and reinstatement of new memories interleaves them with others to integrate them into structured neocortical memory systems."
- Abstract: "This suggests that the neocortex learns slowly to discover the structure in ensembles of experiences."
- Body: "Attempts to learn new information rapidly in a network that has previously learned a subset of some domain lead to catastrophic interference."
- Body: "Incorporation of new material without interference can occur if new material is incorporated gradually, interleaved with ongoing exposure to examples of the domain embodying the content already learned."
- Hedge: the paper says "In the simulations that follow, we did not actually attempt to simulate the formation of memories in the hippocampal system in a network model." The two-system claim is a theoretical account built on single-network simulations of interleaved versus focused learning.

### 3. Wilson & McNaughton (1994)

- Record: VERIFIED.
- Title: Reactivation of hippocampal ensemble memories during sleep.
- Authors: Matthew A. Wilson, Bruce L. McNaughton.
- Venue and year: Science 265(5172):676-679, 1994. DOI 10.1126/science.8036517.
- URLs: https://pubmed.ncbi.nlm.nih.gov/8036517/ and https://doi.org/10.1126/science.8036517
- Claim: SUPPORTED.
- Abstract: "Cells that fired together when the animal occupied particular locations in the environment exhibited an increased tendency to fire together during subsequent sleep, in comparison to sleep episodes preceding the behavioral tasks."
- Scope: three rats, slow-wave sleep.

### 4. Schaul, Quan, Antonoglou, Silver (2016)

- Record: VERIFIED.
- Title: Prioritized Experience Replay.
- Authors: Tom Schaul, John Quan, Ioannis Antonoglou, David Silver.
- Venue and year: PDF header reads "Published as a conference paper at ICLR 2016". arXiv v4 is dated 25 Feb 2016.
- URLs: https://arxiv.org/abs/1511.05952 and https://arxiv.org/pdf/1511.05952
- Claim: SUPPORTED.
- Text: "We ensure that the probability of being sampled is monotonic in a transition's priority, while guaranteeing a non-zero probability even for the lowest-priority transition."
- Text: "Both distributions are monotonic in |δ|".
- Note: priority is |δ| plus a small constant (proportional variant) or 1/rank of |δ| (rank-based variant). Write "absolute TD error".

### 5. Mattar & Daw (2018)

- Record: VERIFIED.
- Title: Prioritized memory access explains planning and hippocampal replay.
- Authors: Marcelo G. Mattar, Nathaniel D. Daw.
- Venue and year: Nature Neuroscience 21(11):1609-1617, 2018. DOI 10.1038/s41593-018-0232-z.
- URLs: https://pubmed.ncbi.nlm.nih.gov/30349103/ and full text PMC6203620, read as XML at https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6203620/fullTextXML
- Claim: SUPPORTED, with a hedge.
- Abstract: "We propose a normative theory predicting which memories should be accessed at each moment to optimize future decisions."
- Full text: "the utility of a backup can be intuitively understood as the increase in reward following the target state multiplied by the expected number of times the target state will be visited: the product of a gain and a need term, respectively."
- Full text: "EVB(sk, ak) = Gain(sk, ak) × Need(sk)".
- Hedge: the source proposes a normative theory and reproduces replay findings in simulation. Write "Mattar and Daw propose that replay order follows...", not "replay order is...".

### 6. Hensch (2005)

- Record: VERIFIED.
- Title: Critical period plasticity in local cortical circuits.
- Author: Takao K. Hensch (sole author).
- Venue and year: Nature Reviews Neuroscience 6(11):877-888, published 1 Nov 2005. DOI 10.1038/nrn1787.
- URL: https://www.nature.com/articles/nrn1787 (abstract and Key Points visible; full text is paywalled and was not read).
- Claim: SUPPORTED. Closure of the window is inferred from the Key Points, not stated in the abstract.
- Abstract: "Neuronal circuits in the brain are shaped by experience during 'critical periods' in early postnatal life."
- Key Points: "Critical periods of brain development have been identified across sensory systems, but are best characterized in the visual cortex".
- Key Points: "with age they are preferentially enwrapped by perineuronal nets, the removal of which in adulthood (by chondroitinases) reactivates plasticity."
- Note: the words "heightened plasticity" and "close" do not appear in the abstract or Key Points.

### 7. Achille, Rovere, Soatto (2019)

- Record: VERIFIED, with a title note.
- Title: Critical Learning Periods in Deep Networks (ICLR version, arXiv v3). The arXiv abstract page lists the earlier title "Critical Learning Periods in Deep Neural Networks".
- Authors: Alessandro Achille, Matteo Rovere, Stefano Soatto.
- Venue and year: v3 PDF header reads "Published as a conference paper at ICLR 2019". arXiv v3 is dated 25 Feb 2019. OpenReview page not readable (browser challenge).
- URLs: https://arxiv.org/abs/1711.08856 and https://arxiv.org/pdf/1711.08856
- Claim: OVERSTATED.
- Draft: "A deficit (e.g., blurred images) early in training causes a lasting performance impairment in deep networks."
- Abstract: "Similar to humans and animals, deep artificial neural networks exhibit critical periods during which a temporary stimulus deficit can impair the development of a skill."
- Abstract: "Deficits that do not affect low-level statistics, such as vertical flipping of the images, have no lasting effect on performance and can be overcome with further training."
- Body: "If the blur is not removed within the first 40-60 epochs, the final performance is severely decreased when compared to the baseline (up to a threefold increase in error)."
- Figure 2 caption: "High-level perturbations do not induce a critical period."
- Gap between draft and source: the source says a deficit "can" impair, only for deficits that alter low-level statistics, and only when the deficit lasts through the critical window. A short early deficit that is removed in time leaves no lasting impairment.
- Suggested wording: "A blur deficit that lasts through the first 40-60 epochs of training leaves final test accuracy permanently lower (up to a threefold increase in error); deficits that do not alter low-level statistics, such as vertical flipping, leave no lasting effect."

### 8. Elman (1993)

- Record: VERIFIED.
- Title: Learning and development in neural networks: the importance of starting small.
- Author: Jeffrey L. Elman (sole author).
- Venue and year: Cognition 48(1):71-99, July 1993. DOI 10.1016/0010-0277(93)90058-4. PMID 8403835.
- URLs: https://pubmed.ncbi.nlm.nih.gov/8403835/ and author-hosted copy https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/elman_cognition1993.pdf
- Claim: SUPPORTED.
- Abstract: "Training fails in the case of networks which are fully formed and 'adultlike' in their capacity. Training succeeds only when networks begin with limited working memory and gradually 'mature' to the adult state."
- Body (staged input): "The network fails to learn the task when the entire data set is presented all at once, but succeeds when the data are presented incrementally."
- Body (limited memory): "the recurrent feedback was eliminated" in the first phase, then the memory window grows over five phases.
- Scope: the abstract names limited memory only. The "simple input" branch comes from the body. Keep "only" within the two tested regimens. The paper also says "we also know that there are conditions under which starting small can be disastrous".

### 9. Oudeyer, Kaplan, Hafner (2007)

- Record: VERIFIED.
- Title: Intrinsic Motivation Systems for Autonomous Mental Development. The HAL cover sheet lists the shorter title "Intrinsic Motivation for Autonomous Mental Development".
- Authors: Pierre-Yves Oudeyer, Frédéric Kaplan, Verena V. Hafner.
- Venue and year: IEEE Transactions on Evolutionary Computation 11(2):265-286, April 2007. DOI 10.1109/TEVC.2006.890271.
- URLs: https://doi.org/10.1109/TEVC.2006.890271 (Crossref record: https://api.crossref.org/works/10.1109/TEVC.2006.890271) and author manuscript https://hal.science/hal-00793610
- Claim: SUPPORTED. Wording note below.
- Abstract: "the mechanism of Intelligent Adaptive Curiosity, an intrinsic motivation system which pushes a robot towards situations in which it maximizes its learning progress."
- Abstract: "Two experiments are presented illustrating the stage-like organization emerging with this mechanism."
- Abstract: "the robot first spends time in situations which are easy to learn, then shifts its attention progressively to situations of increasing difficulty, avoiding situations in which nothing can be learnt."
- Note: the source says "stage-like organization" in two experiments. It does not say the mechanism yields developmental stages in general. The text read is the HAL author manuscript, not the IEEE typeset page.

### 10. Dennis et al. (2020)

- Record: VERIFIED.
- Title: Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design.
- Authors: Michael Dennis, Natasha Jaques, Eugene Vinitsky, et al. (seven authors; also Alexandre Bayen, Stuart Russell, Andrew Critch, Sergey Levine).
- Venue and year: Advances in Neural Information Processing Systems 33 (NeurIPS 2020).
- URLs: https://proceedings.neurips.cc/paper/2020/hash/985e9a46e10005356bbaf194249f6856-Abstract.html and https://arxiv.org/abs/2012.02096
- Claim: SUPPORTED. The definition is in Section 3 of the body. The abstract gives only part of it.
- Abstract: "We propose Unsupervised Environment Design (UED) as an alternative paradigm, where developers provide environments with unknown parameters, and these parameters are used to automatically produce a distribution over valid, solvable environments."
- Section 3: "We will formally define UED as the problem of using an underspecified environment to produce a distribution over fully specified environments, which supports the continued learning of a particular policy."
- Section 3: "we can propose a solution to UED by specifying some environment policy, Λ : Π → ∆(ΘT) where Π is the set of possible policies and ΘT is the set of possible sequences of environment parameters."
- Note: the paper's term is "environment policy". The map takes the agent policy as input, which is the adaptation to the learner.

### 11. Jiang, Grefenstette, Rocktäschel (2021)

- Record: VERIFIED.
- Title: Prioritized Level Replay.
- Authors: Minqi Jiang, Edward Grefenstette, Tim Rocktäschel.
- Venue and year: Proceedings of the 38th International Conference on Machine Learning, PMLR 139:4940-4950, 2021.
- URLs: https://proceedings.mlr.press/v139/jiang21b.html and https://arxiv.org/abs/2010.03934
- Claim: SUPPORTED.
- Abstract: "a general framework for selectively sampling the next training level by prioritizing those with higher estimated learning potential when revisited in the future. We show TD-errors effectively estimate a level's future learning potential".
- Section 3.1: "we use a scoring function based on the average magnitude of the Generalized Advantage Estimate (GAE; Schulman et al., 2016) over each of T time steps in the latest trajectory".
- Section 3.1: "Unless otherwise indicated, PLR refers to the instantiation of our algorithm with L1 value loss as the scoring function."
- Note: the paper states the average absolute GAE is equivalent to the L1 value loss. Levels are sampled by rank of score, mixed with a staleness term.

### 12. Laskin et al. (2021)

- Record: VERIFIED, with a name note.
- Title: URLB: Unsupervised Reinforcement Learning Benchmark.
- Authors: Misha Laskin, Denis Yarats, Hao Liu, et al. (nine authors). arXiv lists the first author as "Michael Laskin". The NeurIPS proceedings list "Misha Laskin".
- Venue and year: NeurIPS 2021, Track on Datasets and Benchmarks (Proceedings of the NeurIPS Track on Datasets and Benchmarks 1).
- URLs: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/091d584fced301b442654dd8c23b3fc9-Abstract-round2.html and https://arxiv.org/abs/2110.15191
- Claim: SUPPORTED.
- Abstract: "URLB consists of two phases: reward-free pre-training and downstream task adaptation with extrinsic rewards."
- Section 3.1: "we evaluate in the data-efficient regime where NFT is 100k, since we are interested in agents that are quick to adapt."
- Section 3.2: "fine-tune the agent for 100k steps and measure its performance on the downstream task."
- Note: pre-training checkpoints are at 100k, 500k, 1M, and 2M steps.

### 13. Doya (2002)

- Record: VERIFIED.
- Title: Metalearning and neuromodulation.
- Author: Kenji Doya (sole author).
- Venue and year: Neural Networks 15(4-6):495-506, 2002. DOI 10.1016/S0893-6080(02)00044-8. PMID 12371507.
- URLs: https://pubmed.ncbi.nlm.nih.gov/12371507/ and full text https://people.sissa.it/~ale/EvolNeurComp/2022/II_Doya_2002.pdf (journal page 498, third-party host).
- Claim: SUPPORTED.
- Text: "Now we restate our hypotheses on the roles of neuromodulators in terms of the global learning signal and metaparameters introduced in the above reinforcement learning algorithm".
- Text: "1. Dopamine signals the TD error δ. 2. Serotonin controls the discount factor γ. 3. Noradrenaline controls the inverse temperature β. 4. Acetylcholine controls the learning rate α."
- Note: the source uses "signals" and "controls" and calls the list hypotheses. Do not write "=" as an established identity.

### 14. Nikulin et al. (XLand-MiniGrid)

- Record: VERIFIED. Year 2024. Venue NeurIPS 2024, Datasets and Benchmarks Track (Advances in Neural Information Processing Systems 37).
- Title: XLand-MiniGrid: Scalable Meta-Reinforcement Learning Environments in JAX.
- Authors: Alexander Nikulin, Vladislav Kurenkov, Ilya Zisman, et al. (six authors; also Artem Agarkov, Viacheslav Sinii, Sergey Kolesnikov).
- Preprint: arXiv 2312.12044, v1 19 Dec 2023, v4 19 Nov 2024. DOI of the proceedings entry: 10.52202/079017-1390.
- URLs: https://proceedings.neurips.cc/paper_files/paper/2024/hash/4d8a58a62c1a85ebb2cbea798c2779e2-Abstract-Datasets_and_Benchmarks_Track.html and https://arxiv.org/abs/2312.12044
- Claim: SUPPORTED.
- Abstract: "a suite of tools and grid-world environments for meta-reinforcement learning research. Written in JAX, XLand-MiniGrid is designed to be highly scalable".
- Section 3: "we provide a way to procedurally generate tasks of varying diversity and complexity, which can in turn generate thousands of unique rulesets."
- Section 3: "we pre-generated several benchmarks with up to three million unique rulesets."
- Figure 3 caption: "All of this together is what we call a ruleset, as it defines the task."
- Note: the shipped benchmarks are pre-generated. Users can also sample or generate custom rulesets.

### 15. Pignatelli et al. (NAVIX)

- Record: VERIFIED. Year 2025. Venue NeurIPS 2025, Datasets and Benchmarks Track (Advances in Neural Information Processing Systems 38). The preprint is arXiv 2407.19396, first submitted 28 Jul 2024, and the arXiv page lists no venue.
- Title: NAVIX: Scaling MiniGrid Environments with JAX.
- Authors: Eduardo Pignatelli, Jarek Liesen, Robert Lange, et al. (six authors; also Chris Lu, Pablo Samuel Castro, Laura Toni). arXiv lists "Robert Tjarko Lange".
- URLs: https://proceedings.neurips.cc/paper_files/paper/2025/hash/c108bda95007522456be2e4b0794b836-Abstract-Datasets_and_Benchmarks_Track.html and https://arxiv.org/abs/2407.19396
- Claim: SUPPORTED.
- Abstract: "In this work, we introduce NAVIX, a re-implementation of MiniGrid in JAX."
- Note for any speed-up figure: the arXiv abstract says "over 200 000x". The proceedings abstract says "over $160\,000\times$". Cite the proceedings figure.

### 16. ARC-AGI-3 (ARC Prize Foundation)

All pages below were fetched on 2026-09-29.

Sources:
- Docs: https://docs.arcprize.org/ (page index https://docs.arcprize.org/llms.txt).
- Technical report, dated April 22, 2026: https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf
- Overview: https://arcprize.org/arc-agi/3
- Launch post, published 25 Mar 2026: https://arcprize.org/blog/arc-agi-3-launch
- Preview post, published 19 Aug 2025: https://arcprize.org/blog/arc-agi-3-preview-30-day-learnings

Observation: VERIFIED.
- Technical report, Section 2.3.1: "The agent views a 64x64 grid where each cell is one of 16 possible colors. A given grid state is called a 'frame'. At each turn, the agent receives a frame or frame sequence."
- Docs game-schema (https://docs.arcprize.org/game-schema.md): "Dimensions: Maximum 64x64 grid size" and "Cell Values: Integer values 0-15 representing different states/colors".
- API schema (https://docs.arcprize.org/arc3v1.yaml): each response carries frame, state (NOT_PLAYED, NOT_FINISHED, WIN, GAME_OVER), levels_completed, win_levels, and available_actions.

Action set: VERIFIED.
- Docs actions (https://docs.arcprize.org/actions.md): "All games use a standardized interface containing RESET and seven numbered actions. Each game exposes only the subset currently available through the response's available_actions field."
- Docs: ACTION1 to ACTION4 map to up, down, left, right. ACTION5 is "Simple action - varies by game (e.g., interact, select, rotate, attach/detach, execute, etc.)". ACTION6 is "Complex action requiring x,y coordinates (0-63 range)". ACTION7 is "Simple undo action".
- Technical report, Section 2.3.2: "Five key actions, plus an Undo action (reverting to the previous state)" and "One action to select (e.g. click on) a cell from the 64x64 grid by specifying its coordinates".

Instructions and goals: VERIFIED. The agent gets none.
- Launch post: "There are no instructions, no rules, and no stated goals."
- Technical report, Section 2.1: "the agent is never told the objective nor provided instructions. It must autonomously infer the mechanics of each new environment, including the win conditions."
- Overview page: agents adapt "without relying on natural-language instructions."

Reward signal: NOT FOUND. This is a negative claim.
- I found no official statement of a per-step numeric reward. The observable feedback is the frame, the game state (WIN, GAME_OVER, NOT_FINISHED), levels_completed, and win_levels.
- Entry point 1: prose. The word "reward" appears 0 times in the docs pages index, game-schema, actions, methodology, available-games, scorecards, and vocabulary.
- Entry point 2: the technical report. The word "reward" appears twice, and neither hit describes an agent reward signal (line about "degenerate reward paths" in validation, and "completing more levels is always rewarded" in scoring).
- Entry point 3: the API contract. The word "reward" appears 0 times in the OpenAPI spec arc3v1.yaml, and the frame response schema lists no reward field.
- Limit: I did not read the game source code. A game could show progress in the frame itself.

Scoring: VERIFIED (https://docs.arcprize.org/methodology.md).
- "ARC-AGI-3 uses Relative Human Action Efficiency (RHAE, pronounced "ray") to score AI systems."
- "RHAE measures per-level action efficiency compared to a human baseline, normalized per game, across all games."
- "level_score = (human_baseline_actions / ai_actions) ^ 2"
- The baseline is the "upper median human (by fewest actions) per level".
- "The maximum score per level is capped at 1.15x human baseline."
- "The game score is the weighted average of all per-level scores, using the 1-indexed level number as the weight."
- "Total score is the average of all game scores, resulting in a final score between 0% and 100%."
- Technical report, Section 4: the official leaderboard imposes "an action budget of five times the human-baseline median action count per level", so "the agent is terminated after 5n actions".

Availability: VERIFIED, with one count conflict.
- Launch: the launch post, published 25 Mar 2026, says "Today we're excited to announce the release of ARC-AGI-3".
- Preview: the 19 Aug 2025 post says "On July 17, we released a sneak peek of ARC-AGI-3, our first Interactive Reasoning Benchmark. These three preview games were our first contact with reality".
- Technical report, Table 1: Public Demo 25 environments, Semi-Private 55, Fully Private 55. The sum is 135.
- Docs available-games (https://docs.arcprize.org/available-games.md): "By default, three games are available to anonymous users after launch. An API key is required to access the remaining public games."
- Docs arc-prize-2026 (https://docs.arcprize.org/arc-prize-2026.md): the Kaggle starter kit is for "the ARC Prize 2026 - ARC-AGI-3 Kaggle competition".
- Conflict: the launch post says "hundreds of original turn-based environments". Table 1 sums to 135. Cite Table 1 for counts, and do not write "hundreds" without the launch-post quote.
- Not done: I did not open the Public Game Set page (https://arcprize.org/tasks?v=3) to count games. Its HTML mixes ARC-AGI-1 and 2 task IDs, so a count from it is unreliable.

## Items added 29 Sep 2026 (main session, checked directly)

### 17. Keramati & Gutkin (2014)
- Record: VERIFIED. "Homeostatic reinforcement learning for integrating reward collection and physiological stability." Keramati M, Gutkin B. eLife 3:e04811. DOI 10.7554/eLife.04811. PMID 25457346 (NCBI E-utilities efetch).
- Claim used: primary reward is defined as fulfilling physiological needs, and seeking reward is equivalent to physiological stability. SUPPORTED. Abstract: "we use a definition of primary rewards, as outcomes fulfilling physiological needs" and "we mathematically prove that seeking rewards is equivalent to the fundamental objective of physiological stability".

### 18. Friston, Rigoli, Ognibene et al. (2015)
- Record: VERIFIED. "Active inference and epistemic value." Cognitive Neuroscience 6(4):187-214. DOI 10.1080/17588928.2015.1020053. PMID 25689102.
- Claim used: a policy's quality decomposes into extrinsic and epistemic value; explore until no information gain remains, then exploit. SUPPORTED. Abstract: "the negative free energy or quality of a policy can be decomposed into extrinsic and epistemic (or intrinsic) value" and "Epistemic value is maximized until there is no further information gain, after which exploitation is assured through maximization of extrinsic value."

### 19. Lieder & Griffiths (Behavioral and Brain Sciences)
- Record: VERIFIED from the Crossref registry: "Resource-rational analysis: Understanding human cognition as the optimal use of limited computational resources." Lieder, Griffiths. Behavioral and Brain Sciences. DOI 10.1017/s0140525x1900061x (issued online 4 Feb 2019). Abstract not read; only the title is used as the claim.

### 20. Schmitt et al. (2018), Kickstarting
- Record: VERIFIED. "Kickstarting Deep Reinforcement Learning." Schmitt, Hudson, Zidek et al. arXiv 1803.03835 (read via export.arxiv.org).
- Claim used: a previously trained teacher speeds a new student's training; no architecture constraint; students can surpass teachers. SUPPORTED. Abstract: "a method for using previously-trained 'teacher' agents to kickstart the training of a new 'student' agent", "places no constraints on the architecture of the teacher or student agents", "allow the students to surpass their teachers in performance".

### 21. Hafner et al., DreamerV3
- Record: VERIFIED. "Mastering Diverse Domains through World Models." arXiv 2301.04104 (v2; read via export.arxiv.org).
- Claim used: DreamerV3 learns a world model and improves behaviour by imagining future scenarios. SUPPORTED. Abstract: "Dreamer learns a model of the environment and improves its behavior by imagining future scenarios." No Crafter score is quoted anywhere: the v2 PDF text search found Crafter only in plot labels.

### 22. ARC-AGI-3 local engine, competition mode, game building (fetched 29 Sep 2026, main session)
- Local vs online (https://docs.arcprize.org/local-vs-online.md): "Run games locally using the ARC-AGI engine. This is the recommended approach for development and testing." Advantages: "~2,000 FPS (120,000 frames per minute)", "No rate limits", "Run as many instances as you want", "No API key required". Online: "Capped at 600 requests per minute".
- Competition mode (https://docs.arcprize.org/toolkit/competition_mode.md): "Only Level Resets are permitted, Game Resets are not allowed", "Can only interact (call make) a single time for each environment", "Can only open a single Scorecard". "The Kaggle Competition is forced into this mode."
- ARC Prize 2026 (https://docs.arcprize.org/arc-prize-2026.md): "The competition is a code competition: you submit a notebook, Kaggle runs it twice." Starter: "No GPU is required for the starter agent." Python 3.12 required by the arc-agi package.
- Building games (https://docs.arcprize.org/add_game.md): games are Python classes extending ARCBaseGame, built from sprites and levels, with a seed for procedural generation; metadata may carry "baseline_actions".
- Launch post (https://arcprize.org/blog/arc-agi-3-launch), spot-checked: "Humans score 100%. Frontier AI scores 0.51%."

### 23. DreamerV3 design details (paper v2 and official code, checked 29 Sep 2026)
- Paper arXiv 2301.04104v2 (read via export.arxiv.org, text extracted with pypdf).
  - "We implement the world model as a Recurrent State-Space Model (RSSM)". Sequence model h_t = f(h_{t-1}, z_{t-1}, a_{t-1}); encoder z_t ~ q(z_t | h_t, x_t); dynamics predictor; reward, continue and decoder heads.
  - Loss weights "βpred = 1, βdyn = 1, and βrep = 0.1"; free bits "clipping the dynamics and representation losses below the value of 1 nat".
  - "mixtures of 1% uniform and 99% neural network output" for categoricals.
  - Actor loss: −sg((R^λ − v)/max(1, S)) log π + η H(π), with S the 5th-to-95th return percentile range; η = 3 × 10^−4.
  - Table 4: replay capacity 5 × 10^6; batch 16 × 64; learning rate 4 × 10^−5; AGC(0.3); LaProp; imagination horizon 15; discount horizon 1/(1 − γ) = 333; return λ 0.95; critic EMA decay 0.98.
  - Table 3: model sizes 12M to 400M (hidden 256 to 1536).
  - No Crafter score is quoted in the text of v2 (only plot labels).
- Code: github.com/danijar/dreamerv3, commit e3f0224869 (2026-05-25).
  - dreamerv3/configs.yaml: `crafter: {task: crafter_reward, run: {steps: 1.1e6, envs: 1, train_ratio: 512}}`. The defaults use rssm deter 8192, hidden 1024, classes 64 (the size200m setting). `imag_length: 15`, `horizon: 333`, `contdisc: True`, `imag_loss: {slowtar: False, lam: 0.95, actent: 3e-4, slowreg: 1.0}`, retnorm percentiles 5 and 95.
  - dreamerv3/agent.py: observation keys other than is_first, is_last, is_terminal and reward are encoded and decoded. The continue target is `(~is_terminal)`, times `1 − 1/horizon` when contdisc. `imag_loss` computes lambda returns with `term = 1 − con` and zero value after termination; policy loss `−(logpi · adv_normed + actent · entropy)`.
  - embodied/envs/crafter.py wraps the original `crafter` package with 64 × 64 images.

### 24. Crafter body mechanics and reward (github.com/danijar/crafter, commit e04542a215, 2023-12-13)
- crafter/objects.py: `_hunger += 0.5 if self.sleeping else 1`, food −1 when `_hunger > 25`; `_thirst` threshold 20; `_fatigue` threshold 30; `_recover` threshold 25 for health regeneration.
- crafter/env.py: `reward = (self._player.health - self._last_health) / 10`, plus `reward += 1.0` when new achievements are unlocked in the step; `info` has `inventory`, `achievements`, `discount` (= 1 − dead), `semantic`, `player_pos`.

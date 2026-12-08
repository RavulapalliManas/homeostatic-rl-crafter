SHARPEN — Mantle currently tests an architectural variant without establishing a distinct explanation of when retrieval control changes behavior.

## 1. Verdict

This question is weak. Asking whether a bounded reader improves Craftax does not identify a belief that a positive result would overturn.

The original [proposal](https://chatgpt.com/space/page_aab34412b2fc8191b3994a4dbecea540) contains a stronger question: when does changed usefulness require changing access to unchanged memories?
That question could support a substantial contribution only through a predictive explanation and discriminating controls.
Better writing cannot supply that missing result.

Review date: 17 November 2026.
Sources inspected include the original proposal, BUILD_v6 sections 12.1–12.9, STAGE_REPORT, and the reader implementation.
No experiments, compute launches, or lease changes were performed for this review.

## 2. Contribution type

**b. Unifies findings**, as a proposed contribution, not an established result.

The candidate explanation must connect latent learning, revaluation, and retrieval interference through a measurable limitation in accessing retained information.
It must predict both successful reuse and failure before observing new outcomes.
Combining predictive heads, episodic memory, and modulation is not itself this explanation.
The present implementation alone does not satisfy any foundational contribution category.

## 3. Five questions

**a. What belief changes?**
The defensible target is conditional: when information remains stored, failures after revaluation can arise from retrieval rather than storage or policy execution.
That distinction is established; the contribution must explain its boundary under limited computation beyond existing accounts.

**b. Who holds the opposing belief?**
No identified paper asserts that fixed memories cannot support changing goals.
EPN and MERLIN demonstrate related capabilities already.
[Mattar and Daw (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/) already explain memory prioritization through the expected utility of memory operations.
Do not invent a field-wide belief that these papers contradict.

**c. What are the closest papers?**
The three published papers in section 4 cover task-conditioned iterative memory, utility-based prioritization, and input-driven retrieval dynamics.
Mantle has not yet demonstrated an explanatory advance beyond them.

**d. Strongest alternative?**
Any gain comes from representation learning, ordinary iterative computation, or optimization differences rather than the proposed modulation mechanism.
The code's `IterativeAttention` already updates its query from the previous read.
Therefore, attention versus Mantle is not feedback versus no feedback.
Empty-memory and zero-control lesions cannot resolve that alternative alone; either can disrupt an adapted policy outside its training distribution.

**e. What does a null teach?**
A precise null under validated memory dependence would reject a practically useful advantage of constrained modulation in the tested regime.
Successful content rescue with no modulation advantage would instead identify a shared retrieval limitation.
Failure even with correct content would implicate downstream use.
A null from incomplete, unreplicated training cannot distinguish these explanations.

## 4. Closest three papers

1. **Ritter et al., Rapid Task-Solving in Novel Environments, ICLR 2021.**
   [Read: sections 2–5 and iteration analysis](https://arxiv.org/html/2006.03662).
   EPN stores experienced transitions and repeatedly applies goal-conditioned self-attention to plan for subsequent tasks.
   Its experiments already test additional computation and novel environments.
   Mantle adds forecast-conditioned, bounded modulation and an explicit comparison against control held constant within retrieval.
   It must establish a predictive advantage beyond equally informed iterative attention; reuse after a goal change is insufficient.

2. **Mattar and Daw, Prioritized memory access explains planning and hippocampal replay, Nature Neuroscience 2018.**
   [Read: abstract and accessible introduction](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/).
   Their account prioritizes memory operations through expected improvements in future decisions, balancing need and gain.
   Mantle proposes a learned implementation using forecasts and bounded retrieval controls.
   It must establish where that implementation succeeds or fails, rather than rediscovering that useful memories deserve priority.
   Later full-text fetches failed; detailed implementation comparisons remain unverified.

3. **Betteti et al., Input-driven dynamics for robust memory retrieval in Hopfield networks, Science Advances 2025.**
   [Read: results, modern interpretation, noise experiments, and discussion](https://www.research.unipd.it/retrieve/863e9759-df94-45c4-a42b-925254bf6026/sciadv.adu6991.pdf).
   External input changes synaptic interactions, retrieval stability, and responses to ambiguous or changing cues.
   Mantle adds learned behavioral relevance, forecasts, and constrained within-query control.
   Its missing contribution is a validated rule predicting behaviorally useful access, beyond demonstrating another modulated energy landscape.

Additional overlap matters: [MERLIN](https://arxiv.org/html/1803.10760), inspected as a preprint, already demonstrates predictive memory and latent learning.
Its task includes initially irrelevant objects, a distractor task, and later memory-dependent choice; architecture, results, and methods 7.7 were read.
[EAWM](https://arxiv.org/html/2601.19336) studies event-prediction representations in RL, including Craftax.
[Gated associative memory networks](https://arxiv.org/html/2512.13859) studies activity-dependent gating and retrieval capacity.
The latter two were also read as preprints; none establishes Mantle's proposed behavioral mechanism.
Their existence further weakens ingredient-level novelty claims.

Search queries used, verbatim:

- `episodic memory retrieval changing goals needs reinforcement learning Ritter 2018 episodic control`
- `Mattar Daw 2018 prioritized memory access explains planning and hippocampal replay need gain`
- `Identifiable Token Correspondence for World Models 2605.16457`
- `"Identifiable Token Correspondence" world models`
- `"Prioritized memory access explains planning and hippocampal replay" full text`
- `"episodic" "retrieval" "revaluation" reinforcement learning memory`
- `"Episodic recall supports goal-dependent"`
- `"Rapid Task-Solving in Novel Environments" proceedings`
- `"Input-driven dynamics for robust memory retrieval" arxiv`
- `"episodic memory" "revaluation" "retrieval" "feedback"`
- `"goal-conditioned" "memory retrieval" "closed-loop" reinforcement learning`
- `"Unsupervised Predictive Memory in a Goal-Directed Agent" publication journal conference`
- `"Unsupervised Predictive Memory" "ICML" 2018 Wayne`

These searches do not establish exhaustive novelty coverage.
All cited papers were opened; supporting passages were inspected.

## 5. Discriminating experiment

Propose one factorial, frozen-policy revaluation experiment; do not launch it under this review.

Use held-out histories containing initially irrelevant resource facts, followed by an interruption and a changed need or capability.
Within each context, pair histories with identical current permitted observations but different earlier resource locations and different correct choices.
Separate reward revaluation from capability changes, which can alter feasible transitions.

Compare constrained modulation, control held constant, and strong iterative attention using identical banks, encodings, forecasts, and read budgets.
Match training and tuning opportunity; report parameter, operation, and wall-time differences.
Use one fixed forecast provider to separate forecast information from auxiliary training effects.

Cross revaluation with distractor interference and available reads.
Freeze the predicted interaction, useful-effect threshold, exclusions, and stopping rule before fresh evidence.
Measure correct retrieved content and first-choice accuracy separately, avoiding navigation as the primary confound.

Intervene on the controller's access to intermediate reads, using matched control replay and content rescue while fixing direct policy inputs.
Validate correct-content positive controls and shuffled-history negative controls first.

- A predicted interference-dependent advantage, lost after feedback disruption and restored by correct content, supports retrieval mediation.
- Equal ordinary-attention performance rejects a special advantage for Mantle's constrained modulation in this regime.
- Rescue without a modulation advantage supports a shared access bottleneck.
- No rescue prevents attributing behavioral failure solely to retrieval.

## 6. Substance assessment

**Generality is inadequate.** The executed development comparison uses one backbone, one game, and one seed per selected arm.
The attention timeout also removes its full-target comparison.
Independent training seeds are the replication unit for learning claims; evaluation worlds are nested observations.
Fresh task instances test task generalization, not architectural generality.

**Mechanism is unestablished.** Current forecasts use coarse observable targets; they are not validated estimates of needs or capabilities.
Current lesions test reliance, not the proposed causal explanation.
The local control calculation compares different perturbation spaces; its inequality is not a new theory of behavioral usefulness.

**Alternatives remain open.** Pilots establish execution, not comparable mature learning or mechanism.
The matched static-control and forecast-gradient comparisons remain necessary.

The contribution has shrunk in execution.
The original proposal joins deferred usefulness, causal access, prospective prediction, and competitive learning.
The current evidence supports integration and partial development runs.
Promoting that evidence into a paper now would produce an incremental implementation result.

## 7. Positioning sentence

“Prior work showed predictive memory, goal-conditioned iterative planning, and input-shaped retrieval. We show when changing memory access explains revaluation failures under fixed computational budgets.”

This is a target claim, not a result we possess.
Without the discriminating evidence, the second sentence is unsupported.

## 8. Next action

Freeze the experiment in section 5 within the existing protocol before approving further training expenditure.
Require a predicted failure boundary, a useful-effect threshold, and outcomes that would reject the mechanism.

Sharper question: **When does constrained modulation improve reuse of unchanged memories after revaluation beyond equally informed iterative attention, and can interference predict its failures?**

Do not fund scale merely to obtain a higher score before resolving this question.
This recommendation neither cancels nor extends the existing approved lease.

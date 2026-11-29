# The experiment plan

**Decision order.** Run one inexpensive reader experiment before the freeze if time and untouched development conversations are available. Preserve the existing selector for the paper. For v2, invest in retrieving missing evidence only if the diagnostic below shows the reader can benefit from it. The numerical gates below are suggested decision thresholds, written during research; the team should register them, the test IDs and the analysis before generating answers.

### 1. Before 12 December · Can the reader use evidence it already has?

**Question.** When a relevant preference is in memory, can the reader make a more useful recommendation while still recognizing a missing or outdated preference?

* Use fresh development conversations separated by history and person. The 20 inspected LongMemEval examples are discovery material. Construct families with a supported preference, a matched same-topic distraction, a wrong-speaker version, a missing-preference version and a later correction. Have a human check that edits give the intended meaning and neither prompt sees the expected answer. Include ordinary factual questions and questions that warrant abstention as controls.
* Keep packet, order, reader, tokenizer, generation cap and temperature identical within each comparison. Use the current prompt as control. In the treatment ask the reader to identify a relevant line and its speaker in its existing notes, then separately give a recommendation. A suggestion may be new; the stated reason for personalizing it must be supported. Score both the usefulness of the answer and whether its cited turn supports it. A generic but sensible suggestion can be appropriate when no preference is known.
* Start with about 40 independent families for a blinded pilot. Treat all variants of one family as one cluster. Use its paired discordance to size a separate confirmation batch for 80% power at the chosen minimum useful gain. Score answers in random order, hide the arm, and adjudicate split judgments with the rubric fixed. Report uncertainty on both improved recommendations and invented preferences.
* **Suggested keep rule:** at least +5 percentage points on grounded recommendation success on fresh cases, with a paired 95% interval above zero. For factual accuracy and correct abstention, require the lower bound of each paired difference above −2 points. Hold reader call count and output cap fixed and report actual tokens and latency. These guardrails can require substantially more data than the pilot. If precision or time is inadequate, keep the present reader for v1 and carry the candidate into v2. Small slices cannot demonstrate system-wide improvement.

### 2. Locate the largest recoverable error before choosing a v2 model

On development histories with support annotations, sample across one-fact lookup, multi-session comparison, event ordering, updates and abstention. Include a representative random sample alongside deliberately difficult cases and report their results separately. Inspect where a required turn vanished: outside the candidate pool, below the selector's read cap, dropped during packing, or present in what the reader saw. Record source ID, speaker and date. Audit annotations by hand on a subset because partial or alternate support can also answer a question.

Make four packets for each eligible question. **A** is the current packet. **B** swaps in one missing required turn for a distractor. **C** replaces a present support turn with a same-topic wrong-person or wrong-date turn. **D** makes a neutral swap of similar length and position. Score unchanged questions with the same reader. For already-complete packets, compare removing distractors with a length- and position-matched neutral edit. Use original turns, match reader-token lengths within a declared tolerance, and record residual differences. An injected support turn is an oracle diagnostic. It cannot become an inference input.

Estimate the fraction of questions in each failure class and the paired answer gain when its failure is corrected. Multiply prevalence by conditional gain to prioritize the work, with intervals from resampling whole histories. This weights a common two-point opportunity more fairly against a dramatic result on six questions. If a support swap improves only retrieval metrics, prioritize evidence use. If the neutral edit produces similar gains, investigate reader sensitivity to layout before training. If missing turns account for the largest recoverable loss, proceed to step 3.

### 3. V2 · Retrieve the missing part, once

**Example.** A user asks, “How did my travel preference change after I started commuting?” The first packet has several recent mentions of the train. A useful follow-up searches earlier sessions for the same person's prior preference. The final answer cites one dated turn for each state. When no earlier statement can be found, the reader can describe the current preference and acknowledge the gap.

| Component | Proposed behavior | Minimum comparison |
|---|---|---|
| Identify what is missing | From the question and first candidates, request a small set of observable items such as two dates for one person or distinct events for a count. Use a fixed rule first. The system can inspect only information available at question time. | Current one-pass DAMA and a same-cost query rewrite that lacks the missing-item check. |
| Recover one source | Issue at most one extra lexical or dense query constrained by a known speaker, entity or date when available. Reuse the existing turn IDs, embeddings and sparse index. Score the union once where feasible. | A wider single pass and an unconditional second query, with total candidates, selector tokens, model calls and time matched or explicitly reported. |
| Assemble the packet | Prefer a set of original turns that jointly cover the items, remove near duplicates, keep dates and speakers, and fall back to ordinary ranking when no reliable structure is found. Start with deterministic selection. | Ordinary rank packing on the identical candidate pool, then a simple diversity-based packer to isolate the value of item coverage. |
| Decide whether training helps | Only after deterministic selection produces an answer gain, consider training a small selector on independently generated paired cases with a dropped turn, swapped speaker or stale value. Separate histories and templates across splits. | Same labels and data with the pretrained reranker and current trained selector, followed by the roadmap's three training seeds. |

Run the retrieval and packing ablations separately before combining them. Compare quality twice: by the same final reader allowance, then at the same total compute or latency. Additional planning-model tokens count even when the reader never sees them. Sweep the trigger rate on dev and include “never search again” as a point on the accuracy-cost curve.

**Proposed v2 adoption bar.** On an independent evaluation registered for v2, gain at least 3 points over the strongest matched baseline on the predeclared primary answer score, with the paired 95% interval above zero. Use history-clustered intervals stratified by benchmark and publish each benchmark separately. Keep the nominal packet at 1,500 tokens. Aim to stay within the observed v1 service target of 1 s warm packet p90 on the same T4 and workload, and show the full end-to-end latency including reader generation. Report abstention, wrong-speaker attribution and update accuracy with their uncertainty. For a latency miss, plot the cost-quality trade-off and make a workload-specific decision. For a quality tie, keep the simpler path. The 3 points and latency target are proposed product decisions, not predicted performance.

### 4. Make an industry comparison someone could reproduce

| Comparator | Fair setup |
|---|---|
| Cheap raw-history search | BM25, literal text search, modern whole-history dense RAG, and dense plus the pretrained reranker. Include the trained selector under the same read cap. |
| Tool-using agent | Give the same reader bounded semantic and literal file search. Log queries, number of tool calls, intermediate input tokens, timeouts and fallback behavior. State that this is a controlled adapter if it differs from the vendor default. |
| Published memory system | Pick one reproducible open extraction system such as Mem0 or Hindsight. Pin its release and writer, log construction cost and give it the same answer reader. Report both documented-default and matched-budget settings if feasible. |
| Strong query-time ranking | Retain the completed MemSifter comparison and test its 16,384-token reasoning allowance on a fixed, preselected dev subset. Preserve incomplete rankings and report parse success. |

For each arm report accuracy, grounded recommendation success, justified abstention, stale answers, actual input/output tokens, selector tokens, calls, warm and cold latency (p50 and p90), index size and write/update cost. Run a static-history workload and an incremental workload with a write followed by a query. Stratify by history length and state the sample count in each bin. Report hardware, batching and cache state. For a workload with W writes and Q questions, compare **(build cost + W × mean incremental write cost + Q × mean read cost) / Q** using a consistent unit such as GPU-seconds or a dated price schedule. Define build as initial history only to avoid double counting writes. A competitive claim must name the workload and competitors for which its measured cost and accuracy hold.

### Freeze, spend and stop decisions

| Window | Deliverable and decision |
|---|---|
| Before 12 Dec | Prioritize the new reader pilot, existing judge calibration and reproducibility. Reuse the November 29 cost output. Honor the existing LongMemEval-M aggregate-only protocol. Plan one paired reader comparison at a time; pilot time per completed family determines affordable sample size. |
| 12 Dec | Record exact code revision, selector artifact hashes, reader and judge versions, prompts, packet budget, seed results and primary comparison. Record omissions explicitly. If the reader change or a baseline is unfinished, keep the current recipe and narrow the claim. |
| 17–23 Dec | Run the roadmap's single sealed BEAM-1M and LongMemEval confirmation on the fixed v1 recipe. Keep paired controls, per-judge results and conversation-level uncertainty. Report a loss or inconclusive interval as measured. |
| After v1 | Prototype the best-supported v2 intervention. Reserve a new, untouched confirmation set or prospectively collect histories. Once v1 test results have informed a design, those questions become historical comparisons for v2. |

The main v1 outcome is an empirical paper even if custom training ties the pretrained base. A stronger v2 paper would explain **which missing evidence was recovered, how often that changed the answer, and what it cost per useful answer**. [Fable roadmap](../Fable_5.2_researcher/04_roadmap.md) · [Existing research plan](../Fable_5.2_researcher/09_research_plan.md)

# Where DAMA should invest its next accuracy experiment

**Research recommendation · 29 November 2026**

DAMA is ready to support an empirical paper on **when a small memory packet improves an answer**. Its best result is the combination of a reproducible packet, a fixed reader budget and an answer-quality gain over hybrid retrieval. Its least settled claim is the value of its own selector training over a strong pretrained reranker. I would start writing the paper now, preserve the 12 December freeze, and make the next accuracy experiment about how the reader uses evidence already in the packet.

| What we know from dev | What that changes |
|---|---|
| At the same nominal 1,500-token budget, reranking beats hybrid pool order by 6.7 points on LongMemEval and 5.0 on ordinary LoCoMo questions. The trained-versus-pretrained intervals include zero on both. | Benchmark both selectors in the final test. Attribute the established gain to reranking. |
| In the matched trained/base run, only DAMA found every annotated turn on 29 questions. It won 10 answers, lost one and tied 18 there. Both systems found every turn on 378 questions, where DAMA won 17 and lost 23. | A useful selector can rescue missing evidence. Once both packets contain it, other details determine who wins. |
| In a separate run, DAMA scored 5 out of 20 on LongMemEval preference questions under the two-judge mean. On five questions it said “not mentioned” despite retrieving every annotated turn. | Start with a failure that a person can verify. Test whether quoting the right speaker changes the recommendation and whether removing the quote changes it back. |
| The measured median memory packet used 5.3% of the LoCoMo history and 1.4% of the LongMemEval history. Warm packet construction took 751 ms at p90 on one T4. | Protect the token and latency advantage. Account separately for index construction, every retrieval call and reader generation. |

The most promising **v2 direction** is to let DAMA **retrieve a missing piece of evidence on demand**. For example, answering “what changed?” needs an earlier state and a later state for the same person. Ten lines repeating the later state leave the question unanswered. Let DAMA try one bounded search for the missing state, return the original dated turns, and spend the same final token budget. Test this against a second ordinary search with the same compute. EviCover already studies complementary evidence, and JustMem already varies how memory is accessed. A convincing DAMA contribution would be an answer-quality gain with a small reader, under measured cost, with evidence that the additional search caused the gain. [EviCover](https://arxiv.org/abs/2611.10170) · [JustMem](https://arxiv.org/abs/2609.19877)

**What “better than industry” would take.** Choose a real workload and name the competitor, version, reader, budget and effective date. Compare the ability to answer accurately, admit missing evidence, and keep up with new turns at the same total cost. Today’s evidence supports improvement over particular baselines. Broad commercial superiority remains an open question. A result that a small model can match a strong system at lower total cost would also matter to someone deploying it.

### Read the research

1. [What the current code and saved runs actually show](01_repository_evidence.md) includes a paired error analysis and the new November 29 cost figures.
2. [How researchers and product teams manage external context](02_external_memory_research.md) compares raw history, write-time extraction, temporal graphs, query-time selection, tool search and context compression.
3. [Which experiments to run and how to decide](03_experiment_plan.md) specifies the intervention, controls, outcome, failure branch, budget and freeze decision.

This branch starts at `dama-v6` commit `7e82cbc`. The newest runnable research model and saved runs were inspected in the separate local Fable worktree at `b1d7098` with uncommitted changes. The local evidence links in this report resolve in that workspace. A standalone checkout also needs those experiment artifacts to reproduce the row-level analysis. This research pass used existing dev results and published sources. New proposals have no measured accuracy gain yet.

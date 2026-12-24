# Goal 2 · LongMemEval-S comparison

Run `python audit.py` here with the private sealed outputs mounted in their original directory.
This is a retrospective audit of three known arms. Additional holdout runs remain closed.
The v1 tag is e9edee6. The 272-question count correction is recorded in b20c793.
Use the original split digest c85adf4db1a7fb8e and sorted IDs for all comparisons.

Use the sealed P4 assistant reader Qwen3.5-9B at temperature zero with thinking off,
the original date and 1,500-token packet accounting. Mean the Qwen2.5-7B and
Llama-3.1-8B binary judgments per question. Require every method on all IDs.
Reject interrupted ingestion, empty responses, missing labels and malformed rows.
Retry infrastructure failures only with identical settings. Record failures separately.
Subtract the equal-weight nine-method score per question from DAMA and bootstrap
questions together 10,000 times with NumPy default_rng seed 0. Require the lower
95% percentile bound above zero for a win. Individual comparisons are descriptive.

| Sealed method | Accuracy | DAMA difference in points, paired 95% interval |
|---|---:|---:|
| DAMA v1 | 77.76% | — |
| RAG, Qwen3-Embedding-0.6B | 74.45% | +3.31 [−1.10, +7.90] |
| Vector, BGE-small | 66.73% | +11.03 [+5.70, +16.54] |

Remaining methods require dev validation and a versioned protocol before use.
Use the adapters under code/dmbm/systems at b20c793 for Mem0, A-Mem, MemoryOS,
LightMem, ENGRAM (paper reimplementation) and Graphiti. Pin installed dependencies
and local Qwen writer settings after dev smoke tests. Check graph isolation in a
dedicated worker and full ingestion for A-Mem. Previous LoCoMo runs timed out.
Hu et al. [MemRouter](https://arxiv.org/abs/2605.00356) requires a learned write router.
The [repository checked](https://github.com/SongW-SW/MemRouter/tree/2f06397672784522b844fbf5cc49c427377df812)
contained only a README. Resolve the weights or document and validate a reproduction
before locking the roster. Never substitute an unrelated router or average surviving arms.
An audit of row structure cannot establish adapter fidelity or full ingestion.

## Adapter checks and historical evidence

`python pack_preflight.py` stages the private CPU check. All six available
writer adapters imported, including pinned A-Mem, MemoryOS and LightMem.
Graphiti driver imports and two independent FalkorDB graphs passed. This
checks storage isolation only. The writer variant (`python pack_preflight.py writer`)
pins the package versions and uses Qwen3.5-9B via vLLM 0.32.0 on two T4s.
DMBM3 logs showed that automatic backend selection rejected compact JSON.
The new synthetic probe requires xgrammar with whitespace suppression, fails
closed on startup errors and runs each adapter in a fresh process. Test
two short sessions and look for the dog's name in retrieved context.
Report truncation, length stops and call counts separately.

`python legacy_dev.py` matches 300 historical LoCoMo dev IDs, questions, categories,
conversation indices and references. It compares only the Qwen label, since
DMBM4 has a single judge. The DAMA rows require qwen_label because qwen_correct
was subsequently overwritten by the Llama judge.

| Historical P4 method | All 300, Qwen % | Mean input tokens |
|---|---:|---:|
| DAMA ua1500 | 83.33 | 1,909 |
| Mem0 | 59.00 | 828 |
| A-Mem | 37.67 | 848 |
| MemoryOS | 45.33 | 5,474 |
| LightMem | 50.67 | 1,144 |
| ENGRAM | 66.33 | 1,540 |
| Chunk RAG | 72.00 | 3,270 |
| Vector memory | 78.33 | 3,339 |

Different budgets and configurations, truncated A-Mem (31/99 sessions)
and MemoryOS (95/99), and different retrieval definitions prevent reuse for
Goal 2. Graphiti timed out on all four DMBM4 histories. No aggregate computed.

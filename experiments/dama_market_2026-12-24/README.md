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
| **Mem0 (`mem0ai==2.2.1`)** | **60.11%** | **+17.65 [+11.58, +23.53]** |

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

## Synthetic writer results

The first dual T4 run finished all six processes and both sessions each.
A-Mem, ENGRAM and MemoryOS returned the requested name. A-Mem had no length
stops on three calls. MemoryOS used its short-term store with zero LLM
calls, so the test does not establish that its long-term updater works.
Mem0, LightMem and Graphiti did not return the fact.

A second private probe (`pack_preflight.py trace`) ran only those three
methods with default JSON handling, eager execution and isolated processes.
Mem0 also retained original user and assistant roles for chat data. The
separate synthetic trace verified that each writer emitted the name and
each retrieved packet contained it. All eight calls finished normally.
Use `python verify_probes.py` to check both downloads. The trace is only for
the hard-coded synthetic example. Never record responses on private histories.

These are compatibility probes with multiple changed settings. None of the
six methods has a new held-out score. Before the full comparison, validate
one consistent writer configuration on longer dev histories, including
MemoryOS promotion, A-Mem length stops and Graphiti episode completion.
MemRouter still needs verified weights and training split provenance. The
full nine-way result remains open.

### Longer shared check

`python pack_preflight.py long` uses three synthetic sessions with 12 exchanges,
one mention of the target fact in the first turn, default structured output
settings and eager execution. All six methods used the same model and data.
The per-method limit was 480 seconds. This is one diagnostic, not a ranking.

| Method | Sessions completed | Writer calls | Outcome |
|---|---:|---:|---|
| ENGRAM | 3 | 47 | Retrieved fact |
| Graphiti | 3 | 14 | Retrieved fact |
| LightMem | 3 | 1 | Retrieved fact |
| Mem0 | 3 | 3 | Retrieved fact |
| MemoryOS | 3 | 6 | Missed fact. Ten short-term pairs and one mid-term session stored, zero mid-term pages retrieved |
| A-Mem | Unknown | Unknown | Timed out after four memory evolution JSON errors |

Treat MemoryOS as a completed miss. Do not score a timed-out A-Mem as a wrong answer.

`python pack_preflight.py amem` repeated A-Mem alone on the same 12 exchanges
with eager execution and compact xgrammar JSON. It timed out after two
unterminated-string errors in memory evolution. Changing whitespace alone
did not resolve the failure. Before another GPU run, inspect the evolution
schema and response length constraints against the pinned upstream code.
Do not silently drop evolution, score partial histories or substitute another
method. The broader synthetic check is not a substitute for the 272-row run.

### A-Mem bounded diagnostic

The pinned evolution schema requires six fields, but allows unbounded arrays.
`python pack_preflight.py bounded` uses the same synthetic history, model,
compact xgrammar decoding, eager execution and 480-second process deadline
as the dedicated A-Mem check. It restricts actions to the two handled by
the adapter, limits neighbor arrays to the actual count (up to five) and
caps tag arrays at six. The pinned source stays unchanged on disk.
This is an adapted configuration and must be disclosed separately.

Kaggle job s41r4j/dama-market-bounded v1 completed in 415.05 seconds for
the adapter process. All three sessions were ingested. The writer issued 23
evolution calls, zero malformed completions and zero length stops, with
3,441 completion tokens. The retrieved packet contained the requested name.
No holdout credit. This proves the small diagnostic can finish, without
establishing accuracy or feasibility for 272 full histories.

## First full development history

Stage with `python pack_preflight.py dev1`. The worker receives only the
question, date and conversation for the lexicographically first non-abstention
LongMemEval dev ID (01493427). No gold, evidence flags or saved answers.
Mem0 and LightMem use separate processes and the same local Qwen3.5-9B
writer with 40,960 context, thinking disabled, temperature zero and a
70-minute shared ingestion and lookup deadline after startup. No synthetic
trace or adapter output text is retained. Verify 47 sessions and 487 turns.
LightMem's native user-only policy ignores assistant-only content including
three initial assistant turns. Mem0 preserves both roles. This is a capacity
and raw retrieval probe. Do not treat a nonempty packet as a correct answer.
No clipping, reading, judging or holdout score is performed here.

### Full-history outcome, 25 December

Both processes returned zero and reported 47/47 sessions without truncation.
Mem0 took 1,654.7 seconds to ingest, made 47 calls and returned a 457-token
packet. LightMem took 2,632.0 seconds, made 179 calls and returned a 745-token
packet. The two processes shared a writer concurrently. All 226 chat requests
returned HTTP 200. The vLLM output handler logged an error during server
shutdown after both adapters had completed. No length stops were reported.
Adapter logs were suppressed for privacy, so internal optional updates cannot
be independently verified. Do not extrapolate this single history to an
accuracy claim. Next evaluate batching and reuse for histories with identical
session inputs, while keeping each store isolated.

### ENGRAM development capacity test, 25 December

`reuse.py` found 218 distinct development histories and 10,405 distinct
dated sessions even excluding session IDs. Of 107,151 turns, 94,412 are
distinct by speaker and text, rising to 106,867 with the date included.
Do not share stores. The potential reuse of undated router prompts
across all histories is an upper bound only.

`pack_preflight.py engram` uses the same 47-session development history
as Mem0 and LightMem. The experimental ENGRAM reimplementation issues
up to 16 independent requests concurrently per stage. Cache exact prompt
strings only within this one history, then replay in original order
through the existing aggregation code. Test parity with deterministic
mock responses. Batching can change model outputs in real inference.

The worker completed 47/47 sessions in 579.05 seconds of ingestion and
returned 652 records and a nonempty 2,346-token raw packet. All 1,157
prompts were unique. There was no cache saving on this history. Router
schema failures numbered zero, but there were 19 length stops at the
300-token limit and 18 empty or malformed responses. Overlap between
these counts was not measured. The server reported unsupported Flash
Attention 2 on both T4s but served requests. This is a capacity result
only. Record finish reasons per request and test a larger extraction
budget separately before committing to the benchmark configuration.

### Extended extraction budget, 25 December

`pack_preflight.py engram1024` keeps routing at 300 output tokens and
allows 1,024 per extraction. On the same 487-turn dev history, all 47
sessions completed. All 1,157 responses stopped normally and parsed as
nonempty objects (487 routes, 315 semantic, 115 episodic, 240 procedural).
There were zero invalid routes, zero length stops and zero malformed
responses. Records increased from 652 to 670. Ingestion took 600.45
seconds versus 579.05, and the raw packet grew from 2,346 to 2,402 tokens.
Use this variant for subsequent development checks. Parsing does not
establish factual correctness. One history cannot establish reliability
across histories or answer accuracy. No holdout score.

### Independent multi-session capacity check, 25 December

`pack_preflight.py engram_multi` selects the lexicographically first
answerable multi-session LongMemEval development ID, 0a995998. The same
1,024 extraction and 300 routing limits completed 44 sessions and 484
turns in 565.44 seconds. All 1,131 responses stopped normally and parsed
(484 routes, 271 semantic, 118 episodic, 258 procedural). No invalid
routes. The 647 records yielded a 3,434-token raw packet. Both dev
histories still require budgeted reading and judging before scoring.

## 26 December — Budget diagnostic

The next ENGRAM dev probe records the largest ranked prefix fitting 1,500
o200k_base tokens after grouping by speaker and numbering. This keeps native
top-25 retrieval unchanged and excludes partial records. No new score yet.
See [ENGRAM](https://arxiv.org/html/2511.12960v1) for the original method.

### 27 December — ENGRAM paired dev reader

`pack_preflight.py engram_read` stages both previously tested histories in
one private dual-T4 run. The writer is rebuilt per history. Native top-25
retrieval is recorded separately from the largest complete prefix fitting
1,500 tokens. The latter goes to the P4 Qwen3.5-9B reader with the original
date, thinking off, temperature zero and a 400-token cap. Check both child
status and both per-question outputs. Packets and raw responses must stay
private. No reference answers are sent to the reader. Parse with
`dama_model.memory.parse_answer` before separate dual judging. This is a
development integration probe and does not change the sealed roster.

#### Development probe results

Both histories completed all 91 sessions in total. Re-running
`verify_engram_read.py` confirmed 1,433 tokens (15 records from a
2,346-token native packet) and 1,447 tokens (10 records from 3,434).
For 01493427 the parsed count matches the reference and exactly matches
the answer both judges accepted in the saved deadline run. For 0a995998
the reader declined to give a count despite a numeric reference. No
identical answer was found in the checked dev caches for that item.

These are manual diagnostics. Neither output has a fresh ENGRAM dual
judgment. Batch the unmatched answer with future judge work. To localize
the missing count, retain the full ranked records privately on the next
writer run and compare coverage before and after prefix truncation.
The current artifacts retain only the budgeted packet and native counts.

### 27 December — Mem0 and LightMem multi-session development reads

`pack_preflight.py memory_read` runs both methods in isolated processes
against one shared dual-T4 Qwen server on the 44-session, 484-turn
development history 0a995998. The same P4 reader and date as the ENGRAM
probe are used. Require native packets within 1,500 tokens. Reject
incomplete ingestion, length stops and empty answers. Ingestion diagnostics
are saved separately before checking the token limit. Use
`verify_memory_read.py` after download. Answer generation alone does
not qualify either method for a sealed benchmark score.

#### Multi-session development results

Both processes completed 44 sessions with no reported writer length stops.
Mem0 used 44 writer calls and 435 reader input packet tokens. LightMem
used 171 calls and 681 tokens. Mem0 answered two and LightMem abstained.
ENGRAM previously declined to give a count. The reference is three.
None matched a previously judged answer in the checked dev caches.

Manual inspection found a counting ambiguity. Two of three cited turns
describe what may be the same exchange and outstanding pickup. Mem0
included both mentions and the other cited item. This case alone cannot
establish a retrieval failure. Preserve the original reference for scoring,
flag for separate error analysis, and batch all three answers for dual
judgment. These are development probes only.

### MemoryOS development read

`pack_preflight.py memoryos_read` stages one isolated MemoryOS process
on the same 44-session development history, with a 70-minute limit after
server startup. Keep its native profile and the longest complete prefix of
its records in native order under 1,500 tokens. Fail if no whole record
fits. The default adapter still returns all records. Check child status,
session completion, writer length stops, packet token count and answer
parsing with `verify(HERE / "out_memoryos_read", ("memoryos",))` from
verify_memory_read.py. Dual judging remains separate.

### 28 December — MemoryOS writer limit diagnostic

The native worker completed 44 sessions in 2,816 seconds but two of 734
writer calls hit their generation limits. The child failed before prefix
selection or reading. The original ingestion report's 10,160 tokens
describe the native packet only. No answer or benchmark credit.

The separate private `memoryos_retry` development variant rebuilds the
history because the failed job persisted no usable store. It repeats only
length-stopped synchronous writer calls once at three times the original
limit, bounded to 64–4,096 tokens. Count both attempts. Require a nonempty
normal stop on each retry and reconcile counts before reading. Save the
profile and first-record token counts to distinguish a budget failure.
Keep P4 generation and the 1,500-token input limit unchanged. Report this
variant separately from the native run.

### Development judge batch

`judge_batch.py stage` verifies the two ENGRAM reads and one each from
Mem0 and LightMem. Add `--include-retry` only for a verified MemoryOS
recovery result. This stages a private worker outside the checkout.
Use the same flags with `verify` after downloading labels into
`out_dev_judges`. The worker passes only question, reference and parsed
response to the existing LongMemEval judge prompt. Check both verdicts
against each input digest. Invalid verdicts fail the batch. Do not pool
these convenience examples as a nine-method estimate.

#### MemoryOS recovery outcome and judging roster

All 44 sessions completed. All four length stops at 2,000 tokens recovered
on the bounded retry. Native output used 10,370 tokens. The profile alone
required 2,116 tokens and the first record with profile required 2,754.
The profile-preserving variant therefore failed before reading. Exclude it
from the four-answer development judge batch and do not score it as zero.
A future pages-only diagnostic must be labeled separately. No third
ingestion was submitted.

#### Verified development judgments, 28 December

Version 2 completed after the version 1 import failure. All four saved
input digests matched and both judges agreed on each response. Qwen and
Llama accepted ENGRAM on 01493427. On 0a995998 both rejected ENGRAM,
Mem0 and LightMem against the unchanged reference. The counting ambiguity
described above remains relevant to interpretation. MemoryOS produced
no response. No sealed scores or method rankings follow from these probes.

## 28 December — Batching throughput, Graphiti fix, and pre-registered sealed protocol

- **Mem0 4-way batching probe (`anonymousus3r/dama-market-mem0-batch4`):**
  4 full LongMemEval dev histories (`01493427`, `031748ae`, `06878be2`, `06db6396`;
  192 sessions, 2.13M prompt tokens) completed cleanly in 2,640 s (44.0 min =
  **11.0 min/history**, 2.5× faster than single-history). All 4 packets were
  421–485 tokens (≤ 1,500), KV cache stayed at 22–32% (60% prefix hit rate),
  with 1 `length_stop` in 192 calls (0.5%).
- **Graphiti full-history probe (`s41r4j/dama-market-graphiti-read`):**
  v1 failed on Session 1 because `DEV` mode stripped `--structured-outputs-config`
  (`xgrammar disable_any_whitespace=True`), causing 4,096-token runaway JSON
  loops. Fixed in `writer_probe.py` and re-queued as v2 on `s41r4j`.
- **Pre-registered sealed protocol (Council 3–0 unanimous: Opus 5.5, Astra, Neon):**
  1. Exact 272 sealed LongMemEval-S holdout IDs (digest `c85adf4db1a7fb8e`),
     sealed P4 assistant reader (`Qwen/Qwen3.5-9B`, temp 0, thinking off,
     `max_new=400`, original date, `input_tokens <= 1500` o200k_base), dual
     judges (Qwen2.5-7B + Llama-3.1-8B) run separately after collection.
  2. Uniform `length_stop` rule across all methods: 1 bounded retry at
     `min(4096, max(64, 2 * max_tokens))` logged per history; if retry still
     hits `length`, keep adapter default and flag `retry_failed`.
  3. Compute allocation: run sealed Mem0 on free Kaggle dual-T4 (8-way,
     starting with Shard 0 `s0` = 8 histories on `anonymousus3r` to validate
     8-way KV headroom before scaling across both accounts = 0 Colab CU);
     reserve Colab A100 (172.92 CU) for ENGRAM first once Mem0 validates.

## 30 December — Sealed Mem0 (Method 3/9), LightMem GPU Parity, and Graphiti Diagnosis

- **Official Sealed Mem0 (`out/mem0.jsonl`, verified via `audit.py`, 0 Colab CU):**
  Completed all 272/272 sealed LongMemEval-S holdout histories across shards `s0`–`s6`
  on free Kaggle dual-T4 (`sealed_mem0.py`, 8-way concurrent, ~8.7 min/history),
  then dual-judged with Qwen2.5-7B + Llama-3.1-8B (`s41r4j/dama-market-judge-mem0`).
  - **Accuracy:** **60.11%** (Qwen 61.03%, Llama 59.19%, agreement 251/272 = 92.3%).
  - **DAMA v1 minus Mem0:** **+17.65 pp** (`95% CI [+11.58, +23.53]`).
    - `temporal-reasoning` (n=70): 77.1% vs 47.9% (**+29.3 pp**)
    - `single-session-assistant` (n=36): 91.7% vs 69.4% (**+22.2 pp**)
    - `multi-session` (n=109): 71.6% vs 56.4% (**+15.1 pp**)
    - `single-session-user` (n=47): 92.6% vs 85.1% (**+7.4 pp**)
    - `single-session-preference` (n=10): 30.0% vs 35.0% (-5.0 pp)
  - **Tokens & retries:** mean 506.8, median 488, max 1,151 (0 trimmed, all ≤ 1,500);
    bounded 2× writer retry recovered 65/70 length stops (5 failed).
- **LightMem GPU parity (`s41r4j/dama-market-lightmem-parity` v2):**
  Moving `LLMLingua-2` + `all-MiniLM-L6-v2` to T4 GPU (`--gpu-memory-utilization 0.83`,
  `--max-model-len 12288`) passed **5/5** dev histories with **5/5 exact same parsed
  answers**, 0 retries, and **1.49×** solo speedup (2,138 s → 1,432 s). Sealed
  LightMem `0..60` (4-way concurrent) is now running on `anonymousus3r` (0 Colab CU).
- **Graphiti JSON-collapse proof (`s41r4j/dama-market-graphiti-diag`):**
  On 2 real sessions of `0a995998`, Graphiti under `json_schema` + `xgrammar`
  (`disable_any_whitespace=True`) returned empty entity/edge arrays (`chars=25` /
  `chars=12`) on all 4 calls, extracting **0 nodes/edges** (`packet_tokens=6`).
  Without `disable_any_whitespace`, it hits 4,096-token runaway loops. Formally
  excluded under Qwen3.5-9B with measured evidence.

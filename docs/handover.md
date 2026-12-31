> **Current DAMA handoff (31 December 2026).** Start with [the 31 December handoff](next-agent-prompt.md) for verified status, standing rules, and the January execution plan. The material below is historical.

# DAMA handover

Start with the [21 December alignment review](ROADMAP.md#alignment-review-21-december) and [audit](making-of-dama.md#2026-12-21-audit). Frozen v1 is the reference. Arm B passed the warm single-reader dev gate. CPU scaling, correction handling and both held-out goals remain open. Use the roadmap for current priorities and the registered protocol for G2.

## Historical handover

Last updated **2026-10-23**, at checkpoint **L1.2**, **Level 2.0**, Level 3 on CPU and GPU, and the paper experiments in progress.
History lives in [making-of-dama.md](making-of-dama.md) (the changelog), open problems in [risk.md](risk.md), and
what "good" means in [4-pillars-of-dama.md](4-pillars-of-dama.md). This file only points to them.

## 1. What DAMA is
- **DAMA** (Dual Agent Memory Architecture) splits memory work between two parts:
  - a big **Primary LLM** that answers the user;
  - a small, fast **Memory Agent** beside it that decides what to store, update or forget, and pushes a compact memory packet to the Primary LLM.
- **4 pillars** ([details](4-pillars-of-dama.md)):
  1. speed (packet within ~100 ms on CPU);
  2. accuracy;
  3. context saving;
  4. multi-agent (one shared memory for many agents).
- **Bar to clear:** match or beat Mem0 / MemRouter on answer accuracy at lower cost. MemRouter: LoCoMo F1 52.0, p50 58 ms, needs a frozen 7B model on GPU. See [R11](risk.md#r11).
- **The architecture is not fixed.** Each run feeds the next: measure, find the biggest cause of misses, fix it, re-measure.

The Memory Agent is built in three tiers:

| Tier | What | Where it runs |
|---|---|---|
| 0 | Deterministic code (store, filters, packing) | always |
| 1 | Small learned scorers (`code/dama_train`) | read path + write path, CPU |
| 2 | LLM that rewrites the store into facts ("memory editor", idea only) | write path only, async; not built |

The work is split into three levels:

| Level | What | State |
|---|---|---|
| 1 | Tier-1 models trained, calibrated, exported to CPU | **Checkpoint L1.2** |
| 2 | DAMA Memory Agent (`code/dama_agent`: store, read/write paths, tools) | **Level 2.0 built and measured on LoCoMo** |
| 3 | End-to-end answer accuracy vs Mem0 / MemRouter | **First run done** with Qwen2.5-7B as answerer and judge |

## 2. What exists now

**Tier-1 models (L1.2)**, one CPU bundle that needs only `onnxruntime`:

| Model | Base | Job | Shipped as |
|---|---|---|---|
| Retriever | bge-small-en-v1.5, fine-tuned (dense-mined negatives, previous-turn keys) | first stage: top-k stored turns | int8 per-channel, 33 MB, 9 ms per query |
| Decision | ms-marco-MiniLM-L6 + 4 heads | `rel` rerank, `sal` store?, `need` memory?, `route` | int8, 22.5 MB |
| Op | nli-deberta-v3-xsmall, re-headed | ADD / UPDATE / DELETE / NOOP | **fp32**, 273 MB (int8 lost too much) |

**Level 2.0 + Level 3** (held-out LoCoMo conversations 7–9, 637 questions; [L2.0](making-of-dama.md#2026-10-22-l2-0), [L3](making-of-dama.md#2026-10-22-l3-0)):

| Pillar | Result |
|---|---|
| 1 Speed | read **14.5–20.5 ms p50 / 19–26 ms p95** on 4 vCPU, 0% late; write 54–93 ms p50 on CPU, 17 ms on GPU (after the reply) |
| 2 Accuracy | answer **F1 0.472 / J 0.563** (CPU runtime, packet 8), 0.490 / 0.598 (GPU runtime); 0.490 / 0.600 with a packet of 16; gold evidence only 0.531 / 0.680; full history 0.254 / 0.694 (90-question subset); no memory 0.000 |
| 3 Context saving | **513–539 tokens** per packet vs 25,728 of history (2.0%), with 2× the full history's F1 |
| 4 Multi-agent | 16 agents, shared questions: 21–34 ms p95 (dedup); 16 agents, different questions: 143–210 ms p95 on CPU, 400 ms on GPU ([R15](risk.md#r15)) |

F1 = LoCoMo token F1; J = Qwen2.5-7B as judge. Neither is directly comparable with Mem0 / MemRouter, which used other answering models and judges.

**Key findings so far:**
- The fine-tuned first stage carries the read path: all gold in top-8 went 0.548 (L1.0) → 0.672 (L1.1) → 0.750 (L1.2).
- **DAMA's packet gets 89% of the gold-evidence F1 with ~540 tokens**, and beats the full history on F1. On J it is ~5.5 points below the full history at 48× fewer tokens.
- **The `rel` rerank was removed from the read path:** it added 0 coverage and ~220 ms (at k = 8 its conformal threshold admitted every candidate).
- **The write path is the weakest part:** an LLM judge agrees with only 24% of its UPDATEs on LoCoMo, even though the op probes pass 24/24.

**Biggest open problems** (all in [risk.md](risk.md)):
- **Write path:** only 24% of UPDATEs judged right ([R5](risk.md#r5), [R6](risk.md#r6)).
- **Comparability:** no same-model comparison with Mem0 / MemRouter yet ([R11](risk.md#r11)).
- **Weak categories:** multi-hop, temporal and open-domain ([R8](risk.md#r8)).
- **Many agents asking different things at once** exceed 100 ms from 8 agents ([R15](risk.md#r15)).
- **Bundle size:** the op model ships at fp32, so the bundle is 279 MB ([R13](risk.md#r13)).

## 3. Where everything is

**Repo**

| Path | What |
|---|---|
| `code/dama_train/` | Tier-1 training pipeline (download → build → train-retriever → train-decision → train-ops → calibrate → export) |
| `code/dama_train/probes.py` | hand-written behaviour probes; never train on them |
| `code/dama_agent/` | Memory Agent (`store.py`, `agent.py`, `tools.py`, `fake.py`), GPU runtime (`gpu.py`), Level 2 evaluation (`eval_locomo.py`), Level 3 scoring (`answer.py`) |
| `experiments/v0_2026-10-22/` | the paper experiments (one script + Kaggle metadata + README); imports `code/` read-only |
| `code/notebooks/DAMA_train.ipynb` | the training notebook Kaggle runs (works on Colab too) |
| `code/kaggle/` | one folder per Kaggle item + `push.sh` / `publish_code.sh`; map in `code/kaggle/README.md` |
| `code/tests/` | `test_agent.py` (agent, fake Tier-1) and `test_answer.py` (scorer); no models needed |
| `code/README.md` | pipeline, CLI, runtime API, Level-2 usage |
| `docs/making-of-dama.md` | dated changelog + checkpoint table |
| `docs/risk.md` | risks R1–R14 with evidence and state |
| `docs/4-pillars-of-dama.md` | the 4 pillars, how each is measured, where we stand |

**Kaggle** (account `s41r4j`, phone-verified; all private; nothing is kept locally)

| Resource | Holds |
|---|---|
| Dataset **DAMA code** `s41r4j/dama-code` | the code, one version per change; its page is the project map |
| Model **DAMA Tier-1 Models** `s41r4j/dama-tier1` | `other/tier1` = CPU bundle + report + calibration + `CHECKPOINT.json` + code snapshot; `transformers/tier1-pytorch` = PyTorch weights. Version notes = label |
| Notebook **DAMA Tier1 Training** `dama-tier1-training` | Level 1, T4; one version per checkpoint with its full output; registers the checkpoint in the Model |
| Notebook **DAMA Evaluation** `dama-evaluation` | Levels 2 + 3, T4: Memory Agent with the CPU bundle and on GPU, then answer accuracy of both and the baselines; output `summary.json`, `l2/{cpu,gpu}/`, `l3/<stage>/` |
| Notebook **DAMA Paper v0** `dama-paper-v0` | the paper experiments (LoCoMo dev 0–3 / test 4–9); output `paper/` (report, per-question rows, LLM cache) + `dama_v0_results.zip` |

Checkpoint map ([live table](making-of-dama.md#checkpoints)):

| Checkpoint | Training notebook | Code | Model |
|---|---|---|---|
| L1.0 | v1 | v1 | — |
| L1.1 | v2 | v2 | v1 |
| **L1.2** | **v3** | **v3** | **v2** (bundle) / **v1** (PyTorch) |

Current evaluation: **DAMA Evaluation v4** (L1.2, CPU + GPU). The earlier separate notebooks (Agent Eval, Benchmark) were merged into it and deleted; their numbers are kept in the changelog.

## 4. How to continue

**Setup (once per machine)**
- Kaggle CLI in the repo root `.venv`; API token in `~/.kaggle/access_token` (chmod 600). Never commit it or paste it in chat.
- The local venv has torch + transformers but not onnxruntime.
  - Training code: test locally with tiny models up to `calibrate`.
  - Agent: `python code/tests/test_agent.py`, or `python -m dama_agent.eval_locomo --fake --locomo <file>`.

**A Tier-1 iteration (one checkpoint L1.x)**
1. Change the code. Set `CHECKPOINT = "L1.x"` in `code/dama_train/config.py` and `CHECKPOINT_NOTES` in the notebook's first cell.
2. Test locally (see above).
3. Run `code/kaggle/push.sh "L1.x: what changed"`. It publishes a code version, waits until it's ready, and runs the notebook on a T4. It runs server-side, so the browser can be closed (~35 min).
4. Watch with `.venv/bin/kaggle kernels status s41r4j/dama-tier1-training`, then read with `... kernels logs s41r4j/dama-tier1-training` (the log is available only after the run ends).
5. The notebook registers itself as a new Model version: check the log for `registered L1.x`.
6. Record it in `docs/making-of-dama.md` (entry + checkpoint row) and update `docs/risk.md`.

**A Level-2 + Level-3 run**
1. Change `code/dama_agent/`, then run `python code/tests/test_agent.py && python code/tests/test_answer.py`.
2. Publish with `code/kaggle/publish_code.sh "L2.x: what changed"`.
3. Pin the Model versions (bundle + PyTorch of the same checkpoint) in `code/kaggle/evaluation/kernel-metadata.json`.
4. Run `.venv/bin/kaggle kernels push -p code/kaggle/evaluation --accelerator NvidiaTeslaT4` (~40 min).
5. Read the log (`SUMMARY` at the end), then record the run in the changelog.

**The paper experiments:** see `experiments/v0_2026-10-22/README.md` (smoke mode first, then the full ~10 h run).

**Use a checkpoint anywhere (CPU):** `kagglehub.model_download("s41r4j/dama-tier1/other/tier1/<version>")`, then `dama_agent.load_tier1(<folder>)`.

## 5. Where to continue from (recommendation)
**Not decided yet; these are the options, in the order I'd take them.**
1. **Fix the write path ([R5](risk.md#r5), [R6](risk.md#r6)).** Only 24% of UPDATEs are right.
   - Use the 97 judged decisions in `write_check.jsonl` (Benchmark output) as real training and evaluation data for the op model.
   - Raise the UPDATE threshold, or require the same attribute, before superseding.
2. **Same-model comparison with Mem0 / MemRouter ([R11](risk.md#r11)):** run their published pipelines, or our packets, with the same answering model and judge (e.g. GPT-4o-mini through an API key as a Kaggle secret).
3. **Error buckets** (the feedback loop): attribute every wrong answer to gate skip / first-stage miss / budget cut / wrong UPDATE / answerer, so each next fix targets the largest cause.
4. **Multi-hop and temporal:** neighbour turns or a packet of 16 (+3.7 J for +500 tokens). Longer term, a Tier-2 "memory editor" that rewrites turns into short dated facts after each conversation (idea only, not approved).
5. **Pillar 4:** batch the query embeddings of simultaneous requests ([R15](risk.md#r15)).
6. **Housekeeping:** static int8 for the op model (279 MB → ~80 MB); drop `route: expand` (F1 0.18).

## 6. Gotchas learned the hard way
- **Kaggle needs a phone-verified account** for GPU and internet; otherwise it silently runs on CPU, offline.
- **Kaggle images ship `google.colab`.** Detect Kaggle first.
- **Kaggle unpacks attached zips**, so look for the unpacked folder, not the zip.
- **Right after a dataset upload, `datasets status` may still report the previous version.** `publish_code.sh` waits 30 s first.
- **Pick a T4.** The P100 isn't supported by current PyTorch builds.
- **Latency must be measured on real requests**, and on the CPU you will deploy on: 8 rerank pairs took 97 ms on a GPU session's CPU, 173–218 ms on a CPU-only session.
- **High test AUC can hide a shortcut.** `need` had AUC 0.999 and failed a plain question; keep the probes and never train on them.
- **Choose on calib, report on test.**
- **A reranker whose threshold admits every candidate only reorders them.** Check that a stage changes the output before paying for it.
- **One SQLite connection shared by threads corrupts reads.** Every store read goes through the lock.
- **Long prompts on a T4:** a 26k-token prefill made SDPA allocate the full attention matrix (107 GiB). Feed long prompts in chunks through the KV cache, and save results per step so a crash loses little.
- **Intermittent `CUDA error: unspecified launch failure`** on long-prompt decoding poisons the whole process. Run such work in a child process (the paper's B1 does this).
- **Batches of long prompts:** attention memory grows with batch × L² when padding is present; cap batches by L², not only by total tokens.
- **Unloading a model from the GPU needs `gc.collect()`;** `del` alone left both copies resident.
- **GPU is not automatically faster:** the small read models are no faster on GPU, and concurrent requests are slower there than on CPU.
- **Probes passing is not real-world accuracy:** op probes were 24/24 while only 24% of real UPDATEs were right.
- **Per-channel int8 breaks this DeBERTa export** (agreement 0.41) but helps the retriever. ONNX Runtime's transformer fusion failed on the TorchScript export.

## 7. Loose ends and decisions needed
- **Same-model comparison:** to compare with Mem0's numbers, pick their answering model / judge (GPT-4o-mini) and add its API key as a Kaggle secret.
- **Paper round 2: done** (2026-10-24): `experiments/v1_2026-10-24/` (report `paper/ROUND2_RESULTS_FOR_PAPER.md`; blind audit sheet + key in `paper/`; scorer `score_human_audit.py`). **Kaggle secrets only work in versions started from the website** (Save Version → Save & Run All); `kaggle kernels push` versions get `ConnectionError`. The script has `MODE = "judge"` (CPU: carry outputs forward, restore, DeepSeek grading, report) for that. Open: the team's 100-item hand check; LongMemEval gap to B3; 16-agent latency.
- **Paper experiments: done.** Notebook `dama-paper-v0` version 8 (2026-10-23 20:43 → 03:12 IST, 6.5 h, no errors) is the result of record. The report is at `experiments/v0_2026-10-22/paper/RESULTS_FOR_PAPER.md`, with two notes added after the run, marked as such; the full outputs and `dama_v0_results.zip` stay on Kaggle. Results and the run history (v1–v8) are in the [changelog](making-of-dama.md#2026-10-24-paper-v0). Version 6's partial report is in `paper_v6/`. The next experiment should address [R16](risk.md#r16). To rerun or extend:
  1. Status: `.venv/bin/kaggle kernels status s41r4j/dama-paper-v0` (COMPLETE / ERROR / RUNNING). Live progress while running: Kaggle's `GetKernelSessionLogsStream` API (kagglesdk `get_kernel_session_logs_stream`) streams the log; the CLI only gives logs after the end. To stop a run: kagglesdk `cancel_kernel_session` with the `scriptVersionId` from the version's URL as `kernel_session_id` (the CLI has no stop command), or kaggle.com → View Active Events → ⋮ → Stop Session.
  2. Log (only after it ends): `.venv/bin/kaggle kernels logs s41r4j/dama-paper-v0` (strip up to the first `[` before parsing JSON); the last line says `report written ... errors: ...`.
  3. Report only: `.venv/bin/kaggle kernels output s41r4j/dama-paper-v0 --file-pattern RESULTS_FOR_PAPER.md -p experiments/v0_2026-10-22/`.
  4. `pbcopy < experiments/v0_2026-10-22/paper/RESULTS_FOR_PAPER.md` (Kaggle keeps the `paper/` folder in the download), check with `pbpaste | head -5`, then report the char count, cost ($0, free Qwen on Kaggle) and zip path (`/kaggle/working/dama_v0_results.zip`, stays on Kaggle).
  5. Record the run in `docs/making-of-dama.md` (smoke runs, v5's OOM at B3000, v6) and update `docs/risk.md`.
  - If it ended with ERROR: read the log, fix `dama_paper_v0.py`, and push again. The new version reuses the cached LLM calls and Mem0 contexts from the previous one (`kernel_sources` points at itself). Do not push again while it is RUNNING: a new version would compete for the GPU quota, and the next version's output would become the "latest" one.
- **Git:** none of the Level-1 or Level-2 work is committed yet. The old `code/dama` package shows as deleted. Commit before anything else.
- **Old Kaggle account (`anonymousus3r`):** revoke its token on kaggle.com. Its private `dama-code` dataset and failed runs still exist; delete them by hand if wanted (deletion is permanent).
- **Notebook secret:** `KAGGLE_API_TOKEN` is attached to the training notebook but isn't needed (the built-in notebook login works). Remove it if you don't want the token stored on Kaggle.

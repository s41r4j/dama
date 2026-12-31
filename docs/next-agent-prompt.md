# DAMA handoff · 31 December 2026 (Asia/Kolkata)

## 1. Standing user rules and first turn

- **Workspace** `/Users/s41r4j/Documents/Codes/AI/DAMA`, branch `main`. Verified baseline HEAD `5d05e145984520c46a2ee89f65b740cb6c572b66`, clean and aligned with local `origin/main` before the handoff edits. With `.venv` active, `pytest code/tests -q` returned **265 passed, 1 NumPy warning**. Keep this checkout and its ignored experiment outputs. Avoid destructive resets or cleans. Limit Mac work to editing, orchestration, lightweight tests, and saved-result checks.
- **No DAMA jobs are running.** Both allowed Kaggle GPU meters showed **0.00 h remaining** and all three retained DAMA notebooks reported `COMPLETE`. Wait for **Saturday, 2 January 2027**, when the two accounts are due to regain **75 GPU hours** in total. Both quota API responses show `refreshAt=2027-01-02T00:00:00` without an offset. Confirm available balances before any push.
- **Only these two Kaggle accounts are authorized.** Set the selected account's token for each CLI call and keep credentials out of logs. **Never access `~/.kaggle_alt2` (`amaas27`).**

  | Account | Credential environment assignment | Weekly GPU quota | 31 Dec GPU remaining |
  | --- | --- | ---: | ---: |
  | `s41r4j` | `KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"` | 30 h | 0.00 h |
  | `anonymousus3r` | `KAGGLE_API_TOKEN="$(cat ~/.kaggle_alt/access_token)"` | 45 h | 0.00 h |

  The live CLI confirmed both totals. The 31 Dec Settings check recognized `anonymousus3r`'s Google AI Pro entitlement as Colab Pro, adding 15 h to the 30 h base. The 60 h tier requires Colab Pro+. These hours do not consume Colab CU. [Kaggle quota documentation](https://www.kaggle.com/docs/notebooks#increase-gpu-compute-with-colab-pro)
- **Compute and privacy.** Use free Kaggle CPU or dual-T4 GPU only. **0 Colab CU** for DAMA. The user reserves Colab for `humane_*`. Kaggle prompted for Persona ID verification for TPU v5e-8 on both accounts. The user declined for privacy. **Do not use TPU or ask for Persona verification.** Run query distillation on dual T4 in `fp16` after the reset and user approval. Keep notebooks, datasets, code, model assets, histories, and answer artifacts private.
- **Council and subagents.** Never use Antigravity Claude (`antigravity` / `claude-*`). The current High-effort Council is **Astra 6.3** (Chair, `codex` / `gpt-6.3-astra`), **Opus 5.6** (`claudeAgent` / `claude-opus-5-6`), and **Sol 6.2** (`codex` / `gpt-6.2-sol`). The prior budget vote below records its historical participants only.
- **Frozen v1 and holdout hygiene.** Never alter frozen v1 at `e9edee6d28c47cf46027d43ee6205c94ce5d01ee` (`e9edee6`, tag `dama-v1-freeze`). Never leak gold holdout text publicly or reuse an inspected holdout as independent v2 confirmation without transparent disclosure. Never read half B (odd indices) of `experiments/dama_v2_2026-12-24/step11_routes.json`. Keep FRAME, distillation, and quantization selection on dev.
- **First turn.** Verify `git status`, `git rev-parse HEAD`, the tests, and all local LightMem manifest entries. Report back before launching new GPU jobs unless the user explicitly says to go. Before any approved launch, check live quota and job status and report the estimate. Afterward, record actual hours, results, and failures in [making-of-dama.md](making-of-dama.md). Use [ROADMAP.md](ROADMAP.md) for the research record and this handoff for current instructions.

Run these lightweight checks from the repository root. The manifest check prints aggregate coverage only.

```bash
cd /Users/s41r4j/Documents/Codes/AI/DAMA
git status --short --branch
git rev-parse HEAD
git rev-parse 'dama-v1-freeze^{commit}'
source .venv/bin/activate
pytest code/tests -q
(cd experiments/dama_market_2026-12-24 && python - <<'PY'
import hashlib
import json
from pathlib import Path

from judge_sealed import load_ref

manifest = json.loads(Path("lightmem_272_manifest.json").read_text())
entries = manifest["files"]
paths = set(Path(".").glob("out_lightmem_s*/results/*.json"))
assert len(paths) == len(entries) == manifest["count"] == 272
assert {entry["qid"] for entry in entries} == set(load_ref())
assert manifest["split_digest"] == "c85adf4db1a7fb8e"
for entry in entries:
    path = Path(entry["shard"]) / "results" / f'{entry["qid"]}.json'
    paths.remove(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
assert not paths
print("LightMem: 272/272 IDs and SHA-256 hashes verified")
PY
)
```

## 2. Objectives, four pillars, and scoreboard

DAMA (Dual Agent Memory Architecture) stores scoped, versioned conversation turns outside the reader. It retrieves evidence and renders a small packet with dates, with generation off the memory read path. `DamaMemory` is standalone and `DamaHub` serves shared memory.

**Goal 1 passed.** Frozen v1 beat Full Context on the 272 paired LongMemEval-S holdout questions by **+8.1 pp** (95% CI **[+2.9, +13.2]**) while using **1.45%** of median full-context tokens. [Frozen comparison](making-of-dama.md#2026-12-23-g2)

| Pillar | Status |
| --- | --- |
| 1 · Context and token savings | **Passed.** 1.45% of full-context tokens with a strict **≤1,500 `o200k_base`** presented memory-packet cap. |
| 2 · Accuracy | **Goal 1 passed.** On dev, `adapt_gate` gained **+2.75 pp** overall on LME and **+4.5 pp** on the **LME knowledge-update** slice (83.97% → 88.46%). FRAME targets the reader bottleneck exposed by the **64%** of sealed LME errors with all evidence present (`evT`). |
| 3 · Solo CPU p95 ≤100 ms | **Close.** The `int8_rr_pc` GTE **encoder** benchmark reached **81.86 ms p95** and roughly **3× lower mean cosine error**. Integrated validation on the pinned dev workload is pending. |
| 4 · 16-reader distinct CPU p95 ≤239.4 ms | **Missed.** The integrated four-core result was **477.4 ms p95**. The 22-layer INT8 GTE encoder alone took **287.25 ms wall time** in a 16-query burst with `int8_rr_pc`. Test asymmetric query distillation with `ettin-encoder-32m` and the `gte6l` control on dual T4, then measure `DamaHub` again. |

### Goal 2 · LongMemEval-S sealed market comparison

**Open.** Use the original **272 IDs**, sorted, with split digest `c85adf4db1a7fb8e`. Baselines use the sealed P4 assistant reader **Qwen3.5-9B**, temperature 0, thinking off, original question date, and **≤1,500 `o200k_base` memory tokens**. Mean the binary judgments from **Qwen2.5-7B** and **Llama-3.1-8B** per item. Require complete ingestion, all IDs exactly once, budget compliance, nonempty outputs, and both valid labels. The registered primary comparison is against the equal-weight nine-baseline mean. Until a versioned amendment is approved, report individual paired comparisons and exclusions without averaging surviving arms.

Reproduced with [stats_report.py](../experiments/dama_market_2026-12-24/stats_report.py). Deltas, intervals, and wins/losses are DAMA minus the baseline.

| Arm | Accuracy | Δ pp | Paired 95% CI | W/L | Exact McNemar p | Mean / max tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DAMA v1 (`ua1500`) | **77.76%** | — | — | — | — | 1,488.8 / 1,500 |
| RAG (`Qwen3-Emb-0.6B`) | **74.45%** | +3.31 | [−1.10, +7.90] | 31/23 | 0.3409 | 1,487.9 / 1,500 |
| Vector (BGE-small) | **66.73%** | +11.03 | [+5.70, +16.54] | 50/19 | 0.0002444 | 1,487.9 / 1,500 |
| Mem0 legacy · **sensitivity only** | **60.11%** | +17.65 | [+11.58, +23.53] | 72/23 | 4.757e−07 | 506.8 / 1,151 |

- **Mem0.** Preserve `experiments/dama_market_2026-12-24/out/mem0.jsonl` as the legacy sensitivity slice. With `mem0ai==2.2.1`, the prompt template used the wall-clock year `2026`. Recounted **89/272** outputs containing that year, including **52/70** temporal-reasoning rows. The legacy runner used dataset session order without a chronological sort on **all 70/70 temporal-reasoning histories**. Rerun **all 272** as isolated `mem0_fixed`.
- **LightMem.** Generation is **272/272 complete locally**, just the **~25 min dual-judge run** remains. Verified **272 SHA-256 hashes and IDs** against the [manifest](../experiments/dama_market_2026-12-24/lightmem_272_manifest.json), with **47 / 93 / 54 / 78** in `out_lightmem_s0` through `s3`. Provenance records chronological order for all histories. The first shard was filtered to already chronological histories and the others used chronological sorting. **0 invalid, 0 trimmed, 0/272 `2026` dates** in reader outputs, **718.8 mean and 885 max tokens**. The manifest records the original notebook identifiers for provenance. Those retired notebooks were removed after collecting the results.
- **ENGRAM.** The private Kaggle staging smoke passed. [sealed_engram_kaggle.py](../experiments/dama_market_2026-12-24/sealed_engram_kaggle.py) sorts sessions, uses a shared FP32 CUDA `bge-small` encoder, writes atomic checkpoints, and supports `missing` resume. Episodic prompts use `s.date` and ingestion falls back to `s.date` if the inferred timestamp is absent. Code review found **0 wall-clock `datetime.now()` calls** in the ingestion path. Plan **~26.5 GPU h** for all 272 histories plus dual judging. Sealed ENGRAM generation and judging remain pending.

#### Four formal exclusions

Keep all four in the protocol accounting and document them in the paper. [Protocol and diagnostics](../experiments/dama_market_2026-12-24/README.md)

| Baseline | Reason |
| --- | --- |
| Graphiti (Zep) | Under Qwen3.5-9B `json_schema` with `xgrammar`, extraction collapsed to `{"extracted_entities":[]}` and `{"edges":[]}`. Four calls over two real sessions yielded **0 nodes and 0 edges**. |
| MemoryOS | Native `user_profile` alone required **2,116 tokens**, over the 1,500 cap. Record a budget exclusion. Never enter a 0% score. |
| A-Mem | Unbounded evolution JSON produced malformed outputs and full-history runs timed out on a multi-hour workload. Bounding the schema rescued a synthetic probe only. |
| MemRouter | The upstream repository at `2f06397672784522b844fbf5cc49c427377df812` was README-only. No usable inference code or weights were available. [Pinned upstream tree](https://github.com/SongW-SW/MemRouter/tree/2f06397672784522b844fbf5cc49c427377df812) |

## 3. Completed work and findings · 27–31 December

- **Closed v2 Steps 3–12.** Keep the established dev controls and do not reopen closed candidates. Step 11 timeline packets scored **+1.71 pp** (95% CI **[−0.20, +3.87]**) on the 53-item BEAM reader ceiling test and failed the **+15 pp** kill gate. Leave `timeline=False`. Step 12 `unified_dense=True` lost **39** complete LoCoMo packets (**255 → 216**). Keep BGE. [Experiment ledger](../experiments/dama_v2_2026-12-24/README.md)
- **Core runtime fixes (`cc8abc0`).** Fixed the degraded `_orig_idx` KeyError in `hub.py`, the stale `_n` race in `CudaIndex.maxsim` in `fast.py`, and empty `prepare_timeline()` and deleted-turn provenance in `ask()` in `memory.py`. Covered by [test_swarm_bugfixes.py](../code/tests/test_swarm_bugfixes.py). The LightMem, ENGRAM, and Mem0 runners now have chronological sorting with `_lme_date_key`, `assert found == len(wanted)` on sealed input, atomic `.tmp` result writes, error logging, and `missing` resume. LightMem and Mem0 capture per-history stderr and ENGRAM records per-history failure status.
- **LightMem stability (`e48c5d7`).** Limit to **≤2 workers per GPU** and set vLLM utilization to **0.79**. Shard `s3` finished **78/78** with the revised setup after prior dual-T4 OOMs.
- **Mem0 repair and Goal 2 audit (`45c844e`).** [`_patch_mem0_prompt_date`](../code/dmbm/systems/thirdparty.py) rewrites `- Today's date is YYYY-MM-DD.` per session in both `mem0.configs.prompts` and `mem0.memory.utils`. Added isolated `mem0_fixed` output and a five-history temporal dev gate, [date regression tests](../code/tests/test_mem0_date_fix.py), duplicate-ID rejection in [judge_sealed.py](../experiments/dama_market_2026-12-24/judge_sealed.py), the committed LightMem manifest, and the paired McNemar and bootstrap report.
- **Reader error forensics.** **39.0/60.5 (64%)** of frozen DAMA's sealed LME error mass and **21/23** of legacy Mem0's paired wins occurred with all evidence present in DAMA's packet. On **BEAM dev `adapt_gate`** the corresponding `evidence_all=True` error shares were **72.3%** for `contradiction_resolution`, **80.6%** for `temporal_reasoning`, and **91.1%** for `knowledge_update`. These were recomputed from saved packet flags and paired reader scores. The results motivate a rendering test on fixed retrieval.
- **FRAME rendering.** The earlier raw-JSONL experiment reported dropping **1,304 evidence lines across 609/748 packets**. The current script no longer contains that discarded renderer. The compact structured ledger (`date | speaker | exact words`), Chain-of-Note rule, and zero-token-overhead C3 chronological clustering were dry-run verified. The five arms are `base`, `c3`, `con_only`, `ledger_con`, and `c3_ledger_con`. All five dropped **0 lines** on **748 dev items** (218 LME + 530 BEAM). The ledger arms saved **120.0** mean memory tokens (**1,461.1 → 1,341.1**) with a **1,491** maximum. GPU reader and judge wiring is pending. [Dry-run script](../experiments/dama_v2_2026-12-24/frame_dev_sweep.py)
- **Non-VNNI Xeon INT8 benchmark.** Dynamic QInt8 at [the export site](../code/dama_model/fast.py#L67) showed errors consistent with int16 saturation on four-core AVX2 without VNNI. On **218 LME dev queries**, `reduce_range=True, per_channel=True` raised minimum token cosine **0.5074 → 0.8916** and mean cosine **0.9801 → 0.9934**. MaxSim top-1 rose to **99.54%**. Solo encoder p95 increased **0.33 ms** to **81.86 ms**. Keep these settings out of `fast.py` until end-to-end CPU recall on the **1,048-question dev** set is confirmed. [Benchmark artifact](../experiments/dama_v2_2026-12-24/out_int8_cpu_bench/int8_cpu_report.json)
- **Asymmetric query distillation.** Verified an exact **50,370-token** 1:1 token-to-ID map with **0 differences** between `lightonai/GTE-ModernColBERT-v1` and `jhu-clsp/ettin-encoder-32m` after adding the special tokens `["[Q] ", "[D] "]` to Ettin. The [reference notebook](../experiments/dama_v2_2026-12-24/tpu_distill_query.ipynb) is the design source for the headless GPU port. Hold document embeddings and the index fixed. The manual Kaggle notebook attempt ran on CPU and stopped at `ModuleNotFoundError: torch_xla`. It did not train a student.
- **Kaggle cleanup complete.** Cleanup reported **240** retired `dama-*` notebooks deleted in the bulk pass (90 on `s41r4j`, 150 on `anonymousus3r`), then separately removed `anonymousus3r/dama-stage-2-index-profile`. Nine retired DAMA datasets were scheduled for deletion. The final authenticated inventory verified **only** the following DAMA assets remain.

  | Asset | Retained refs |
  | --- | --- |
  | Notebooks, all `COMPLETE` | `anonymousus3r/dama-v2-calib-cpu`, `anonymousus3r/dama-stage-2-cpu-reader`, `anonymousus3r/dama-stage-2-dev-index` |
  | Datasets | `anonymousus3r/dama-stage1b-beam-inputs`, `s41r4j/dama-fast-gte-model` |

## 4. Saturday 2 January · five-stage execution playbook

The **75 h** allocation below follows the unanimous prior Council decision by Astra 6.3 (Chair), Opus 5.5, and Neon. Use the current Council lineup for new work. Times are GPU-hour estimates unless measured. Each account has a separate meter. The table gives an initial allocation that fits both caps, with **1.0 h** headroom on `s41r4j` and **3.5 h** on `anonymousus3r`. Recheck both meters between shards. Keep enough quota for the judges before allocating any distillation time.

| Stage | Work | Initial account | Budget |
| --- | --- | --- | ---: |
| 1 | LightMem dual judge | `s41r4j` | 0.5 h |
| 2 | `mem0_fixed` dev5 validation | `s41r4j` | 0.5 h |
| 3 | ENGRAM 272 + judge and `mem0_fixed` 272 + judge, concurrently across accounts | `s41r4j` for ENGRAM, `anonymousus3r` for `mem0_fixed` | 26.5 h + 41.5 h |
| 4 | Five-arm FRAME dev reader and dual judge | `s41r4j` if staged with authorized sources and quota permits | 1.5 h |
| 5 | Buffer and follow-up | Within each account's remaining quota | 4.5 h total |

After user approval and the quota reset, activate `.venv` in the repo root and set `MARKET=experiments/dama_market_2026-12-24` and `V2=experiments/dama_v2_2026-12-24` for the examples below. A `stage` or shard preparation command writes a local directory. Read its `kernel-metadata.json` for the exact slug and confirm the private dual-T4 metadata and credentials before pushing. Use the selected account's token for `kaggle kernels push -p "$stage_dir"`, `kaggle kernels status "$slug"`, and `kaggle kernels output "$slug" -p "$output_dir"`. If needed, the installed CLI is `.venv/bin/kaggle`.

1. **Seal LightMem.** Stage with `python "$MARKET/judge_sealed.py" stage lightmem s41r4j`. Push the private `s41r4j/dama-market-judge-lightmem` worker. Retrieve `labels.json` into `$MARKET/out_judge_lightmem/`, then run `python "$MARKET/judge_sealed.py" verify lightmem` and `python "$MARKET/stats_report.py"`. Check all 272 IDs and digests. This was called **method 4/9** in the run plan, counting the legacy Mem0 sensitivity run. It will provide the third usable baseline alongside RAG and Vector until corrected Mem0 and ENGRAM finish.

2. **Pass the five-history Mem0 dev gate.** Stage with `python "$MARKET/sealed_mem0.py" s41r4j dev5`. Push `s41r4j/dama-market-mem0-fixed-dev5` and collect into `$MARKET/out_mem0_fixed_dev5/`. Require **5/5** complete histories, **0/5** reader outputs with `2026` dates, `session_date_prompt=true`, and `patched_dates_count == sessions` on each history. Check nonempty answers and packet budget. Stop before full Mem0 if any check fails. Keep dev outputs outside the sealed `out_mem0_fixed_s*` directories.

3. **Complete ENGRAM and corrected Mem0, with no duplicate shards.** Start ENGRAM independently of the Mem0 dev gate. Start sealed `mem0_fixed` only once the gate passes. Use distinct shard names, keep a record of allocated IDs, and retrieve each shard's output before staging the next shard of that method. For example, the first local bundle for each method can be staged with:

   ```bash
   python "$MARKET/sealed_engram_kaggle.py" s41r4j missing s0 68 4
   python "$MARKET/sealed_mem0.py" anonymousus3r missing s0 55 0 8
   ```

   Download into `$MARKET/out_engram_s0/` and `$MARKET/out_mem0_fixed_s0/`, respectively, with `results/*.json` inside each. Increment the shard name and select the next valid missing slice. ENGRAM `missing` always takes the first incomplete IDs and has no offset argument. For simultaneous ENGRAM shards of the same method, use disjoint sorted-ID ranges with `<account> <shard> <start> <end> [workers]` or stage preassigned explicit IDs. Mem0 `missing <shard> [limit] [offset] [workers]` accepts offsets over the same missing-set snapshot. Avoid moving offsets while outputs are being collected. Tune shard limits to keep session runtimes within Kaggle limits. The **40.67 h** measured for Mem0 was the sum of legacy generation shard wall times. Use **~41.5 h** as a planning estimate for the corrected arm with its judge and verify actual usage.

   For each method with all 272 validated results, run `python "$MARKET/judge_sealed.py" stage <method> <account>` using `engram` or `mem0_fixed`. Collect its labels into `$MARKET/out_judge_<method>/labels.json` and run `python "$MARKET/judge_sealed.py" verify <method>`. Then rerun `stats_report.py`. The resulting **six-arm main table** contains DAMA and five eligible baselines. Keep `out/mem0.jsonl` alongside it as a separately labeled sensitivity result.

4. **Run the zero-drop FRAME dev sweep.** `python "$V2/frame_dev_sweep.py"` currently executes the local dry run regardless of arguments. Finish and smoke-test the Kaggle runner before submission. Reuse the reader pipeline from [pack_v2_step3_reader.py](../experiments/dama_v2_2026-12-24/pack_v2_step3_reader.py) with `$V2/out_calib_cpu/calib_cpu.json.gz` and the retained Stage 2 sources. The old packer's default owner and retired references require explicit replacement for FRAME. Bundle the needed local inputs for `s41r4j` or run FRAME on `anonymousus3r` with the retained private sources. If FRAME moves, the planned headroom becomes 2.5 h on `s41r4j` and 2.0 h on `anonymousus3r`. Keep the original retrieval fixed, enforce the memory-packet cap and zero drops, reuse exact prompt matches, and dual-judge changed prompts. The dry run enumerated **2,763 distinct non-base (benchmark, ID, prompt hash) rows** before excluding any prompts matched by baseline or cached judgments. Report paired dev deltas and do not use the sealed holdout to choose the renderer.

5. **Use the ~4.5 h reserve only after protecting Stages 1–4.** Port `$V2/tpu_distill_query.ipynb` to `$V2/gpu_distill_query.py` for headless dual-T4 `fp16` and run the `gte6l` control plus `ettin32m_10l` and `ettin32m_6l` candidates at **~1.5 h each**. Carry any run without funded account headroom into the next week. Validate `int8_rr_pc` and the distilled student on the **1,048 pinned dev questions** for recall and packet parity, solo integrated CPU p95, and 16-reader `DamaHub` p95. On the paper side, version the Goal 2 protocol amendment, run a **~30-item human judge spot-check**, and report sensitivity imputation for the four exclusions. Update [DAMA_paper_draft.md](paper-draft-2/DAMA_paper_draft.md) with measured outcomes and limitations. Tag `dama-v2` after the applicable validation and release decision.

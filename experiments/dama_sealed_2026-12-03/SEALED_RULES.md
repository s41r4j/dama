# Rules and predictions for the sealed confirmation run (approved 2026-12-04)

**Status: approved by the user on 2026-12-04** (the fixed order of section 2). It becomes binding when it is committed under the freeze tag `dama-v1-freeze` (11–12 Dec), before any sealed row is read. Until then only harness details may change, and each change is logged here. Every number below comes from dev; no sealed row has been read.

## 1. What runs

| set | questions | kernels | limit |
|---|---|---|---|
| LongMemEval-S holdout | 282 | `dama_sealed_lme.py`: `split="holdout"`, `unseal="dama-v1-freeze"` | `limit_h` 8 |
| BEAM-1M | 700 (35 conversations) | `dama_sealed_beam.py`, split in two by conversation: `1M:0-17` (360) and `1M:18-34` (340), `unseal="dama-v1-freeze"` | `limit_h` 9 each |

- **Arms:** `ua1500` (DAMA, the shipped model), `dense1500`, `rrf1500` (pool order), `rag1500` (raw-history RAG), `ce0_1500` (untrained base reranker). On BEAM each name has the suffix `_nosum`.
- **BEAM reading order:** the order above, so the two primary pairs are read first. This changes `CONFIG["arms"]` from the rehearsal's order, which put pool order before dense.
- **Unchanged from the dress rehearsal:**
  - the reader (Qwen3.5-9B, P4, thinking off, temperature 0);
  - the judges (Qwen2.5-7B and Llama-3.1-8B);
  - the 1,500-token packet;
  - Rule R;
  - the seed-13 question order;
  - the time checks.
- **The code is the commit under the freeze tag.** The kernels' only differences from the rehearsal copies are split/spec, `unseal`, `limit_h` and the arm order.

## 2. Primary claims: fixed order

**Metric.** DAMA minus the arm, per question:
- on LongMemEval: `correct_mean`, the mean of the two judges' yes/no labels;
- on BEAM: `score`, the mean of the two judges' BEAM scores.

The 982 questions are pooled by question. The interval is a 95% paired bootstrap (10,000 resamples, seed 0, percentile). Only questions that both arms answered are paired.

| step | claim | passes if | prediction (dev; BEAM-1M by trend / flat) | pass chance |
|---|---|---|---|---|
| **H1** | DAMA beats dense retrieval | the pooled interval lies above 0 | +5.3 / +5.8 | about 0.95 |
| **H2** | DAMA beats its own pool order (the selector adds value) | **H1 passes**, and the pooled interval lies above 0 | +2.1 / +2.9 | about 0.52–0.72 |

- **H2 is tested only if H1 passes.** Testing in a fixed order keeps the overall error rate at 5% without any correction.
- **If H1 fails, neither claim is made.** If H1 passes and H2 fails, the claim is "DAMA beats dense retrieval; the selector's gain over its own pool is not confirmed."
- **How the predictions are built:**
  - The trend extends the BEAM-100K → BEAM-500K dev change to 1M, linear in log history length (`README.md`, BEAM-100K section).
  - Flat assumes 1M equals 500K.
  - LongMemEval uses the 218 dev questions.

## 3. Secondary results (reported, with intervals, not claimed as confirmed)

| result | prediction (dev) |
|---|---|
| DAMA minus RAG, pooled | +1.8 (trend) / +2.3 (flat) |
| DAMA minus untrained reranker, pooled | about −0.4, a tie or a small loss. It is reported as a limitation: on BEAM, training does not beat the reranker it started from. |
| Each pair per benchmark (LongMemEval holdout; BEAM-1M) | LongMemEval: pool order +7.6, RAG +3.7, dense +10.8, reranker +2.8. BEAM-1M (trend): pool order about 0, RAG +1.1, dense +3.1, reranker −1.7. |
| **Scale:** BEAM-1M DAMA minus pool order | at most +1.0, predicted about 0. Together with 100K (+3.5) and 500K (+1.0), this reports the selector's gain shrinking with history length. |
| **Absolute accuracy** | DAMA on the LongMemEval holdout about 81 (dev 81.2; ±4 expected). DAMA on BEAM-1M about 46 (dev 500K 46.5, 100K 48.0). |

- **Per judge:** both judges are reported separately for every pair.
- **DeepSeek (third judge, LongMemEval only):**
  - Model `deepseek-flash`, run locally on the downloaded holdout rows, off-peak.
  - It uses the same LongMemEval yes/no prompt, on the arms `ua1500`, `dense1500` and `rrf1500`: 846 calls, about USD 0.07.
  - Code cap USD 0.20, inside the USD 1.00 total (`experiments/DEEPSEEK_SPEND.md`).
  - Reported: H1 and H2 on LongMemEval under DeepSeek alone, plus its agreement with each open judge.
  - It is not run on BEAM, where about 10,000 rubric calls would cost about USD 1.3, over the cap.
  - The key was checked on 2026-12-04 with one call.
- **Stronger judge:** the 14B judge check on dev (`../dama_judge14_2026-12-04/`) is cited as the judge-sensitivity result. It is not rerun on sealed rows.

## 4. Running rules

- **Rerun rule:** a crash or harness bug found before any answer is read may be fixed and rerun, and the fix is logged. Nothing is rerun after any result has been seen.
- **An arm cut by time** reads a fixed, pre-shuffled subset. Pairs use only questions both arms answered, and the count is reported.
- **If a primary arm is missing entirely,** its claim is not tested, and that is reported as such.
- **No analysis of sealed rows** beyond these tables.
- **The LoCoMo test set is used up** (two prior runs) and is not run.

## Change log (harness details only)

- **2026-12-08: sealed kernels built, not pushed.**
  - `k_sealed_lme/` (anonymousus3r): `split="holdout"`, `unseal`; EXPECT stays empty.
  - `k_sealed_1m_a/` (s41r4j, 1M:0-17) and `k_sealed_1m_b/` (anonymousus3r, 1M:18-34): `limit_h` 9, arms in section 1's order, `unseal`.
  - Each differs from `dama_sealed_lme.py` / `dama_sealed_beam.py` only in its CONFIG line(s).
- **2026-12-08: the DeepSeek judge is `sealed_dsjudge.py`** (local run, cap USD 0.20, refuses peak hours). It uses LongMemEval's own yes/no prompt, taken verbatim from v1 by source, and resumes without paying twice. It was dry-run on the dev rows (654 rows, about USD 0.02 off-peak).
- **Freeze note:** the repository's `.gitignore` excludes `.md` files under `experiments/`. This file must be added with `git add -f` in the freeze commit, so the rules are inside the tagged commit.
- **2026-12-08: the DeepSeek judge passed a live test** on 6 dev rows (6/6 replies parsed, USD 0.00014).
- **2026-12-09: frozen.** The user approved the freeze on 9 Dec, ahead of the 12 Dec date, because no change was left to make. This file and the kernels above are committed under the tag `dama-v1-freeze`. No sealed row has been read.
- **2026-12-09, after the tag: the holdout count guard was wrong (282; the split gives 272).**
  - The LongMemEval kernel stopped 0.4 min in, at its own guard: "holdout has 272 questions, not 282". Only question IDs and splits had been computed; no holdout question, history or answer was read, and nothing was run.
  - **272 is the holdout `lme_splits` (the tagged code) defines:** 500 − 218 dev − 9 `_abs` siblings of dev questions − 1 question whose answer session sits in a dev history. The 2026-10-30 v2b record shows the same counts. "282" in section 1 was 500 − 218, missing the two exclusions.
  - The fix changes only the guard's number and two docstrings, in `dama_sealed_lme.py` and `k_sealed_lme/`. The question set, arms, order and analysis are unchanged. The pooled total for H1 and H2 is 272 + 700 = 972.
  - Relaunched as kernel version 2.
  - **Disclosure:** the LongMemEval holdout is not untouched. Two earlier systems were scored on it: v2 (28 Oct, 7B reader) and v2b (30 Oct, "second use"; DeepSeek judge). That was before DamaMemory existed. Since then, DAMA's choices were made on dev only, but the paper must say the holdout was used twice before. BEAM-1M has never been run.
- **2026-12-10: results** (analysis as in section 2, saved in `sealed_analysis.txt`). All 3 kernels finished with no errors and no arm cut by time (n 272 + 700).
  - **H1 passes:** +5.4 [+3.2, +7.8].
  - **H2 passes:** +3.6 [+1.6, +5.7].
  - BEAM-1M DAMA minus pool order: +0.4 [−1.7, +2.4].

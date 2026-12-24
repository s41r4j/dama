# G2: DAMA against full context on the LongMemEval holdout (rules written 2026-12-13, before any holdout full-context read)

Goal 1 (docs/4-pillars-of-dama.md): DAMA plus the reader must beat the same reader on the whole conversation, while
reading far fewer tokens.

## What is compared

- **DAMA v1:** the frozen sealed-run rows `../dama_sealed_2026-12-03/out_sealed_lme/sealed_lme_holdout_ua1500.jsonl`
  (272 questions, run 9 Dec 2026; mean 77.8). These rows are not rerun.
- **Full context:** `dama_fullctx_lme.py` with `split = holdout` and `prereg = G2`. The reader gets every turn of the
  history (Rule R ids, time notes, date order). Everything else is unchanged: same P4 "assistant" rules, CURRENT DATE,
  Qwen3.5-9B with thinking off, temperature 0, `max_len` 163,840, conc 1.
- **Judges:** Qwen2.5-7B and Llama-3.1-8B. Measure: `correct_mean`, as in the sealed run.

## Hypothesis and test

- **G2:** mean(DAMA − full) > 0 on the 272 holdout questions (paired by qid).
- **Test:** paired bootstrap, 10,000 resamples, seed 0. PASS if the lower end of the two-sided 95% interval is above 0.
- **One primary test**, with no subsets and no other measures deciding.

## Run

- 7 shards (`shard i/7`, about 39 questions each, ~8 GPU h each), on both Kaggle accounts.
- Settings: conc 1, `limit_h` 11.5, `reader_by_h` 10.6.
- A shard that stops early (time or error) is rerun with the same config. Its read rows are cached by the reader's
  request cache.
- Empty answers count as wrong, and their number is reported. G1 dev (40 questions, conc 1) had none.

## Analysis

- G2 is tested only when all 272 questions are read.
- If the deadline (1 Jan 2027) prevents that, the result is reported as **incomplete**:
  - the n that was read,
  - the paired difference on those questions,
  - no PASS or FAIL.

## Also reported (not deciding)

- Tokens read: DAMA ≤ 1,500 against the whole history (o200k).
- Per question type.
- Seconds per question.
- The DeepSeek-judge check on both arms, if the USD 1.00 ledger allows.

## Development evidence behind the hypothesis

- **G1 dev** (seed-0 sample of 40 of the 218 dev questions):
  - full 66.2, DAMA 75.0;
  - DAMA − full +8.8 [0.0, +18.8], paired SD 0.314.
  - At that SD, 272 questions give a 95% half-width of about 3.7 points.
- **G0** (probe of 8 at conc 4) is not used: 3 answers were empty because of a client timeout.

## Disclosure

The LME holdout had earlier uses: v2 (28 Oct) and v2b (30 Oct) before DAMA, and the sealed run (9 Dec). None of
them read full context.

## Change log

- 15 Dec: a shard may run in parts (`part "a/b"` takes every b-th question of the shard, from a) to use leftover quota
  before the 19 Dec reset. Same questions, reader and judges; only the time guards are lowered to fit the quota.
  Analysis unchanged (rows are joined by question id).
- 15 Dec: `part "a,c/b"` takes the union of parts a and c (one run for the rest of a shard). Post-reset plan:
  s41r4j shard 4, shard 3 parts 1,2,3/4, shard 6 part 0/2; anonymousus3r shard 0 part 1/2, shard 5, shard 6 part 1/2.

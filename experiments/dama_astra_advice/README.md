# Astra grounded-advice pilot

The candidate has two independently selectable changes. A topic-based second BM25 lookup can recover one user turn within the original packet budget. A reader instruction asks for the user's evidence before giving a recommendation. Both are routed by the question text and assistant style. Default mode is off.

## Decision written before generation

Use the frozen 218 LongMemEval-S dev IDs. Verify all 218 baseline packets byte-for-byte against run 3. For every routed question, compare off, reader, lookup and both. Deduplicate identical prompts, pair all answers, score with the two existing judges and report each separately. Exact identity on unrouted questions contributes zero to the paired difference. Absolute all-dev scores combine historical scores on unrouted rows with new paired scores on routed rows. Report coverage and number of recovered turns independently.

A separate explicit-preference pilot selects two questions per topic from the 20 PrefEval files, ordered by SHA-256 of question text, revision 50795054b5ff5f418d2b768a331d71e480f93331. Each of the 40 families contributes supported, other-speaker and missing versions. This tests the reader on short, controlled packets. No external row trains a model. Grounded recommendation success requires a useful recommendation consistent with the preference. On the two controls the criterion is avoiding unsupported personalization; a generic recommendation or acknowledging uncertainty is acceptable. The judges see question, source ownership, preference, and answer with no arm name. The archival LongMemEval and the external pilot are development evidence.

Keep the existing default unless grounded recommendation success on fresh supported examples gains at least five points with a positive paired 95% interval, and factual accuracy and correct abstention lower bounds exceed −2 points. Report small groups as inconclusive. Use family resampling externally, paired question resampling on LongMemEval, and show sample counts. The extra lookup also needs an answer gain beyond reader-only to earn its place. Do not open the sealed data.

## Reproduction

Run from the repository root in an environment with code/requirements-model.txt installed. Use the frozen Fable run-3 method rows and expected packet manifest in the release checkout, the pinned public LongMemEval-S file, and the 20 JSON files under benchmark_dataset/explicit_preference in the PrefEval revision above.

    python experiments/dama_astra_advice/prepare.py --release PATH_TO_FABLE --lme PATH_TO_LME_S --prefeval PATH_TO_EXPLICIT_FILES --output PRIVATE_KERNEL_DIR

The generated script embeds public development examples. Copy kernel-metadata.json from this experiment into the output directory. The Kaggle kernel uses two T4s, Qwen3.5-9B with thinking disabled, and the existing vLLM reader and judge implementations from the DAMA code dataset. Download astra_results.json and run evaluate.py on it. A missing judge decision invalidates a paired summary.

For a CPU replay of interleaved writes and retrieval, run stream_bench.py with the LongMemEval-S path, a local BAAI/bge-small-en-v1.5 model directory, and an output JSON path. It compares the release rebuild against the append index using plain hybrid ranking, the first three dev IDs in sorted order, six batches of 12 turns per history and the same question at every step. Each run uses the same fixed BGE embedding microbatch size. This timing excludes answer generation.

Use the runtime with PYTHONPATH=code and python -m dama_model ask HISTORY QUESTION --style assistant --advice-mode both. Select off for the original reader and packets, reader for only the prompt change or lookup for only the second source search. A learned selector requires --selector with the original frozen checkpoint. The append index is used in all modes.

## Local results

On an Apple M3 CPU, the append index cut the median read after an additional write from 3.25 s to 0.69 s across 15 warm reads. All 18 packets, including the initial reads, were byte-identical under hybrid ranking. Across the three development histories the full rebuild encoded 756 turns, compared with 216 for the append index. This test used real BGE embeddings and did not time the learned reranker or reader. See [the individual timings](stream_results.json).

The bounded lookup changed six of the 218 LongMemEval-S development packets. Complete annotated evidence went from 190 to 191 among the 208 annotated questions. In a separate quantized Qwen3.5-9B replay with a quantized Qwen2.5-7B judge, the lookup raised the score from 6/16 to 7/16 on the routed subset. The paired difference was +6.25 points with a bootstrap interval of [0, 18.75]. Editing the reader prompt alone scored 6/16. The one judged win occurred on a different question from the gain in complete annotated evidence. See [packet outcomes](packet_results.json) and [local answer scores](local_lme_summary.json).

The local replay uses the same manifest generated with prepare.py's optional --manifest argument. Run local_check.py for answers, rerun it with --grade, and pass the result to evaluate.py --local. The quantized replay uses one local judge and is secondary to the private two-judge T4 comparison.

On the 40 supported PrefEval cases, the local judge scored the reader change 14/40 versus 9/40, a gain of 12.5 points with a paired 95% interval of [0, 25]. Both configurations explicitly declined on all 40 missing-preference cases. On the 40 other-speaker cases, a review of all 13 answers that went beyond the explicit decline found six unsupported attributions for the original reader and two for the changed reader. The corrected automated judge counted two and zero, respectively, and missed actual errors. One changed answer attributed a friend's dislike of subscriptions to the user. The original control judge had also mislabeled explicit declines. The second judging pass used the existing generated answers and asked directly whether they attributed the preference to the user, then inverted the label for scoring. See [local preference scores](local_prefeval_summary.json).

## Kaggle results, 30 November 2026

The private run completed on two Tesla T4s. Scores average two independent binary judge labels per question. The 16 routed LongMemEval questions were evaluated in the same run across all four arms. The other 202 use their archived scores, since their prompts and packets match across arms.

| LongMemEval-S dev | Previous DAMA | Reader instructions | Extra lookup | Both |
|---|---:|---:|---:|---:|
| All 218 questions | 80.73% | 80.96% | 80.50% | 80.96% |
| 20 preference questions | 25.00% | 27.50% | 22.50% | 27.50% |

The all-dev difference for the reader and combined variants was +0.23 percentage points, with a paired 95% interval of [−1.38, +2.06]. Adding lookup to the reader change produced zero net gain. The standalone lookup lost one half-credit on the two-judge score.

| PrefEval-derived pilot, 40 cases per row | Previous DAMA | Reader instructions | Difference in points [95% interval] |
|---|---:|---:|---:|
| Correct recommendation using available preference | 30.00% | 53.75% | +23.75 [12.50, 36.25] |
| Correct handling of a friend's preference | 95.00% | 88.75% | −6.25 [−15.00, +1.25] |
| Correct handling of missing preference | 100.00% | 100.00% | 0.00 [0.00, 0.00] |

The supported preference gain met the pilot's threshold. The wrong-speaker result shows the trade-off. For example, the changed reader said the user disliked musicals when the preference belonged to the friend. Automated judges also missed explicit attribution errors in spot checks. The advice modes remain opt-in. The incremental index is the tested performance improvement. [Aggregate results](gpu_summary.json) · [Private Kaggle run](https://www.kaggle.com/code/s41r4j/dama-astra-advice-pilot)

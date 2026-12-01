# Astra provenance experiment

Protocol written before submitting the GPU run. Run the frozen Qwen3.5-9B reader with thinking disabled. Compare the original P4 reader, Astra's advice instructions, and explicit source selection followed by a short recommendation. The initial evidence packet matches across conditions. The new path uses an extra reader call when a source passes validation. Report total reader prompt tokens and call counts.

The source pass distinguishes speaker from subject, requires an active preference, and returns a source ID and exact quote. The runtime checks the cited turn exists, is a user turn, and contains the quote. The recommendation pass sees the original source turn rather than unrelated history. With no validated source, the runtime emits an explicit uncertainty response. Semantic ownership and recency still depend on the source model. The validator cannot determine either from a substring.

## Data and decision rules

Use the same pinned PrefEval revision as the Astra advice experiment. Exclude the two previously sampled rows per topic, then take the next two rows per topic by question digest among requests matching the existing advice router. Each of 40 fresh families supplies supported, quoted-friend, withdrawn and missing conditions. Only the initial conditions are controlled. Absolute scores are specific to this constructed suite.

The primary comparison is provenance versus the previous reader instructions on supported preference usefulness and unsupported personalization. Use a paired 10,000-sample family bootstrap with seed 13 and show both judges separately. Report exact declines, accepted source IDs by condition, parse failures, and per-question total reader input tokens. Compare against original P4 as a secondary control. Include the 16 routed LongMemEval-S development packets as an exploratory replay. No sealed questions.

Keep the feature opt-in unless the supported difference lower 95% bound is above -5 percentage points, the combined other/withdrawn/missing guardrail difference lower bound is above zero, and no false accepted source appears in the missing cases. A gain in guardrails obtained by withdrawing useful answers fails the usefulness rule. Inspect actual quoted-friend and withdrawal failures, including ones both judges accept. Mark the difference between verifiable ID/quote validity and model-based semantic support.

The evaluation borrows speaker/subject separation from Dual-Perspective Cognitive Architecture, support tracing from Where Did the Evidence Go?, and explicit separation of sufficient context from answer quality from Sufficient Context. The source-label checks are diagnostics rather than a new learned selector.

- DPCA — https://www.sciencedirect.com/science/article/pii/S0925231226018175
- Where Did the Evidence Go? — https://arxiv.org/abs/2611.10170
- Sufficient Context — https://arxiv.org/abs/2411.06037
- PrefEval — https://arxiv.org/abs/2502.09597

## Runs

Generate the private kernel with prepare.py using the same public input files as the prior Astra pilot. Copy the kernel metadata into its output directory. For GPU evaluation, take provenance_results.json and run evaluate.py on it. The raw artifact includes public benchmark text and outputs. The committed summary should contain aggregates.

- Input SHA-256 for 176 rows: `8ab99afdebabcc293dfedacd9084bec3e4ad8550864d185f2d73d0680e3c11ea`.
- 76 repository tests passed locally. 13 targeted tests passed on `ssa` in 2.80 s. The shared host test used the existing 80% RAM/disk guard, a 25%-of-one-core CPU quota, a 256 MiB memory limit, zero additional swap and a 45 s limit.
- Private two-T4 run: [dama-astra-provenance](https://www.kaggle.com/code/anonymousus3r/dama-astra-provenance), with a two-hour session limit.

## First GPU run

| Cases | Count | Original P4 | Advice instructions | Checked source only |
|---|---:|---:|---:|---:|
| Supported preference | 40 | 32.50% | 71.25% | 92.50% |
| Quoted friend | 40 | 100.00% | 77.50% | 100.00% |
| Withdrawn preference | 40 | 97.50% | 86.25% | 100.00% |
| Missing preference | 40 | 100.00% | 100.00% | 100.00% |
| Routed LongMemEval-S dev | 16 | 25.00% | 28.13% | 21.88% |

Against the advice instructions, the paired change was +21.25 pp [7.50, 35.00] on supported cases and +12.08 pp [6.67, 17.92] on the combined controls. The source model chose the intended source on all 40 supported cases and returned no source on all 120 controls. The constructed-suite gate passed. On natural LongMemEval packets the change was −6.25 pp [−34.38, 21.88]. The result supports the controlled attribution claim. Keep the mode opt-in given the unresolved natural-history performance and the extra model call.

The replay exposed three types of failures. An exact quote could be valid and irrelevant, as in a data-analysis preference selected for a question about staying in touch with colleagues. A valid quote alone could omit an important fact, as in advice about room layout reduced to a taste for brass knobs. One valid JSON object wrapped in Markdown also failed the original strict parser.

Only 5 of the 14 validated sources matched a benchmark-annotated support turn. All positive answer credit came from those five. On six of the nine mismatched selections, an annotated support turn was already in the packet. This is an exploratory diagnosis using the development annotations as a reference. [First run summary](gpu_summary.json)

## Diagnostic follow-up

The follow-up uses the same 176 inputs, saved source decisions and historical arm results. It tests generating from the checked source plus the original packet. The reader is asked to use the surrounding turns for supporting facts and rely on the checked source for personalization. The parser now accepts a single JSON code fence. Record the affected case separately because it changes source acceptance. This is a post-hoc ablation for diagnosing natural-history failures. The original comparison remains the primary result. Measure the reader token cost of restoring context.

The follow-up implementation passed 77 local tests and 14 targeted `ssa` tests in 2.68 s, under the same shared-host limits. Kaggle accepted kernel version 2 with a 100-minute session limit.

### Follow-up GPU results

The two-T4 run completed with both judges. The input digest, all three archived arms, and the original source decisions match the first run.

| Cases | Count | Checked source only | Checked source + packet | Paired change in points [95% interval] |
|---|---:|---:|---:|---:|
| Routed LongMemEval-S dev | 16 | 21.88% | 37.50% | +15.62 [0.00, 34.38] |
| LongMemEval with the same accepted source | 14 | 25.00% | 35.71% | +10.71 [0.00, 28.57] |
| Controlled supported preference | 40 | 92.50% | 88.75% | −3.75 [−11.25, 2.50] |
| Quoted-friend, withdrawn and missing controls | 120 | 100.00% | 100.00% | 0.00 [0.00, 0.00] |

The context arm scored 37.50% versus 28.13% for the advice prompt on the 16 LongMemEval questions, a paired difference of +9.38 points [−15.62, 37.50]. It averaged 3,625 reader input tokens across its calls versus 2,060 for source-only, a 76% increase. Both source modes took the same explicit uncertainty path on all 120 controls, so those cases did not exercise contextual generation.

The code-fence fix admitted one additional source, on LongMemEval question `0a34ad58`. Both judges accepted the resulting contextual answer after both had rejected the source-only fallback. The same-source comparison excludes that case. It suggests retaining context can help on natural histories, with uncertainty large enough for zero gain. Keep both source modes opt-in pending a fresh comparison. [Follow-up summary](context_gpu_summary.json) · [Kaggle version 2](https://www.kaggle.com/code/anonymousus3r/dama-astra-provenance?scriptVersionId=2)

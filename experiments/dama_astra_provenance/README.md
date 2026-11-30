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

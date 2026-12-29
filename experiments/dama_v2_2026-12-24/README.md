# DAMA v2 dev diagnostics, 24 December 2026

The frozen v1 tag and production reader remain unchanged. All scripts use private
development artifacts. Run from this folder with PYTHONPATH set to the repository's
code directory. No holdout rows or new reader judgments enter these checks.

## Cross-session bridge

Run `python replay.py` to join all 218 saved LongMemEval dev histories to the
original v1 packet IDs. It checks question identity, handles duplicate sessions
and reproduces the recorded completeness flags across all five saved arms.
Of 208 annotated questions, 18 were incomplete. Another arm was complete on
nine of those 18, an oracle diagnostic only. The bridge changed four packets,
including just one incomplete packet, adding and losing zero gold lines.
Retire the name-based rule. It also requires a literal user speaker, which
the paired LoCoMo conversations lack.

The sum of one minus the mean judge score on annotated questions was 23.5
for complete packets and 13.5 for incomplete packets. A cited line being
present does not prove that the context is sufficient or that the reader erred.

## Candidate coverage

Run `python pool.py` on the separate unconstrained Stage 1B Arm B records.
These counts describe the full candidate set available to the selector.

| Dev set | Annotated | Missing in candidates | Complete candidates, incomplete packet |
|---|---:|---:|---:|
| BEAM | 474 | 186 | 71 |
| LoCoMo | 299 | 14 | 30 |
| LongMemEval | 208 | 0 | 24 |

## Prior instructions and preferences

`pack.py` prepares a private CPU-only Kaggle script outside the checkout.
It pairs the existing 10 ms reserve selections with pinned BEAM dev histories.
The rule sees only question text, turn history and selected IDs. It adds at
most one topical user statement and can remove one unrelated assistant chunk.
Both token counts must fit 1,500. Evaluate at the message level, so a cited
message may still lack the specific answer-bearing chunk. The paired interval
uses 10,000 resamples of 53 histories, seed 0, with ten questions each.
Require a positive lower bound before spending GPU time on this rule.

Private Kaggle CPU v1 completed with 530 paired questions. The rule changed
56 packets, including six abstention questions. It added zero cited messages
and removed zero. The change in complete coverage was 0 points [0, 0].
Close the rule without reader spending. Neither test measures answer accuracy.

## Next decision

Test retrieval before the selector on BEAM. Compare a fixed-size pool of lines
against a pool with a reserved share for distinct messages retrieved from whole
message text. Keep the total candidate token cap constant. Report recall and
complete coverage by history, lost messages, and budgets before retraining.

## Fixed-cap retrieval experiment

Run `python pack_message.py` to stage a private Kaggle CPU package using the
existing dev indexes. After downloading message.json into out_message, run
`python summarize.py`. The test compares the 14,000-token read cap (200 per
line maximum) on the same 530 INT8 queries. The earlier 186 misses count
concerns the **full**, uncapped Stage 1B candidate pool. The two baselines
are different.

Exchange up to 1,400 tokens of low-ranked duplicate chunks for chunks from
previously unrepresented messages. Retain at least one chunk per original
message. Compare BM25 over lines and BM25 over messages followed by selection
of the highest matching line. Neither search has access to evidence labels.

| Search | Complete of 474 | Cited messages present | Mean capped cost |
|---|---:|---:|---:|
| Unchanged | 272 | 907 | 13,988.9 |
| Line | 287 | 941 | 13,973.2 |
| Message | 286 | 947 | 13,973.2 |

Line gains 3.16 points [1.68, 4.84] over unchanged. Message minus line is
−0.21 points [−1.07, 0.64]. Use line search for the next test. Coverage cannot
fall by construction at this stage. Removing a duplicate chunk may still
remove the answer. Intervals resample 53 histories 10,000 times, seed 0.

## Final packet check

`pack_packets.py` stages the CPU follow-up. Run `packet_report.py` after
downloading packets.json into out_packets. Compare base and line exchange,
each with standard packing or one first-pass chunk per message followed by
ordinary fill. The fast selector scores all candidates, including those
outside the cap. Preserve those uncapped candidates and use the existing
INT8 network without training. The exchange recalculates lexical features
for new candidates against a wider pool. This is an offline test with no
serving latency claim. Report gains, losses and rendered budget overruns
before considering a reader test. No answer judgments are produced here.

| Arm | Complete of 474 | Gained | Lost | Difference from base, 95% interval (points) |
|---|---:|---:|---:|---:|
| Base | 219 | 0 | 0 | — |
| Line exchange | 221 | 6 | 4 | +0.42 [−0.85, +1.90] |
| Diverse packing | 229 | 11 | 1 | +2.11 [+0.84, +3.38] |
| Both | 232 | 16 | 3 | +2.74 [+1.05, +4.44] |

All 2,120 rendered packets fit 1,500 tokens. Diverse packing is responsible
for most of the gain. Message-level coverage can reward spreading chunks
even if that discards the specific detail needed for an answer.

## Paired reader test

Compare the combined arm to base on all 530 dev questions, including questions
without citations. This is an exploratory comparison selected using dev evidence.
Keep P4-independent standard BEAM direct answers and Stage 2 dual rubric judges
unchanged. The primary statistic is the mean paired score change over 530
questions with a 95% interval resampling 53 histories, seed 0 and 10,000 draws.
Require the lower bound above zero to claim a clear dev improvement.
No holdout use or promotion based on this result alone.

`pack_reader.py` stages the private worker in a temporary directory. The script
uses the pinned Stage 2 data bundle and the v2 packet job as its only inputs.
Rebuild each packet and verify its hash and both token counts before inference.
Reuse the same standard reader's normal and deadline dev labels by question
and packet hash. There are 579 unique missing inputs. Run `python paired.py`
with the downloaded output under out_reader. Reject incomplete judgments.

### Reader outcome

All 579 new answers were nonempty, had both judgments and zero unparsed
rubric items. The two arms matched all 530 IDs. Mean BEAM score was
46.7158% for base versus 46.4376% for exchange plus diversity, a paired
change of −0.2782 points [−2.4217, +1.9117]. 112 questions improved and
111 regressed. Do not promote. On the 16 cases with newly complete message
coverage the mean changed by −10.94 points, a small post-hoc group.
A citation at message granularity is insufficient supervision for deciding
which chunks to retain. Next prioritize span-level answer support and
neighbor context on independent training histories. Never train on dev judgments.

## V2 support training

Private Kaggle run `anonymousus3r/dama-v2-train`, 24 December. Train the
selector with a frozen Stage 1B GTE encoder (fingerprint ae4d8abf9434cba7)
and BGE retrieval. The existing loss rewards a high combined probability
over positive candidates. The new arm also penalizes the strongest negative
outranking the weakest positive using softplus(1 + negative − positive),
weight 0.2. Skip this term if a row lacks either class. Labels identify
supporting turns, not individual answer spans. This is a first training
test for multi-turn support, separate from the rejected packet policy.

Both arms start from scratch with the same seed 13, teacher, optimizer,
four epochs, batch size 32 and learning rate 0.001. Prepare M6 and M1 in
parallel before running one arm per T4. Use the original history split,
excluding 1,648 generated rows for validation. Exclude rows with missing
evidence or no positive from gradient updates. Use all 218 pinned LongMemEval
dev rows for evaluation only. No BEAM or LongMemEval holdout training.
The shared encoder was trained previously, so generated validation measures
the selector split and cannot establish independent end-to-end generalization.

Run `stage_training.py` to prepare the private archive, then `pack_train.py SHA256`
with the staged digest. The archive contains private artifacts and must stay
outside source control. Original digest
45c158311c2aa9146079a550bd3687d7eb8794d3f2b9247f7a51e50fc9ad5e3d.
Download the two fastnet directories under out_train. Run
`python validate_training.py` to check checkpoint identity, all validation
IDs and coverage. Primary diagnostic is paired complete evidence on generated
multi-turn validation, with single and multi-turn pooled coverage and
LongMemEval dev as checks. Use 10,000 history resamples with seed 0.
Do not promote based on coverage alone. A reader comparison remains necessary.

### First trained checkpoints

Kaggle v1 completed. Each 288,129-parameter selector trained for 3,680
steps on 29,445 eligible rows. Of 31,532 total, 1,648 were validation and
439 were ineligible for training. Both checkpoint hashes and all 1,866
evaluation records were verified. Run `PYTHONPATH=../../code python bundle_local.py`
from this directory to link the original frozen encoder and check both
models with the strict offline loader. The resulting directories depend
on that local encoder. Keep weights, caches and private rows out of git.

| Evidence coverage | Control | Support | Difference in points, 95% interval |
|---|---:|---:|---:|
| Generated multi-turn | 178/236 | 179/236 | +0.42 [−1.41, +2.36] |
| Generated overall | 1,498/1,648 | 1,495/1,648 | −0.18 [−0.70, +0.32] |
| LongMemEval annotated dev | 186/208 | 185/208 | −0.48 [−2.40, +0.96] |
| LongMemEval multi-turn evidence | 119/137 | 118/137 | −0.73 [−3.65, +1.46] |

Control a8de36ac5f572c61 and support 9d6a22c8673816b6 both loaded with
encoder ae4d8abf9434cba7. No clear coverage advantage. No reader claim,
promotion or further GPU spending for this loss. The next training target
should distinguish answer-bearing spans from related but insufficient text.

## Within-turn sentence ranking

Run `pack_span.py` for private Kaggle staging. Use frozen GTE features and a
16-input neural ranker. The two GPU workers encode M1 and M6 in parallel.
The small ranking head trains on CPU with seed 13 and 12 fixed epochs.
This experiment addresses the choice of sentence within a known cited turn.
It cannot establish end-to-end retrieval or reader improvement.

Use only generated turns containing 2–64 sentences with a unique best answer
anchor. Prefer an exact token sequence, then an answer bigram containing a
term outside the query. Skip ties and answers without new content words.
The question, sentence text, position and adjacent similarities determine
scores. Answer text determines weak labels only. Hold out histories with the
same CRC32 split as the selector. No benchmark rows enter this job.

Primary check is top-one accuracy against frozen GTE MaxSim on eligible
validation examples. Also compare first sentence and query-word coverage.
Resample histories 10,000 times with seed 0. Require the lower 95% bound
above zero before progressing to a benchmark transfer test. Inspect exact
matches separately because bigram matches can be incidental. Run
`PYTHONPATH=../../code python span_report.py` from this directory.

### Generated validation

13,135 eligible cited turns for training. The learned model picked the
labeled sentence in 557/705 examples across 41 validation histories, versus
535/705 for MaxSim, 388/705 for lexical overlap and 205/705 for first sentence.
The learned gain was 3.12 percentage points [0.62, 5.87]. M6 accounted for
21 of 22 net gains. On exact matches the difference was 160/194 versus
157/194 [−4.76, +7.25 points]. Bigram labels are weak supervision.

The CPU transfer check uses the same frozen weights and eligibility rules
on cited turns from the 218 LongMemEval and 530 BEAM dev questions. Skip
LongMemEval abstentions and BEAM questions without an ideal answer. Count
each eligible cited turn once per question. Use only the reference answer
to construct the evaluation label. Compare against MaxSim separately by
benchmark with history-clustered uncertainty. This diagnostic assumes the
correct source turn is already available. Require positive lower bounds
on both before any reader run.

### Frozen dev transfer results

| Set | Eligible turns | Questions | MaxSim | Learned | Difference in points (95% interval) |
|---|---:|---:|---:|---:|---:|
| LongMemEval | 126 | 113 | 112 | 108 | −3.17 [−7.75, +0.81] |
| BEAM | 113 | 73 | 60 | 68 | +7.08 [−1.67, +16.10] |

Exact matches alone yielded 74/81 versus 75/81 on LongMemEval and 5/6
versus 4/6 on BEAM. The two benchmarks did not meet the transfer criterion.
Keep the ranker isolated. No reader test or production change. The
largest limitation is answer overlap as a proxy for sufficient evidence.
The M6 gain on generated data is insufficient to justify sentence deletion.

### Context and semantic supervision ablation, 25 December

Run `pack_span.py context` on dual T4. Keep the original answer anchors,
history split, optimizer, 12 epochs and seed 13. Append eight features to
the original 16 for token coverage relative to immediate neighbors,
lexical context, pronouns and numeric cues. Both heads share frozen
encodings. The second head adds training-only examples with no unique
anchor, at least two answer terms outside the question and an answer
MaxSim margin of at least 0.06. Weight those examples 0.3. These labels
are uncertain and can include ambiguous matches. No answer features
enter the ranker. The augmented arm has more optimizer steps per epoch.

Run `pack_transfer.py context` on CPU and verify both checkpoints with
`context_report.py`. Require the original ordered evaluation rows and
unchanged baseline outcomes. Maintain the original two-benchmark gate
before consideration for reader testing. Repeated dev comparisons are
exploratory.

The training run used 13,135 anchored examples plus 9,027 pseudo-labels
for the augmented head. Encoding took 330 seconds and training took 25.
Both checkpoints passed finite weight, shape and encoder checks.

| Correct top-one sentence | MaxSim | Previous | Context | Augmented |
|---|---:|---:|---:|---:|
| Generated / 705 | 535 | 557 | 557 | 556 |
| LongMemEval dev / 126 | 112 | 108 | 112 | 110 |
| BEAM dev / 113 | 60 | 68 | 67 | 68 |

History-clustered 95% intervals for context minus MaxSim in percentage
points were [−3.23, 3.15] on LongMemEval and [−2.78, 15.38] on BEAM.
For augmented they were [−5.60, 2.26] and [−1.74, 15.70]. Neither passes.
Even an oracle choosing between MaxSim and the previous model gets 114
and 74 right respectively. Adding both new choices raises that ceiling
to 115 and 78. All four miss 11 and 35 respectively. Audit the shared
misses for ambiguous labels and evidence spanning multiple sentences
before further training. No reader run or promotion.

### Shared misses and two-sentence coverage, 25 December

Run `pack_transfer.py audit` on Kaggle CPU. `sentence_audit.py` checks
all 239 ordered development outcomes against the prior saved decisions,
then compares sentence selection within an already identified cited turn.
Of 11 shared LongMemEval misses, four had exact anchors and six had
multiple citations. Of 35 BEAM misses, just one had an exact anchor,
34 had multiple citations, 20 concerned event ordering and nine concerned
summarization. Bigram overlap is a particularly weak proxy here.

| Policy | LongMemEval hits / 126 | Mean chars | BEAM hits / 113 | Mean chars |
|---|---:|---:|---:|---:|
| Previous head, one sentence | 108 | 126.5 | 68 | 124.3 |
| Two highest scores | 121 | 220.8 | 93 | 211.3 |
| Winner plus best neighbor | 120 | 210.8 | 89 | 206.2 |
| Winner plus best other MaxSim | 121 | 217.1 | 94 | 205.5 |

The mixed policy recovered 6 and 18 shared misses respectively. Its
BEAM difference from the two highest scores spans −3.54 to +5.93 points
(95% history bootstrap). Additional text costs substantially more than
the one-sentence baseline. No reliable preference between the two.

`question_budget.py` groups questions with multiple eligible turns.
Reserve each winner, then allocate up to two additional sentences per
turn by ascending score gap within the same per-question character cap
as the two highest per turn. All eligible anchors were retained on 10/11
versus 11/11 LongMemEval questions and 15/23 versus 15/23 BEAM questions.
Reject this allocation rule. These counts exclude unanchored evidence,
assume correct turn retrieval and do not measure answer accuracy.

### Session-balanced training and event audit, 25 December

Reused the private dama-v2-train caches via `pack_train.py` with the pinned
support archive SHA and second argument `sessions`. Two dual-T4 workers
trained one arm each for four epochs (210 seconds together). Both keep the
control seed, teacher and architecture. Add a 0.2-weighted ranking loss on
generated examples with positives in multiple sessions. Weight sessions
equally and divide their weight among positives. Compare against all
negatives or only negatives from the union of cited sessions. The session
prefix was checked against every generated history. No change at inference.

`session_report.py` verified both checkpoints and original evaluation IDs.
The metric is complete evidence coverage at 1,500 tokens.

| Set | Control | All negatives | Cited-session negatives |
|---|---:|---:|---:|
| Generated / 1,648 | 1,498 | 1,500 | 1,505 |
| Generated temporal / 318 | 301 | 302 | 302 |
| Generated cross-session / 42 | 29 | 30 | 30 |
| LongMemEval answerable dev / 208 | 186 | 185 | 183 |
| Multi-session dev / 18 | 15 | 15 | 14 |

Dev changes in points with paired history bootstrap intervals were
−0.48 [−2.89, 1.44] and −1.44 [−3.37, 0.00]. No promotion. This trains
evidence selection, not an event chronology decoder.

`event_audit.py` reconciles saved BEAM dev outputs from the existing
selector, independent of the two new models. For 53 event-ordering
questions the 14K capped pool contained 129 of 604 cited messages,
with one question fully covered. The base 1,500-token packet contained
20 and the diverse packet 23. Neither fully covered any question.
These are separate snapshots. Uncapped candidates can also be scored.
Citations are proxies and need not correspond one-to-one with events.
Prioritize retrieving more distinct events before another selector run.

## 25–26 December — Exchange retrieval and residual selector

Development only. Steps 1–3 compared provenance packing and exchange retrieval.
On the first host, adaptive plus provenance scored 82.57% vs 79.59%
LongMemEval and 46.29% vs 46.84% BEAM with the paired reader. Hence
the length gate. Step 4 also lowered injected candidates' reciprocal rank.
The combined arm covered 682/981 vs 656 for adaptive, at 88.4 ms p95.

Step 5 used a separate host, same 1,048 questions and two frozen-backbone
residual checkpoints. Results in order of complete evidence, p95 ms,
fallbacks and late reads follow.

|Arm|Complete /981|p95 ms|Fallback|Late|
|---|---:|---:|---:|---:|
|adapt|656|86.3|11|0|
|det_ctrl|679|88.9|29|1|
|res_base_gate|685|96.2|148|16|
|res_budget_gate|680|96.6|162|12|
|res_budget_pure|674|96.7|156|15|

No token overruns. The base residual gained six BEAM and two LoCoMo
packets and lost two LongMemEval packets vs det_ctrl. No teacher scores
covered the 36,299 injected M6 candidates. No promotion.

Step 6 uses 240 fresh reader prompts across the two control comparisons.
Run v2_step6.py without arguments after downloading out_step6_reader.
Step 7 repeats det_ctrl and res_base_gate with linear speaker reductions
and request-local fallback metadata. Compare on the same host. No retraining.
The 24 features matched exactly across 18 synthetic fixtures.

Method rationale follows the distinction between retrieval and reading in
[LongMemEval](https://arxiv.org/abs/2410.10813). Coverage alone cannot
establish an answer improvement.

### Post-submission review

Neon identified a training mismatch for partial messages. Future training
uses the full history for message length and relative position. Step 5 and
Step 7 weights predate this fix. Mixed batches now use backbone scores only
for rows missing turn metadata. The budget-loss arm stays excluded pending
a review of duplicate evidence and greedy displacement. Do not compare
new feature distributions using old weights as though they were retrained.

### Step 7 CPU result, 26 December

2,096 unique timed reads. On this host det_ctrl covered 680/981 at 90.9 ms
p95, 67 fallbacks and zero late. res_base_gate covered 684/981 at 93.0 ms,
154 fallbacks and one late. Both stayed within budget. The residual lost
two LME packets and gained two LoCoMo and four BEAM. Keep det_ctrl as the
development control. Defer retraining until residual overhead is bounded.

### Step 6 paired reader, 26 December

Verified exactly 240 new judgments and reproduced the report byte-for-byte.
The two CPU runs share 1,048 dev questions and cached judgments. They are
not independent replications. Calibration scored 65.16% vs 64.68% adaptive
(+0.49 pp, clustered 95% CI −0.39 to +1.40). Step 5 scored 65.21% vs
64.80% (+0.41 pp, −0.47 to +1.32). LongMemEval reached 82.57% in both.
Step 5 gained 2.98 pp on LongMemEval, tied LoCoMo, and lost 0.42 pp on
BEAM. BEAM knowledge updates fell 3.8 pp in both comparisons, extraction
fell 3.1 and 2.0 pp, temporal reasoning gained 2.6 and 4.5 pp. Exploratory
slices only. Keep exchange opt-in. Audit displaced evidence on updates
before further training. No holdout or promotion. GPU meter 0.902 h used.

### Step 8 — Shorter packets with speaker and time coverage

In each of Step 6's two overlapping dev comparisons, four of five BEAM
knowledge-update and information-extraction losses had unchanged or higher
cited-message hit counts. A citation can still point to the wrong chunk.
Competing details are a hypothesis, not an established cause.

Use `DamaMemory.load(fast_dir=..., advice_mode="adaptive", provenance_pack=True,
witness_pack=True)` and `memory.packet(question, style="assistant")` for the
candidate. No new weights or index required. After provenance packing it
keeps the four best raw FastNet scores, nonnegative scores, and lines within
log(4) of the fourth score. It also keeps the best match for each query term
per speaker and, for temporal questions, the earliest and latest maximum
overlap per speaker. This is lexical coverage, with no entailment guarantee.
Removed lines are never refilled. Advice, broad lists/counts, degraded
reads and two-person reads bypass reduction. Disabled by default.

Private `pack_v2_cpu.py step8` compares adapt_gate and witness on 1,048
pinned dev questions, 100 ms, 1,500 tokens. Use `v2_step8.py audit`,
then `stage` for missing prompt fingerprints only, and `verify` after
dual judging. Require shorter packets and inspect paired accuracy, fallbacks,
late reads and the BEAM regressions before considering any rollout. A
shorter input alone does not demonstrate better answers or faster decoding.

#### Step 8 CPU result, 27 December

All 2,096 reads completed within 100 ms and 1,500 tokens. Total rendered
tokens fell from 1,515,429 to 1,360,891 (10.2%). P95 latency was 84.09 ms
for adapt_gate and 84.63 ms for witness. Complete cited evidence fell from
664 to 645 of 981 annotated questions. Of 1,029 pairs with neither arm
degraded, 319 changed and 20 lost complete coverage (13 BEAM, 7 LME).
Six of those BEAM losses involved contradiction resolution and three
knowledge updates. The 19 pairs with at least one fallback gained one
complete case. Two-person packets stayed unchanged.

Keep witness experimental. In a retrospective check on nondegraded pairs,
discarding reductions above 25% would save only 19,895 tokens and still
lose six complete cases. A size cap alone is insufficient. Test whether
reader accuracy moves with citation coverage before further pruning.
The paired reader requires 325 new prompts (232 BEAM, 93 LME).

#### Step 8 paired reader decision, 27 December

Verified 325 uncached prompts plus exact cache matches across the 1,048
development questions. Witness scored 65.20% against 65.33% for adapt_gate
(−0.13 percentage points, paired 95% interval [−1.004, +0.690]). LME fell
1.15 points, BEAM rose 0.21 and LoCoMo was unchanged. This does not
establish either superiority or equivalent accuracy.

On the seven LME questions losing complete coverage with both selectors
finishing, there were three losses and no wins (−3.0 summed score).
The other 204 normally scored LME pairs contributed +0.5 and seven
fallback pairs tied. The 13 BEAM coverage losses had two wins and two
losses with zero net change. These post hoc slices are diagnostic only.
Keep witness off by default. Prioritize preserving distinct supporting
events and corrections before pruning. Evaluate that policy on saved
development cases before allocating another GPU run. Never use annotation
coverage or benchmark identity to route live requests.

### Step 9 — Learn links between supporting events

Stage with `pack_v2_cpu.py step9` and check downloaded outputs with
`v2_step9.py`. The private Kaggle CPU worker fits logistic regression
on generated M1 and M6 multi-evidence questions. Each cited turn serves
as an anchor. The other citations are positives, and up to 12 uncited
high-overlap turns from the same history are negatives. Uncited turns
can still be useful. The validation split follows the residual experiment
(CRC32 of history ID modulo 20 equals zero). Pair AUC measures synthetic
discrimination only. The deployed anchor is a prediction, unlike training.

The experimental `event_weights` option accepts the 12 coefficients and
intercept from the private event_link.json. Keep the original top two
selections. On a temporal or comparison request, score candidates from
the top 32 using lexical, speaker, session, date, change and number
features. Admit at most one supporting line up to 220 tokens with a
positive logit, displacing at most one tail selection. Preserve the default
fallback and leave the frozen model unchanged. This links existing
candidates and cannot recover an event absent from the pool.

Compare against adapt_gate on the same 1,048 dev questions. Inspect
coverage gains and losses separately on nondegraded pairs, deadline
misses, token limits and uncached prompt count before GPU judging.
No holdout use or promotion.

#### Step 9 CPU result and decision, 27 December

Training used 127,523 synthetic pairs (12,420 positive). Validation AUC
was 0.9127 on 6,367 pairs (582 positive). The linked arm covered 662/981
annotated questions versus 658/981 for adapt_gate. Both had 160 fallbacks,
zero late reads and zero token overruns. P95 was 91.09 vs 91.05 ms.

Of 859 pairs with both selectors finishing, only 12 packets changed
(4 LME, 8 BEAM). No individual citation hit count or complete flag
changed. All 131 double fallbacks produced identical packets. Of the 29
control-only fallbacks the linked arm gained five complete cases and
lost one. The 29 linked-only fallbacks had one gain and one loss.
Thus asymmetric fallback explains the full apparent gain. No answer
accuracy claim. Defer the 26 uncached prompts and keep linking disabled.

Next measure where candidates disappear using one shared scored pool
per question. Record support availability, topical eligibility, rank,
whether already selected, logit rejection and replacement cost. Compare
against uncapped retrieval before choosing whether to expand retrieval
or retrain on predicted anchors. Keep annotations outside inference.

### Step 9 shared-score audit

Stage with `pack_v2_cpu.py linkaudit`. This private CPU job verifies the
Step 9 weights by SHA-256 and scores the entire existing candidate pool
once per dev question with deadlines disabled. It checks the baseline
against the normal packer. Four decisions reuse those scores in sequence
for comparison, each starting from the same baseline packet.

1. Apply the original top-32 rule.
2. Exclude already selected turns before choosing the best support.
3. Expand the second rule to the full retrieved pool.
4. Set the same-session coefficient to zero in the third rule.

Run `link_audit.py` after downloading into out_linkaudit_cpu. It verifies
the pinned IDs and reports missing citations, pool coverage, top-32
coverage, decision reasons and citations added or displaced. The
same-session ablation changes the logit scale as well as ranking.
These diagnostics do not measure production latency or answer accuracy.

#### Shared-score audit decision

Verified 1,048 pinned development questions. Of 1,217 missing BEAM
question–citation pairs, 793 were absent from the retrieved pool.
Event ordering accounted for 440 and summarization for 221, together
661/793 (83.4%). These are counts of citations, weighted toward tasks
with many references, not counts of failed answers.

Only 60 of the 424 in-pool misses reached the top 32. Expanding link
selection to the whole pool raised eligible missing citations from 15
to 114 but added one and displaced one. Removing the session bonus
eliminated all promotions across the three benchmarks. No variant added
a citation on LongMemEval or LoCoMo. All 21 missing LongMemEval citations
were in the pool, so the BEAM retrieval diagnosis does not generalize.

Keep the link head disabled. Next compare event-level retrieval against
the existing union at equal candidate count, measuring new citations,
displacements and per-question recall separately. Use query text alone
at inference. Evaluate ordering and summarization as diagnostic slices.
Do not spend reader GPU time on these four variants.

### Step 10 — Retrieve events before reranking

Stage `pack_v2_cpu.py step10` on private CPU, then run `step10.py` on
downloaded output. Read the same 1,048 pinned development questions.
Represent an event by a source message in its immediate neighborhood.
Average and normalize existing chunk embeddings per message, combine dense
and BM25 rankings, then share relevance with messages one and two positions
away inside the session. A query-only rule enables expansion for broad
or temporal requests. The local arm ranks these events directly. The
spread arm limits additions to two per date, falling back to session ID.

Keep the top 64 original candidates by reciprocal rank fusion, then
replace up to 48 redundant chunks, retaining at least one chunk per
original message and exactly the original number of candidates. Histories
without redundant chunks are unchanged. Retaining one chunk does not
guarantee retaining the relevant passage. Check displaced evidence,
per-question recall, full coverage and the two target BEAM slices before
timing and reading packets. This is an offline retrieval diagnostic.

#### Step 10 pool results and timed follow-up

The local arm changed 209 BEAM pools, recovered 109 question–citation
pairs and lost zero at message granularity. Complete pools rose from
286 to 307, with macro recall from 74.64% to 78.57%. Ordering recall
rose from 31.47% to 47.11%, summarization from 54.49% to 60.49%.
Date spreading recovered 47 pairs with 296 complete pools. Neither arm
changed LME or LoCoMo. This is a same-development-set selection decision.
Chunk displacement may still reduce answer quality.

Stage `pack_v2_cpu.py step10pack` for adapt_gate versus local on the
same timed read protocol. The immutable event index is built at restore,
invalidated on writes, and disabled by default. New sources get 99% of
the minimum original RRF value and fresh content features. Preserve the
original union for deadline fallback. Check `step10pack.py` before judging,
separating the full paired run from reads where both selectors finished.

#### Step 10 timed packets, 28 December

Both variants covered 653/981 annotated questions with zero late or
over-budget reads across 1,048 questions. P95 was 91.349 ms for control
and 91.430 ms for local. Fallbacks increased from 235 to 265. Across BEAM
the local arm gained four complete packets and lost four. Among the 319
BEAM pairs where both selectors finished it gained three, lost none and
added six net hits. This selected subset cannot establish a production win.

Of 53 ordering questions, 47 fell back in both arms, two in one arm and
only four finished both selectors. Fallback deliberately restores the
original pool, so most ordering reads could not benefit from expansion.
Keep defaults. Next isolate packet quality without a deadline on the
same scores, then test a bounded event-aware fallback against the original
baseline before paying for reader judgments.

### Step 11 — Timeline packets for the asker's own statements

The planned event-aware fallback was dropped before implementation. Saved
Step 10 reads show the deadline is not what loses ordering evidence. On the
48 ordering questions that fell back, fallback packets held 21 of 523 cited
messages. The earlier untimed base selector held 18, although that arm lacked
adaptive scoring and provenance. The pool held 150 (205 with Step 10
expansion). All ordering citations are the user's own messages, median 194
characters over 8 of 10 sessions, and one chunk per cited message costs a
median 541 tokens. The same holds on every host: ordering hits stay between 20
and 24 of 604 across eight saved arm results whose fallbacks range from 11 to 235.

That range is itself a finding (Neon). For adapt_gate alone it was 11, 32, 160
and 235 on identical questions, so it reflects the Kaggle host. On slow hosts
nearly all fallbacks are questions of 20 or more words (195 of 219 in Step 10,
9 of 219 in Step 8). Never compare fallback counts or coverage across runs.
Long-query latency is a separate problem affecting temporal questions.

`dama_model.timeline` routes on question text, ranks the user's messages over
the full history and packs one chunk per message. It is not connected to
DamaMemory yet. Stage the design sweep with `pack_v2_cpu.py step11` and read it
with `step11.py`. It covers the pinned j=0 development questions only, with
random and evenly spaced user messages as null controls and the default
selector without a deadline as the main control.

Council review on high effort (Neon, Astra, Opus): go with changes. Neon
preferred fixing latency first, the other two this. All three said to leave
summarization out. Its older gold-evidence packet did not beat the
normal one (39.0 vs 41.8), while ordering rose from 24.3 to 57.7.

Gate fixed on 28 December before any sweep result. Freeze one design on j=0,
then run once on the j=1 ordering questions of the same histories. These are
less used but not independent, since older runs scored them.

1. Ordering macro recall on j=1 at least 25%, with the paired history
   bootstrap lower bound above zero against timed adapt_gate.
2. Better than both null controls. Drop session balancing unless it helps.
3. On paraphrases and hard negatives written without seeing the rule, at least
   80% of positives routed and at most 2% of negatives.
4. At most 1% of LongMemEval and LoCoMo routed, no complete packet lost there.
5. Zero late or over-budget reads.

Only then judge answers. Recall may not become score: a packet of only cited
messages averaged 605 tokens without distractors, and this one will not.

#### Blind routing check, failed

`step11_routes.json` (local only, git-ignored, SHA-256 d5c7ff258d1f7e7d) holds
60 paraphrases and 120 hard negatives written by a
separate model with no access to the rule. The first version of `is_timeline`
routed 5 of 60 positives (8%, gate 80%) and 3 of 120 negatives (2.5%, gate 2%).
It matches 53/53 BEAM ordering questions, so it learned that benchmark's
template. Gate 3 fails and this rule must not ship or support a general claim.

Failures were inspected only for even-indexed items (half A). Odd-indexed items
(half B) were counted but not read: 3 of 30 and 1 of 60. Keep them unread and
use them to test the replacement. Extending the word list is not the fix, since
people phrase this in too many ways. If the packet itself proves useful, train
a small classifier on the query embedding that each read already computes,
using separately written examples.

#### Design sweep on j=0 and frozen version, 28 December

53 routed questions, one per history, macro recall of cited messages.

| Packet | All | 100K | 500K |
|---|---:|---:|---:|
| Default selector, no deadline | 4.2% | 7.0% | 2.8% |
| Random user messages, trimmed to 100 characters | 14.3% | 28.7% | 6.9% |
| Evenly spaced user messages, trimmed | 17.9% | 34.2% | 9.5% |
| Timeline, whole chunks | 23.2% | 37.5% | 15.8% |
| **Timeline, trimmed to 100 characters (frozen)** | **28.9%** | 45.2% | 20.5% |
| Best of 40 variants (separate user vectors, light balancing) | 31.7% | 49.6% | 22.4% |

The frozen version beats the default by 24.7 points [+18.7, +31.0], random by
14.6 [+8.4, +21.2] and even spacing by 11.0 [+2.7, +18.7]. Much of the total
gain therefore comes from showing many short user messages at all. The best
variant was not chosen: it needs a second set of vectors, and session balancing
changed sign between variants. A trimmed message counts as found even if the
cut removed the useful part, so only the reader can settle its value.

Frozen as `DamaMemory(timeline=True)`: best chunk per user message, dense plus
BM25 on the question without request wording, 100 characters, no balancing.
Off by default, assistant style only, not wired into DamaHub. The product packet
caps rendered tokens too, so it holds fewer lines than the sweep.
Run the one-time j=1 check with `pack_v2_cpu.py step11confirm`. Gate 3 has
already failed, so a pass supports the packet, not the routing rule.

#### One-time j=1 check: recall passed, latency failed

53 questions, one per history, all matched by the template rule.

| Packet | All | 100K | 500K |
|---|---:|---:|---:|
| Timed default (31 fallbacks) | 7.9% | 10.3% | 6.6% |
| Random user messages | 13.3% | 20.2% | 9.7% |
| Evenly spaced user messages | 15.9% | 32.1% | 7.6% |
| **Timeline** | **38.4%** | 55.1% | 29.9% |

Against the default +30.6 points [+22.8, +38.2], 45 wins, 5 ties, 3 losses.
Against random +25.2 [+16.7, +33.5], against even spacing +22.5 [+14.6, +30.7].
167 of 516 citations found, but only 2 of 53 packets complete.

Gate 5 failed: 3 of 53 timeline reads were late (100.8, 132.6 and 136.2 ms,
p95 97.9). None was over budget. The read rendered and token-counted user
messages while packing. That work now happens when the index is prepared, with
identical packets in a synthetic profile. The rerun repeats this check for
timing only and must reproduce the saved packets. It is not a second accuracy
test, and the original result stays a fail on gate 5.

Before any reader test: the packet header says "exact words", which is not true
of trimmed lines, and code or markup openings take up space in some histories.

Timing rerun with the prepared lines: 53 of 53 timeline packets identical to
the first run. Timeline reads p50 20.5, p95 26.0, max 29.6 ms, zero late. The
default took p95 91.7 ms with 46 fallbacks on the same host. The timeline route
skips the token encoder, so nearly all of its time is one query embedding.

The cost moved to index preparation: p50 100 ms, max 548 ms per history. It
reruns in full after any write or deletion, so a read arriving straight after a
write would be late unless `prepare_timeline()` ran first. Make it incremental
before serving live writes.

Open: answer quality (no reader run yet), the routing rule (gate 3 failed), the
"exact words" header, DamaHub support and incremental index updates.

#### Opening-chunk fix and j=0 reader ceiling test — CLOSED (28 December)

Audit of the `j=1` packets found a sweep-to-production mismatch: `step11.py`
rendered chunk `:0` openings (`g[0]`), whereas `TimelineIndex.rank()` returned
the highest-scoring chunk (`best[m]`), putting mid-message HTML/code chunks
into 43/53 packets (318/2,313 lines, 13.7%). Fixed `TimelineIndex.rank()` to
rank by best-chunk similarity + BM25 while returning `g[0]` openings, updated
`prepare_timeline()` to count only `index.heads`, and replaced `PACKET_HEAD`
with `TIMELINE_HEAD` (`MEMORY LINES (user message openings, trimmed if long, by date):`).
All 259 tests in `code/tests` pass.

To test whether timeline packets improve answers before building a classifier
(and without contaminating `j=1`), `step11j0.py` generated the 53 fixed `j=0`
BEAM `event_ordering` packets on private CPU (`anonymousus3r/dama-v2-step11j0-cpu`,
zero GPU): 28.89% recall (100K 45.16%, 500K 20.51%), p95 28.3 ms, max 38.4 ms,
0 late, 100% `:0` openings, max 1,489 rendered tokens. Those 53 uncached
prompts were judged by Qwen3.5-9B + dual judges (`anonymousus3r/dama-v2-step11-reader`,
2,528 s ≈ 0.70 GPU hours on `anonymousus3r`) and paired against the verified
Step 6 `adapt_gate` scores on the exact same 53 `j=0` questions.

- **Result:** `adapt_gate` **21.77%** → `timeline` **23.48%** (**+1.71 pp**, 95% CI
  `[-0.20, +3.87]`, 24 wins, 18 losses, 11 ties; 100K +1.57 pp, 500K +1.79 pp;
  Qwen 20.20%, Llama 26.77%).
- **Kill threshold (≥ +15.0 pp):** **FAIL.** Even on the 12 questions with ≥ 50%
  recall, mean score was 24.09% vs 23.30% below 50% (`r = 0.184`). Trimmed
  100-character openings with ~41 distractor lines do not translate recall into
  reader accuracy.
- **Decision:** Close Step 11 timeline packets. Do not build a query classifier,
  incremental timeline index, or DamaHub wiring. Keep `timeline=False` default
  and v1 unchanged.

### Step 12 — `unified_dense=True` CPU Ablation — REJECTED (29 December)

Paired 1,048-question dev CPU ablation (`anonymousus3r/dama-v2-unified-cpu` v3,
0 GPU) comparing `adapt_gate` (BGE + GTE) vs `adapt_unified` (`unified_dense=True`,
swapping `HybridReader._vec` to `FastStore.dense_means()` and dropping BGE ONNX,
plus removing duplicate `q_batch` in `fast.py:query_with_dense`).

- **Latency:** p50 **57.91 → 51.34 ms** (`-6.57 ms`), p95 **83.48 → 70.42 ms**
  (`-13.06 ms`), late reads `1 → 0`, fallbacks `6 → 5`.
- **Evidence coverage (complete / 981):** **665 → 617 (-48 complete packets!)**
  - LME: `191 → 190` (`/208`, `-1`)
  - LoCoMo: **`255 → 216`** (`/299`, **`-39`, -13.0 pp collapse**)
  - BEAM: `219 → 211` (`/474`, `-8`)
- **Why:** Mean-pooled single-turn ColBERT vectors lack BGE's previous-turn key
  context (`key_texts`), causing severe two-person coreference recall loss on
  LoCoMo.
- **Decision:** **Reject `unified_dense=True`** on the current selector. Keep
  BGE intact and target only the 22-layer GTE query tower (Fix A: asymmetric
  distilled query student) for Pillars 3 + 4 speedup.

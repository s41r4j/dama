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

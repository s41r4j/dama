"""Rule F (README "Rule F", written before any evidence probability was seen): does the selector's evidence probability
(window head) flag answers that are likely wrong? Fit on LoCoMo dev, test on LongMemEval dev.

Usage: python eval_flag.py RELEASE_ROWS [E2E_ROWS]
  RELEASE_ROWS  release_rows.jsonl from run rel1 (evidence_p per question, packets as the run's)
  E2E_ROWS      default ../dama_e2e_2026-11-22/out_anon3/paper/methods/e2e_ua1500.jsonl (judged answers, correct_mean)

1. AUROC of evidence_p for "the answer was judged correct" (correct_mean >= 0.5), per bench, with a 95% bootstrap CI
   (questions clustered by conversation or item, 10,000 resamples, seed 13).
2. The threshold t is fitted on LoCoMo only: the largest t at which flagged answers (evidence_p < t) have judged accuracy
   at most 0.30, with at least 10 flagged. No such t means no flag.
3. On LongMemEval, with t fixed, report the flagged share, the accuracy of flagged and of unflagged answers, and how
   many of the 12 _abs questions (where the answer is "not in the history") get flagged.
The flag ships, as a "low evidence" field next to the answer that never changes it, only if the LongMemEval AUROC CI
lower bound is above 0.5 and flagged accuracy there is below unflagged accuracy.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    for v in np.unique(allv):                      # average ranks over ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auroc(rows, n=10000, seed=13):
    by = defaultdict(list)
    for r in rows:
        by[r["cluster"]].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        pick = [r for k in rng.choice(keys, len(keys)) for r in by[k]]
        a = auroc([r["p"] for r in pick], [r["ok"] for r in pick])
        if a == a:
            stats.append(a)
    return auroc([r["p"] for r in rows], [r["ok"] for r in rows]), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def fit_t(rows, max_acc=0.30, min_n=10):
    best = None
    for t in sorted({r["p"] for r in rows}):
        f = [r for r in rows if r["p"] < t]
        if len(f) >= min_n and np.mean([r["ok"] for r in f]) <= max_acc:
            best = t
    return best


def main(rel_path, e2e_path=None):
    e2e = {json.loads(l)["qid"]: json.loads(l) for l in open(e2e_path or HERE.parent / "dama_e2e_2026-11-22/out_anon3/paper/methods/e2e_ua1500.jsonl")}
    rows = []
    for l in open(rel_path):
        r = json.loads(l)
        s = e2e.get(r["qid"])
        if s is None or r.get("evidence_p") is None or s.get("correct_mean") is None:
            continue
        rows.append({"qid": r["qid"], "bench": r["bench"], "p": r["evidence_p"], "ok": s["correct_mean"] >= 0.5,
                     "cluster": r["qid"].split(":")[0] if r["bench"] == "locomo" else r["qid"], "abs": r["qid"].endswith("_abs")})
    out = {}
    for b in ("locomo", "lme"):
        rb = [r for r in rows if r["bench"] == b]
        a, lo, hi = boot_auroc(rb)
        out[b] = {"n": len(rb), "accuracy": round(float(np.mean([r["ok"] for r in rb])), 3), "auroc": round(a, 3), "ci": [round(lo, 3), round(hi, 3)]}
    t = fit_t([r for r in rows if r["bench"] == "locomo"])
    out["t_fitted_on_locomo"] = t
    if t is not None:
        for b in ("locomo", "lme"):
            rb = [r for r in rows if r["bench"] == b]
            f, u = [r for r in rb if r["p"] < t], [r for r in rb if r["p"] >= t]
            out[b].update({"flagged": len(f), "flagged_acc": round(float(np.mean([r["ok"] for r in f])), 3) if f else None,
                           "unflagged_acc": round(float(np.mean([r["ok"] for r in u])), 3) if u else None})
        out["lme"]["abs_flagged"] = f"{sum(r['abs'] and r['p'] < t for r in rows if r['bench'] == 'lme')}/{sum(r['abs'] for r in rows if r['bench'] == 'lme')}"
    l = out["lme"]
    ships = t is not None and l["ci"][0] > 0.5 and l.get("flagged_acc") is not None and l["flagged_acc"] < l["unflagged_acc"]
    out["rule_F"] = "flag ships" if ships else "flag does not ship"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

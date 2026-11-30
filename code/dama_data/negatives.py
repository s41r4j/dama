"""Question-level negatives for the selector: pools in which the answer is NOT present (prepared 2026-11-17; not used
in any run yet, gated by BEAM run A's rule D6 / 05_model_spec.md).

Why: dama_m0.sel_file drops every training question whose read lines hold no gold line, and LoCoMo-style swapped
questions keep their evidence labelled positive. So the window head ("this window holds evidence") has only seen
empty windows of answerable questions, never a question whose answer is absent from the whole memory, which is the
abstention case (BEAM: 36 of 360 questions on 100K:2-19).

Two kinds, both with every label 0 (rows in dama_model.train's format, plus "neg_kind"):
  evidence_removed   the question's own pool minus its evidence lines and their identical copies
                     (teacher.expand_evidence), then the read cap re-applied
  cross_history      the question against the pool of another history (a different user's memory)
"""
from __future__ import annotations
import random
from dama_model.contract import read_cap


def _row(rid, question, lines, rrf, cost, kind):
    cap = read_cap(rrf, cost)
    keep = [j for j in range(len(lines)) if cap[j]]
    return {"id": rid, "question": question, "lines": [lines[j] for j in keep], "labels": [0] * len(keep), "neg_kind": kind}


def evidence_removed(row: dict, remove_dias) -> dict | None:
    """row: a pool row (dama_m0.pool_row fields: id, question, dia, lines, rrf, cost). remove_dias: the evidence and
    its copies. None if nothing would be left."""
    drop = set(remove_dias)
    keep = [j for j, d in enumerate(row["dia"]) if d not in drop]
    if not keep or len(keep) == len(row["dia"]):
        return None                                  # nothing left, or the evidence was not in the pool (no negative)
    return _row(f"{row['id']}:absent", row["question"], [row["lines"][j] for j in keep], [row["rrf"][j] for j in keep],
                [row["cost"][j] for j in keep], "evidence_removed")


def cross_history(row: dict, other: dict) -> dict:
    """row's question against `other`'s pool (another history). other: a pool row of a different history."""
    return _row(f"{row['id']}:x:{other['id']}", row["question"], other["lines"], other["rrf"], other["cost"], "cross_history")


def sample_negatives(rows, expanded: dict, share: float = 0.15, seed: int = 13, history_of=None) -> list[dict]:
    """About `share` of rows -> one negative each, half of each kind. expanded: id -> evidence plus copies.
    history_of(row) -> its history id (cross_history never pairs a row with its own history)."""
    rng, out = random.Random(seed), []
    history_of = history_of or (lambda r: str(r["id"]).split(":")[0])
    for r in rows:
        if rng.random() >= share:
            continue
        if rng.random() < 0.5:
            n = evidence_removed(r, expanded.get(r["id"], []))
        else:
            others = [o for o in rows if history_of(o) != history_of(r)]
            n = cross_history(r, rng.choice(others)) if others else None
        if n:
            out.append(n)
    return out

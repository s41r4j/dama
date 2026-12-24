"""Packing and evidence-coverage metrics for the selector. numpy only.

A "row" is one question with its pool: {"scores": [...], "cost": [...], "labels": [0/1, ...]}; `cost` is the token cost
of each pool line in a packet and `labels` marks the gold evidence lines that are in the pool. `missing` (optional) is
the number of gold evidence lines that are not in the pool at all: such a question can never be fully covered.
"""
from __future__ import annotations
import numpy as np


def pack(scores, cost, budget: int) -> list[int]:
    """Indices packed into `budget` tokens, best score first; a line that does not fit is skipped, not a stop (the same
    rule as HybridReader._pack with no neighbours). Ties keep the pool order."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    out, used = [], 0
    for i in order.tolist():
        if used + cost[i] <= budget:
            out.append(i); used += cost[i]
    return out


def pack_diverse(scores, cost, groups, budget: int, max_per_group: int = 3) -> list[int]:
    """Score-ordered packing capped at `max_per_group` per group in pass 1, then filling remaining budget from deferred
    candidates in pass 2."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable").tolist()
    out, deferred, counts, used = [], [], {}, 0
    for i in order:
        g = groups[i]
        if counts.get(g, 0) < max_per_group and used + cost[i] <= budget:
            out.append(i)
            counts[g] = counts.get(g, 0) + 1
            used += cost[i]
        else:
            deferred.append(i)
    for i in deferred:
        if used + cost[i] <= budget:
            out.append(i)
            used += cost[i]
    return out


def covered(row, scores, budget: int) -> bool:
    if row.get("missing"):
        return False
    need = {i for i, y in enumerate(row["labels"]) if y}
    return need <= set(pack(scores, row["cost"], budget))


def tokens_to_cover(row, scores) -> float:
    """Tokens of the shortest score-ordered prefix that holds every gold line (inf if a gold line is not in the pool)."""
    need = {i for i, y in enumerate(row["labels"]) if y}
    if row.get("missing") or not need:
        return float("inf") if row.get("missing") else 0.0
    used = 0
    for i in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable").tolist():
        used += row["cost"][i]
        need.discard(i)
        if not need:
            return float(used)
    return float("inf")


def coverage_table(rows, score_key: str, budgets=(500, 1000, 1500, 2000, 3000)) -> dict:
    """Share of questions whose packet holds all gold evidence, per budget, plus the median tokens needed to cover."""
    rows = [r for r in rows if any(r["labels"]) or r.get("missing")]
    if not rows:
        return {"n": 0}
    out = {"n": len(rows)}
    for b in budgets:
        out[str(b)] = round(float(np.mean([covered(r, r[score_key], b) for r in rows])), 4)
    need = [tokens_to_cover(r, r[score_key]) for r in rows]
    finite = [x for x in need if np.isfinite(x)]
    out["median_tokens_to_cover"] = round(float(np.median(finite)), 1) if finite else None
    out["p90_tokens_to_cover"] = round(float(np.percentile(need, 90)), 1) if np.isfinite(np.percentile(need, 90)) else None
    return out

"""Learn a directed link from one retrieved turn to a supporting event."""
import re

import numpy as np

from .hybrid import tokenize

MULTI = re.compile(r"\b(?:before|after|between|both|order|chronological|since|changed?|"
                   r"previously|originally|instead|compare|difference|total|how many|"
                   r"how long|how often|first|last|latest|updated?|now|currently)\b", re.I)
CHANGE = re.compile(r"\b(?:actually|instead|changed?|updated?|no longer|now|"
                    r"rescheduled?|cancelled?|correction|moved|switched?)\b", re.I)


def event(turn):
    text = turn["text"]
    terms = frozenset(tokenize(text))
    return (terms, turn["speaker"].casefold(), turn.get("session"), turn.get("date"),
            bool(CHANGE.search(text)), any(t.isdigit() for t in terms))


def features(q, anchor, candidate):
    a, role, session, date, _, _ = anchor
    b, other, sid, day, change, number = candidate
    shared = a & b
    return (len(q & b), len((q - a) & b), len(shared & q), min(6, len(shared - q)),
            len(shared) / max(1, len(a | b)), role == other,
            session is not None and session == sid, bool(date and date == day),
            other == "user", change, number, min(100, len(b)) / 100)


def link_packet(question, chosen, scores, costs, indices, turns, budget, weights, *, trace=None, depth=32, skip_selected=False):
    """Keep two anchors and promote at most one short, distinct support from the top 32."""
    def stop(reason):
        if trace is not None:
            trace["reason"] = reason
        return chosen

    if len(chosen) < 3 or not MULTI.search(question):
        return stop("query")
    q = set(tokenize(question))
    topic = {word for word in q if not MULTI.fullmatch(word) and word not in {"many", "long", "often"}}
    if not topic:
        return stop("topic")
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:depth].tolist()
    anchor = event(turns[int(indices[chosen[0]])])
    if not (anchor[0] & topic):
        return stop("anchor")
    free = budget - sum(costs[j] for j in chosen[:2])
    candidates, rows = [], []
    for j in order:
        if (skip_selected and j in chosen) or j in chosen[:2] or costs[j] > min(220, free):
            continue
        other = event(turns[int(indices[j])])
        if other[0] == anchor[0] or not (other[0] & topic):
            continue
        if not ((other[0] - anchor[0]) & q or other[4] or other[5]):
            continue
        candidates.append(j)
        rows.append(features(q, anchor, other))
    if trace is not None:
        trace["candidates"] = candidates
    if not rows:
        return stop("eligible")
    logits = np.asarray(rows, dtype=float) @ weights[:-1] + weights[-1]
    best = int(np.argmax(logits))
    target = candidates[best]
    if trace is not None:
        trace["best"] = target
    if target in chosen:
        return stop("already_selected")
    if logits[best] <= 0:
        return stop("logit")
    # Replace only the minimum necessary suffix of the original selection.
    result = list(chosen)
    used = sum(costs[j] for j in result) + costs[target]
    while used > budget:
        used -= costs[result.pop()]
    if len(chosen) - len(result) > 1:
        return stop("cost")
    if trace is not None:
        trace["reason"] = "promoted"
    return result + [target]

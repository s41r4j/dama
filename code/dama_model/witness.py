"""Extractive, score-aware context reduction for FastNet assistant reads."""
from __future__ import annotations

import math
import re

from .adaptive import focus
from .hybrid import tokenize

# Open-ended requests can need many equally relevant, lexically similar lines.
_BROAD = re.compile(r"\b(?:all|every|each|list|summary|summari[sz]e|how many|how often|"
                    r"chronological|timeline|order|compare|differences?)\b", re.I)
_TIME = re.compile(r"\b(?:first|last|latest|earliest|recent\w*|current\w*|now|"
                   r"updated?|changed?|before|after|when|since|between)\b", re.I)


def compact_witnesses(question, chosen, logits, indices, turns):
    """Only remove lines. Keep strong hits and a witness for each query term per speaker.

    Input logits are raw FastNet scores, never adaptive ranks or fallback RRF.
    For time-sensitive questions also retain both ends of each role's strongest
    lexical matches. History positions, not retrieval ranks, define chronology.
    """
    if len(chosen) <= 4 or focus(question) == "advice" or _BROAD.search(question):
        return chosen
    terms = set(tokenize(question))
    if not terms or not all(math.isfinite(logits[j]) for j in chosen):
        return chosen
    ranked = sorted(chosen, key=lambda j: -logits[j])
    # A line must be below zero AND have <1/4 the odds of hit four to drop.
    floor = min(0., float(logits[ranked[3]]) - math.log(4))
    keep = {j for j in ranked if logits[j] >= floor}
    if len(keep) == len(chosen):
        return chosen
    seen = set()
    endpoints = {}
    temporal = _TIME.search(question)
    for j in ranked:
        turn = turns[int(indices[j])]
        role = turn["speaker"].strip().casefold()
        hits = terms.intersection(tokenize(turn["text"]))
        if not hits:
            continue
        for word in hits:
            if (role, word) not in seen:
                seen.add((role, word))
                keep.add(j)
        if temporal:
            n, left, right = endpoints.get(role, (0, j, j))
            if len(hits) > n:
                endpoints[role] = (len(hits), j, j)
            elif len(hits) == n:
                endpoints[role] = (n, min(left, j, key=indices.__getitem__),
                                    max(right, j, key=indices.__getitem__))
    for _, left, right in endpoints.values():
        keep.update((left, right))
    return [j for j in chosen if j in keep] if seen else chosen

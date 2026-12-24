"""Experimental v2 second hop over one history. No changes to the v1 reader."""
from collections import defaultdict
from dataclasses import dataclass

from .hybrid import entities, tokenize
from .memory import ntok, render_packet_lines


@dataclass(frozen=True)
class Bridge:
    anchor: str
    entity: str
    target: str
    ids: tuple[str, ...]
    text: str
    tokens: int


def _names(text):
    return {s.casefold() for s in entities(text) if len(s) >= 3 and s.isalpha()}


def bridge_packet(question, turns, selected, budget=1500):
    """Link a selected user statement to another session covering a missing query term.

    Input is one chronological list of Turn objects and the first-pass IDs.
    Return None to preserve the original packet. Only drop lines without query
    overlap and only if the full annotated replacement fits both token counts.
    """
    by = {t.id: t.as_dict(i) for i, t in enumerate(turns)}
    chosen = set(selected)
    if len(by) != len(turns) or not chosen <= by.keys():
        raise ValueError("expected unique turn IDs and known selections")
    query = set(tokenize(question))
    terms = {t.id: set(tokenize(t.text)) & query for t in turns}
    missing = query.difference(*(terms[k] for k in chosen))
    if not missing or not chosen:
        return None
    links = defaultdict(list)
    for t in turns:
        if t.speaker.casefold() == "user":
            for name in _names(t.text) - query:
                links[name].append(t)
    paths = []
    for name, group in links.items():
        if not 2 <= len(group) <= 4:
            continue
        for a in group:
            if a.id not in chosen or not terms[a.id]:
                continue
            for b in group:
                gain = len(terms[b.id] & missing)
                if gain and b.session != a.session:
                    paths.append((-gain, len(group), -len(terms[a.id]), -by[b.id]["i"], name, a.id, b.id))
    removable = sorted((k for k in chosen if not terms[k]),
                       key=lambda k: (by[k]["speaker"].casefold() == "user", by[k]["i"]))
    for _, _, _, _, name, anchor, target in sorted(paths):
        keep = chosen | {target}
        for drop in [None, *removable]:
            if drop is not None:
                keep.remove(drop)
            ids = tuple(k for k in by if k in keep)
            text, cost = render_packet_lines(by, ids)
            actual = ntok(text)
            if max(cost, actual) <= budget:
                return Bridge(anchor, name, target, ids, text, actual)
    return None

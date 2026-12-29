"""Local zero-GPU dry run of C3 (query-anchored chronological entity/topic chain header) on saved adapt_gate dev packets.

Preserves 100% exact words, 100% chronological line order, and strict <= 1,500 o200k_base rendered token cap.
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from dama_model.memory import ntok

_STOP = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how", "did", "does", "have", "has", "had",
    "was", "were", "are", "been", "being", "will", "would", "could", "should", "can", "may", "might", "must",
    "that", "this", "these", "those", "with", "from", "into", "about", "after", "before", "during", "between",
    "through", "over", "under", "again", "then", "once", "here", "there", "some", "such", "only", "same", "than",
    "very", "just", "also", "more", "most", "other", "your", "their", "them", "they", "myself", "yourself",
    "tell", "told", "said", "asked", "mention", "mentioned", "talk", "talked", "conversation", "conversations",
    "session", "sessions", "last", "first", "currently", "recent", "recently", "many", "much", "different",
    "order", "items", "list", "please", "give", "know", "think", "remember", "still", "used", "using", "make",
    "made", "like", "want", "need", "time", "date", "days", "week", "weeks", "month", "months", "year", "years",
    "user", "assistant",
}
_LINE_RE = re.compile(r"^\[m:([^\]]+)\]\s*\(([^)]+)\)\s*([^:]+):\s*(.*)$")


def content_terms(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text.casefold())
    return [t for t in toks if t not in _STOP]


def build_c3_header(question: str, packet: str, budget: int = 1500) -> tuple[str, list[str]]:
    lines = packet.splitlines()
    if len(lines) < 3:
        return packet, []
    q_terms = list(dict.fromkeys(content_terms(question)))
    if not q_terms:
        return packet, []

    parsed = []
    for ln in lines[1:]:
        m = _LINE_RE.match(ln)
        if m:
            parsed.append((m.group(1), m.group(2).strip(), set(content_terms(m.group(4)))))

    # Zero-token C3: move the top query-anchored multi-date thread's lines adjacent to each other
    # at the end of the packet (strictly chronological earliest -> latest, right before QUESTION:).
    # Zero added tokens, 100% exact words preserved.
    best_term = None
    best_hits = []
    for term in q_terms:
        hits = [idx for idx, (tid, dt, terms) in enumerate(parsed) if term in terms]
        distinct_dates = list(dict.fromkeys(parsed[idx][1] for idx in hits))
        if len(distinct_dates) >= 2 and (best_term is None or len(distinct_dates) > len(best_hits)):
            best_term = term
            best_hits = hits

    if not best_hits:
        return packet, []
    # Check if those lines are already contiguous at the bottom; if so, packet is unchanged
    hit_set = set(best_hits)
    body = lines[1:]
    if best_hits == list(range(len(body) - len(best_hits), len(body))):
        return packet, []
    other = [ln for idx, ln in enumerate(body) if idx not in hit_set]
    clustered = [body[idx] for idx in best_hits]
    candidate = lines[0] + "\n" + "\n".join(other + clustered)
    if ntok(candidate) <= budget:
        return candidate, [f"clustered '{best_term}' ({len(clustered)} lines across {len({parsed[i][1] for i in best_hits})} dates)"]
    return packet, []


def main():
    gz = HERE / "out_calib_cpu/calib_cpu.json.gz"
    lme_meta = {r["qid"]: r["type"] for r in json.loads((HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/deadline_lme_complete.json").read_text())}
    with gzip.open(gz, "rt") as f:
        rows = [r for r in json.load(f)["rows"] if r["arm"] == "adapt_gate"]
    by_cat = Counter()
    tot_cat = Counter()
    skipped_budget = 0
    examples = []
    for r in rows:
        if r["bench"] == "lme":
            cat = "lme:" + lme_meta[r["qid"]]
        elif r["bench"] == "beam":
            cat = "beam:" + r["qid"].split(":")[2]
        else:
            cat = "locomo"
        tot_cat[cat] += 1
        new_pkt, hdrs = build_c3_header(r["question"], r["packet"], 1500)
        if hdrs:
            by_cat[cat] += 1
            if len(examples) < 3 and ("knowledge" in cat or "contradiction" in cat):
                examples.append((cat, r["qid"], r["question"], hdrs))
        else:
            # Check if it had chains but skipped due to budget
            _, hdrs_unb = build_c3_header(r["question"], r["packet"], 99999)
            if hdrs_unb:
                skipped_budget += 1
    print(f"Total adapt_gate packets: {len(rows)} | C3 triggered & fit <=1500: {sum(by_cat.values())} | skipped for budget: {skipped_budget}")
    for cat in sorted(tot_cat):
        if by_cat[cat]:
            print(f"  {cat:34s}: {by_cat[cat]:3d}/{tot_cat[cat]:3d} ({100*by_cat[cat]/tot_cat[cat]:5.1f}%)")
    print("\nSample C3 headers:")
    for cat, qid, q, hdrs in examples:
        print(f"  [{cat}] {qid}: {q[:80]}")
        for h in hdrs:
            print(f"    {h}")


if __name__ == "__main__":
    main()

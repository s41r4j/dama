"""Offline selector diagnostics on a single full FastNet pass per dev question."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


def diagnose(m, style, bench, qid, q, evidence, weights):
    from dama_model.adaptive import adaptive_scores
    from dama_model.event_link import link_packet
    from dama_model.exchange import pack_provenance_gated
    from dama_model.memory import base_id
    from dama_model.metrics import pack

    rows, ms = m._prepare([q], include_items=False)
    probs, win = m._score(rows)
    row = rows[0]
    assert row["full"]
    idx, cost = row["idx"], row["cost"]
    turns = m._turns
    scores = probs[0]
    if style == "assistant":
        scores = adaptive_scores(q, scores, row, turns, False)
        chosen = pack_provenance_gated(q, scores, cost, [turns[i]["speaker"] for i in idx], m.budget)
    else:
        chosen = pack(scores, cost, m.budget)
    ids = [turns[i]["dia"] for i in idx]
    assert sorted(ids[j] for j in chosen) == sorted(m._finish(rows, probs, win, ms, style=style)[0]["ids"])
    neutral = weights.copy()
    neutral[6] = 0
    arms = {}
    for name, w, depth, skip in (("original", weights, 32, False), ("unseen", weights, 32, True),
                                 ("full", weights, None, True), ("no_session", neutral, None, True)):
        trace = {}
        selected = link_packet(q, chosen, scores, cost, idx, turns, m.budget, w,
                               trace=trace, depth=depth, skip_selected=skip)
        assert sum(cost[j] for j in selected) <= m.budget
        arms[name] = selected, trace

    # Labels enter only after all decisions.
    gold = set(map(str, evidence))
    keys = [d.rsplit(":", 1)[0] if bench == "beam" else base_id(d) for d in ids]
    def hits(js):
        return gold.intersection(keys[j] for j in js)
    before = hits(chosen)
    top = np.argsort(-np.asarray(scores), kind="stable")[:32]
    result = dict(bench=bench, qid=qid, gold=len(gold), base=len(before),
                  in_pool=len(gold.intersection(keys) - before), in_rank32=len(hits(top) - before))
    for name, (selected, trace) in arms.items():
        after = hits(selected)
        result[name] = dict(reason=trace["reason"], eligible=len(hits(trace.get("candidates", [])) - before),
                            added=len(after - before), lost=len(before - after))
    return result


def report(rows):
    root = Path(__file__).resolve().parent.parent / "dama_fast_2026-12-13/out_colab_stage1b"
    assert len(rows) == 1048
    for b in ("lme", "locomo", "beam"):
        group = [r for r in rows if r["bench"] == b]
        assert sorted(r["qid"] for r in group) == sorted(json.loads((root/f"{b}_qids.json").read_text()))
        print(b, "missing", sum(r["gold"] - r["base"] for r in group),
              "in pool", sum(r["in_pool"] for r in group), "top32", sum(r["in_rank32"] for r in group))
        for r in group:
            assert 0 <= r["in_rank32"] <= r["in_pool"] <= r["gold"] - r["base"]
        if b == "beam":
            outside = Counter()
            for r in group:
                outside[r["qid"].split(":")[2]] += r["gold"] - r["base"] - r["in_pool"]
            print("BEAM missing outside pool", outside.most_common())
        for name in ("original", "unseen", "full", "no_session"):
            print(name, dict(Counter(r[name]["reason"] for r in group)),
                  {k:sum(r[name][k] for r in group) for k in ("eligible", "added", "lost")})


if __name__ == "__main__":
    report(json.loads(Path("out_linkaudit_cpu/link_audit.json").read_text()))

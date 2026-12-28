"""Step 11 design sweep. Offline packet recall on routed j=0 development questions. No reader or timing claims.

Arms cross candidate chunk, dense key, dense query, session balance and line trimming. Null controls take the
asker's messages at random or evenly spaced, so a gain from "more user lines" is not credited to relevance.
"""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

BUDGET = 1500


def trim(text, n):
    if n is None or len(text) <= n:
        return text
    cut = text.rfind(" ", 0, n)
    return text[:cut if cut > n // 2 else n].rstrip(" ,;:") + "…"


def greedy(order, cost):
    out, used = [], 0
    for m in order:
        if used + cost[m] <= BUDGET:
            out.append(m); used += cost[m]
    return out


def balanced(score, sessions, cost, lam):
    import numpy as np
    queues = {}
    for m in np.argsort(-score, kind="stable").tolist():
        queues.setdefault(sessions[m], []).append(m)
    taken, at, out, used = dict.fromkeys(queues, 0), dict.fromkeys(queues, 0), [], 0
    while at:
        s = max(at, key=lambda k: score[queues[k][at[k]]] / (1 + lam * taken[k]) ** .5)
        m = queues[s][at[s]]
        if used + cost[m] <= BUDGET:
            out.append(m); used += cost[m]; taken[s] += 1
        at[s] += 1
        if at[s] == len(queues[s]):
            del at[s]
    return out


def compare(m, model, bench, style, questions):
    """Untimed control for every question, design arms for routed ones. Evidence is read only for scoring."""
    import numpy as np
    from dama_model.hybrid import _top
    from dama_model.memory import base_id, ntok, render
    from dama_model.timeline import TimelineIndex, is_timeline, topic
    m.deadline_ms = None
    key = (lambda t: t["dia"].rsplit(":", 1)[0]) if bench == "beam" else (lambda t: base_id(t["dia"]))
    index = clean = None
    out = []
    for qid, q, evidence in questions:
        gold = set(map(str, evidence))
        pk = m.packet(q, style)
        packed = {key(m._turn_by_id[d]) for d in pk["ids"]}
        routed = style == "assistant" and is_timeline(q)
        row = dict(bench=bench, qid=qid, question=q, gold=len(gold), routed=routed,
                   arms={"untimed": dict(hits=len(gold & packed), lines=len(pk["ids"]), tokens=pk["tokens"])})
        out.append(row)
        if not routed or not gold:
            continue
        turns = m._turns
        if index is None:
            index = TimelineIndex(turns, m._reader.vectors, m._reader.ntok)
            heads = [int(g[0]) for g in index.chunks]
            clean = np.asarray(model.encode_docs([f"user: {turns[i]['text']}" for i in heads]), dtype=np.float32)
            costs = {n: [ntok(render(dict(turns[i], text=trim(turns[i]["text"], n)))) + 1 for i in heads]
                     for n in (None, 160, 100)}
            mids = [key(turns[i]) for i in heads]
        n = len(heads)
        rng = random.Random(qid)
        qv = {"full": np.asarray(model.encode_query([q])[0], np.float32),
              "topic": np.asarray(model.encode_query([topic(q)])[0], np.float32)}
        bm = _top(index.sparse.bm25(topic(q)), 128, positive=True)
        sims = {}
        for name, v in qv.items():
            flat = index.vectors @ v
            sims["first", name], sims["best", name] = flat[index.starts], np.maximum.reduceat(flat, index.starts)
            sims["clean", name] = clean @ v

        def fuse(sim, lexical=True):
            s = np.zeros(n)
            for ranking in (_top(sim, n), *([bm] if lexical else [])):
                s[ranking] += 1. / (32 + np.arange(len(ranking)))
            return s

        def add(name, chosen, cost):
            row["arms"][name] = dict(hits=len({mids[j] for j in chosen} & gold), lines=len(chosen),
                                     tokens=sum(cost[j] for j in chosen))

        for size, cost in costs.items():
            tag = "" if size is None else f"/trim{size}"
            shuffled = list(range(n)); rng.shuffle(shuffled)
            add("null_random" + tag, greedy(shuffled, cost), cost)
            count = max(1, len(greedy(shuffled, cost)))
            even = [round(k * (n - 1) / max(1, count - 1)) for k in range(count)]
            add("null_even" + tag, greedy(list(dict.fromkeys(even)), cost), cost)
            for (vec, query), sim in sims.items():
                order = np.argsort(-fuse(sim), kind="stable").tolist()
                add(f"{vec}/{query}/rrf{tag}", greedy(order, cost), cost)
            for vec in ("best", "clean"):
                add(f"{vec}/topic/dense{tag}", greedy(np.argsort(-sims[vec, 'topic'], kind="stable").tolist(), cost), cost)
                for lam in (.1, .5):
                    add(f"{vec}/topic/rrf/bal{lam}{tag}",
                        balanced(fuse(sims[vec, "topic"]), index.sessions, cost, lam), cost)
    return out


def report(rows):
    root = Path(__file__).resolve().parent.parent / "dama_fast_2026-12-13/out_colab_stage1b"
    assert len(rows) == 1048
    for b in ("lme", "locomo", "beam"):
        assert sorted(r["qid"] for r in rows if r["bench"] == b) == sorted(json.loads((root / f"{b}_qids.json").read_text()))
    routed = [r for r in rows if r["routed"]]
    print("routed", len(routed), "of which ordering", sum(":event_ordering:" in r["qid"] for r in routed))
    table = []
    for arm in routed[0]["arms"]:
        rec = defaultdict(list)
        for r in routed:
            a = r["arms"][arm]
            assert a["tokens"] <= BUDGET
            for k in ("all", r["qid"].split(":")[0]):
                rec[k].append(a["hits"] / r["gold"])
        table.append((mean(rec["all"]), arm, mean(rec["beam100K"]), mean(rec["beam500K"]),
                      mean(r["arms"][arm]["lines"] for r in routed)))
    for all_, arm, small, big, lines in sorted(table, reverse=True):
        print(f"{arm:32s} macro recall {all_:.3f}  100K {small:.3f}  500K {big:.3f}  lines {lines:.0f}")


if __name__ == "__main__":
    report(json.loads((Path(__file__).parent / (sys.argv[1] if len(sys.argv) > 1 else "out_step11_cpu/step11.json")).read_text()))

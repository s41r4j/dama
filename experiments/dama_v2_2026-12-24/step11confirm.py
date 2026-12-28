"""One-time Step 11 check of the frozen timeline packet on j=1 ordering questions. Rules are in README, Step 11."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

FRACTION_GATE = .25


def run(model, data, beam_path, entries, out):
    from build_rows import turns_of
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory
    from dama_model.timeline import is_timeline
    from dmbm import beam
    questions = {}
    for split, indices in (("100K", range(2, 20)), ("500K", range(35))):
        dataset = beam.load(beam.download(split, data))
        for i in indices:
            conv = beam.conversation(dataset[i], split)
            questions[conv["hid"]] = conv["turns"], [q for q in beam.questions(dataset[i], conv["hid"])
                                                     if q["type"] == "event_ordering" and q["j"] == 1 and q["evidence"]]
    rows = []
    for n, e in enumerate(entries):
        raw, qs = questions.pop(e["hid"])
        turns = turns_of(raw)
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        m = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast, parallel_queries=True,
                       render_reserve_ms=10, compact_ids=True, stop_expired=True, advice_mode="adaptive",
                       provenance_pack=True)
        m.add(turns)
        DamaHub._restore_indexes(m, beam_path.parent / "beam_indexes" / e["directory"], e)
        assert not m._needs_build()
        m.prepare_annotations(count_tokens=True)
        t0 = time.perf_counter()
        index = m.prepare_timeline()
        build_ms = 1000 * (time.perf_counter() - t0)
        m.packet("When did the conversation begin?", "assistant")
        m.deadline_ms = 100
        rank = index.rank
        for q in qs:
            row = dict(qid=q["qid"], hid=e["hid"], question=q["question"], gold=len(q["evidence"]),
                       routed=is_timeline(q["question"]), build_ms=build_ms, messages=len(index.chunks), arms={})
            gold = set(map(str, q["evidence"]))

            def read(name, on):
                m.timeline = on
                t = time.perf_counter()
                pk = m.packet(q["question"], "assistant")
                ms = 1000 * (time.perf_counter() - t)
                assert pk["tokens"] <= 1500 and pk["rendered_tokens"] <= 1500
                hits = len(gold & {d.rsplit(":", 1)[0] for d in pk["ids"]})
                row["arms"][name] = dict(hits=hits, ms=ms, degraded=pk["degraded"], route=pk.get("route"),
                                         lines=len(pk["ids"]), rendered=pk["rendered_tokens"], packet=pk["text"],
                                         stages=pk["ms"])
            for name, on in ((("control", False), ("timeline", True)) if n % 2 else (("timeline", True), ("control", False))):
                read(name, on)
            if row["routed"]:
                firsts = [int(g[0]) for g in index.chunks]
                shuffled = firsts[:]; random.Random(q["qid"]).shuffle(shuffled)
                k = max(1, row["arms"]["timeline"]["lines"])
                even = [firsts[round(j * (len(firsts) - 1) / max(1, k - 1))] for j in range(k)]
                for name, order in (("null_random", shuffled), ("null_even", list(dict.fromkeys(even)))):
                    index.rank = lambda *_: order
                    read(name, True)
                index.rank = rank
            rows.append(row)
        m.close()
        if n % 10 == 9:
            print("histories", n + 1, "rows", len(rows), flush=True)
    assert not questions
    (out / "step11confirm.json").write_text(json.dumps(rows))


def report(rows):
    import numpy as np
    assert len({r["qid"] for r in rows}) == len(rows) and all(":event_ordering:1" in r["qid"] for r in rows)
    print("questions", len(rows), "histories", len({r["hid"] for r in rows}), "routed", sum(r["routed"] for r in rows),
          "index build ms p50/max", np.percentile([r["build_ms"] for r in rows], [50, 100]).round(1))
    # Unrouted questions keep the control packet, so all questions count.
    recall = lambda a: np.array([r["arms"][a if a in r["arms"] else "control"]["hits"] / r["gold"] for r in rows])
    pick = np.random.default_rng(0).integers(0, len(rows), (10000, len(rows)))
    ours, passed = recall("timeline"), {}
    for size in ("", "beam100K", "beam500K"):
        keep = np.array([r["qid"].startswith(size) for r in rows])
        print(size or "all", {a: round(float(recall(a)[keep].mean()), 3) for a in ("control", "timeline", "null_random", "null_even")})
    for a in ("control", "null_random", "null_even"):
        d = ours - recall(a)
        low, high = np.percentile(d[pick].mean(1), [2.5, 97.5])
        print(f"timeline - {a}: {100*d.mean():+.1f} pp [{100*low:+.1f}, {100*high:+.1f}]")
        passed[f"beats {a}"] = bool(low > 0 if a == "control" else d.mean() > 0)
    passed["recall >= 25%"] = bool(ours.mean() >= FRACTION_GATE)
    t = [r["arms"]["timeline"] for r in rows if r["routed"]]
    c = [r["arms"]["control"] for r in rows]
    print("timeline ms p50/p95/max", np.percentile([x["ms"] for x in t], [50, 95, 100]).round(1), "lines", np.mean([x["lines"] for x in t]).round(1),
          "| control ms p95", np.percentile([x["ms"] for x in c], 95).round(1), "fallbacks", sum(x["degraded"] for x in c))
    passed["no late or over-budget routed read"] = all(x["ms"] <= 100 and x["rendered"] <= 1500 for x in t)
    print(json.dumps(passed, indent=1))


if __name__ == "__main__":
    here = Path(__file__).parent
    first = json.loads((here / "out_step11confirm_cpu/step11confirm.json").read_text())
    if len(sys.argv) == 1:
        report(first)
    else:                                            # timing rerun: the selected packets must not have changed
        again = json.loads((here / sys.argv[1] / "step11confirm.json").read_text())
        old = {r["qid"]: r["arms"]["timeline"]["packet"] for r in first}
        same = sum(old[r["qid"]] == r["arms"]["timeline"]["packet"] for r in again)
        print("identical timeline packets", same, "/", len(old))
        report(again)

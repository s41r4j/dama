"""Step 11 j=0 ceiling test: fixed opening-chunk timeline packets on the 53 BEAM event_ordering:0 dev questions.

Generates step11j0_cpu.json.gz on private Kaggle CPU (zero GPU), then stages a 53-prompt dual-T4 reader+judge
run paired against verified adapt_gate control scores from Step 6 (out_calib_cpu + out_step6_reader).
Pre-registered kill threshold: require >= +15.0 pp over adapt_gate on event_ordering:0 before investing in
a query classifier, incremental indexing, or DamaHub wiring.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KILL_THRESHOLD_PP = 15.0


def run(model, data, beam_path, entries, out):
    from build_rows import turns_of
    from dama_model.hub import DamaHub
    from dama_model.memory import TIMELINE_HEAD, DamaMemory
    from dmbm.beam import READER_SYSTEM
    from eval_stage1b import benchmark

    beam_groups = {hid: (raw, qs) for hid, raw, qs in benchmark("beam", data)}
    rows = []
    for n, e in enumerate(entries):
        raw, qs = beam_groups.pop(e["hid"])
        turns = turns_of(raw)
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        eo = [(qid, q, ev) for qid, q, ev in qs if ":event_ordering:" in qid]
        assert len(eo) == 1, (e["hid"], len(eo))
        m = DamaMemory(
            model.encode_docs, model.encode_query, fast=model.fast, parallel_queries=True,
            render_reserve_ms=10, compact_ids=True, stop_expired=True, advice_mode="adaptive",
            provenance_pack=True, timeline=True,
        )
        try:
            m.add(turns)
            DamaHub._restore_indexes(m, beam_path.parent / "beam_indexes" / e["directory"], e)
            assert not m._needs_build()
            m.prepare_annotations(count_tokens=True)
            t0 = time.perf_counter()
            index = m.prepare_timeline()
            build_ms = 1000.0 * (time.perf_counter() - t0)
            m.packet("When did the conversation begin?", "assistant")
            m.deadline_ms = 100
            for qid, q, ev in eo:
                gold = set(map(str, ev))
                t = time.perf_counter()
                pk = m.packet(q, "assistant")
                ms = 1000.0 * (time.perf_counter() - t)
                assert pk.get("route") == "timeline", qid
                assert 0 < pk["rendered_tokens"] <= 1500 and pk["tokens"] <= 1500, (qid, pk["rendered_tokens"], pk["tokens"])
                assert all(d.endswith(":0") for d in pk["ids"]), (qid, [d for d in pk["ids"] if not d.endswith(":0")][:3])
                assert pk["text"].startswith(TIMELINE_HEAD) and "exact words" not in pk["text"], qid
                hits = len(gold & {d.rsplit(":", 1)[0] for d in pk["ids"]})
                rows.append({
                    "bench": "beam",
                    "arm": "timeline",
                    "qid": qid,
                    "hid": e["hid"],
                    "question": q,
                    "packet": pk["text"],
                    "rules": READER_SYSTEM,
                    "ids": pk["ids"],
                    "budget_tokens": pk["tokens"],
                    "rendered_tokens": pk["rendered_tokens"],
                    "ms": round(ms, 3),
                    "build_ms": round(build_ms, 3),
                    "degraded": bool(pk["degraded"]),
                    "evidence_hits": hits,
                    "evidence_total": len(gold),
                    "evidence_all": bool(hits == len(gold)) if gold else None,
                    "stages": pk["ms"],
                    "messages": len(index.chunks),
                })
        finally:
            m.close()
        if n % 10 == 9:
            print(f"[step11j0] histories {n + 1}/{len(entries)} rows={len(rows)}", flush=True)
    assert not beam_groups and len(rows) == 53
    with gzip.open(out / "step11j0_cpu.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"mode": "step11j0", "rows": rows}, f)
    ms_vals = [r["ms"] for r in rows]
    build_vals = [r["build_ms"] for r in rows]
    rec = [r["evidence_hits"] / r["evidence_total"] for r in rows]
    print(
        f"[step11j0] done: n={len(rows)} recall={100*np.mean(rec):.2f}% "
        f"ms p50/p95/max={np.percentile(ms_vals, [50, 95, 100]).round(1).tolist()} "
        f"build_ms p50/max={np.percentile(build_vals, [50, 100]).round(1).tolist()} "
        f"late={sum(x > 100 for x in ms_vals)}",
        flush=True,
    )


def cpu_report():
    gz = HERE / "out_step11j0_cpu/step11j0_cpu.json.gz"
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    assert len(rows) == 53
    rec = np.array([r["evidence_hits"] / r["evidence_total"] for r in rows])
    s100 = np.array([r["qid"].startswith("beam100K:") for r in rows])
    s500 = np.array([r["qid"].startswith("beam500K:") for r in rows])
    ms = np.array([r["ms"] for r in rows])
    bms = np.array([r["build_ms"] for r in rows])
    print(f"n={len(rows)} recall all={100*rec.mean():.2f}% 100K={100*rec[s100].mean():.2f}% 500K={100*rec[s500].mean():.2f}%")
    print(f"hits={sum(r['evidence_hits'] for r in rows)}/{sum(r['evidence_total'] for r in rows)} complete={sum(r['evidence_all'] for r in rows)}/53")
    print(f"lines mean={np.mean([len(r['ids']) for r in rows]):.1f} rendered max={max(r['rendered_tokens'] for r in rows)}")
    print(f"ms p50/p95/max={np.percentile(ms, [50, 95, 100]).round(1).tolist()} late={int((ms > 100).sum())}")
    print(f"build_ms p50/max={np.percentile(bms, [50, 100]).round(1).tolist()}")


def manifest():
    sys.path.insert(0, str(HERE))
    from v2_step6 import verified_scores

    key, scores = verified_scores()
    gz = HERE / "out_step11j0_cpu/step11j0_cpu.json.gz"
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    assert len(rows) == 53
    seen = set(scores)
    jobs = []
    for r in rows:
        assert 0 < r["rendered_tokens"] <= 1500 and r["budget_tokens"] <= 1500
        h = key("beam", r)
        if h not in seen:
            seen.add(h)
            jobs.append(["step11j0_cpu.json.gz", "beam", r["qid"], "timeline", h])
    return jobs


def verify():
    sys.path.insert(0, str(HERE))
    from v2_step3_report import _validate, fingerprint
    from v2_step6 import verified_scores

    key, scores = verified_scores()
    expected = {j[-1] for j in manifest()}
    out_path = HERE / "out_step11_reader/v2step11_beam_complete.json"
    for r in json.loads(out_path.read_text()):
        _validate("beam", r)
        h = fingerprint("beam", r)
        expected.remove(h)
        scores[h] = r["score"]
    assert not expected, f"Missing {len(expected)} judged prompts"

    with gzip.open(HERE / "out_calib_cpu/calib_cpu.json.gz", "rt", encoding="utf-8") as f:
        ctrl = {r["qid"]: r for r in json.load(f)["rows"]
                if r["bench"] == "beam" and r["arm"] == "adapt_gate" and ":event_ordering:" in r["qid"]}
    with gzip.open(HERE / "out_step11j0_cpu/step11j0_cpu.json.gz", "rt", encoding="utf-8") as f:
        tl = {r["qid"]: r for r in json.load(f)["rows"]}
    assert set(ctrl) == set(tl) and len(tl) == 53

    qids = sorted(tl)
    s0 = np.array([scores[key("beam", ctrl[q])] for q in qids])
    s1 = np.array([scores[key("beam", tl[q])] for q in qids])
    d = s1 - s0
    pick = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
    lo, hi = np.percentile(d[pick].mean(1), [2.5, 97.5])
    delta_pp = 100.0 * float(d.mean())
    print(f"BEAM event_ordering:0 (n=53): adapt_gate={100*s0.mean():.2f}% -> timeline={100*s1.mean():.2f}%")
    print(f"Delta: {delta_pp:+.2f} pp  95% CI [{100*lo:+.2f}, {100*hi:+.2f}]  wins={int((d > 1e-9).sum())} losses={int((d < -1e-9).sum())} ties={int((np.abs(d) <= 1e-9).sum())}")
    for prefix in ("beam100K:", "beam500K:"):
        mask = np.array([q.startswith(prefix) for q in qids])
        print(f"  {prefix[:-1]} (n={int(mask.sum())}): {100*s0[mask].mean():.2f}% -> {100*s1[mask].mean():.2f}% ({100*(s1[mask]-s0[mask]).mean():+.2f} pp)")
    print(f"Kill threshold (>= +{KILL_THRESHOLD_PP:.1f} pp): {'PASS' if delta_pp >= KILL_THRESHOLD_PP else 'FAIL'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if cmd == "cpu":
        cpu_report()
    elif cmd == "stage":
        from pack_v2_step3_reader import main
        main(manifest(), step=11)
    elif cmd == "verify":
        verify()
    else:
        raise SystemExit(f"Unknown command: {cmd}")

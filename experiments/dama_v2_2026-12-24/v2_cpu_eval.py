"""Private Kaggle CPU validation for DAMA v2 Step 1 (provenance packing) and Step 2 (exchange retrieval).

Runs on GPU-built dev indexes across all 1,048 pinned dev questions (LME 218, LoCoMo 300, BEAM 530)
with balanced arm order, independent warmups, prepared annotations/counts, compact IDs, 10 ms render reserve,
and 100 ms deadline. Zero GPU/TPU/Colab usage; no holdout rows touched.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def _percentile(values, p):
    if not values:
        return 0.0
    return round(float(np.percentile(values, p)), 3)


def _summarize_rows(rows):
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    out = {}
    for arm, rs in sorted(by_arm.items()):
        groups = {"all": rs}
        for b in ("lme", "locomo", "beam"):
            sub = [r for r in rs if r["bench"] == b]
            if sub:
                groups[b] = sub
        for sz in ("beam100K", "beam500K"):
            sub = [r for r in rs if r["bench"] == "beam" and r["hid"].startswith(sz + ":")]
            if sub:
                groups[sz] = sub
        arm_sum = {}
        for gname, g in groups.items():
            times = [r["ms"] for r in g]
            pool_ms = [r["stages"].get("pool", 0.0) for r in g]
            pack_ms = [r["stages"].get("pack", 0.0) for r in g]
            ann = [r for r in g if r["evidence_all"] is not None]
            arm_sum[gname] = {
                "n": len(g),
                "p50_ms": _percentile(times, 50),
                "p95_ms": _percentile(times, 95),
                "pool_p50_ms": _percentile(pool_ms, 50),
                "pool_p95_ms": _percentile(pool_ms, 95),
                "pack_p95_ms": _percentile(pack_ms, 95),
                "fallbacks": sum(r["degraded"] for r in g),
                "late": sum(t > 100.0 for t in times),
                "over_budget": sum(r["budget_tokens"] > 1500 for r in g),
                "over_rendered": sum(r["rendered_tokens"] > 1500 for r in g),
                "complete": sum(r["evidence_all"] is True for r in ann),
                "annotated": len(ann),
            }
        out[arm] = arm_sum
    return out


def _beam_cheapest_gold_tokens(turns, ntoks, gold_mids):
    """Minimum possible token sum across 1 chunk per cited message (cheapest possible full-coverage cost)."""
    by_mid = defaultdict(list)
    for i, t in enumerate(turns):
        by_mid[t["dia"].rsplit(":", 1)[0]].append(int(ntoks[i]))
    total = 0
    for g in gold_mids:
        cs = by_mid.get(g)
        if not cs:
            return None
        total += min(cs)
    return total


def run_eval(mode: str, work: Path, data: Path, root: Path, out: Path):
    from build_rows import turns_of
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory, base_id
    from dmbm.beam import READER_SYSTEM
    from eval_stage1b import benchmark

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(
        fast_dir=work / "B",
        device="cpu",
        onnx_dir=work / "ort",
        onnx_quant="int8",
        bge_threads=1,
        colbert_spin=True,
    )
    if mode == "step9":
        from train_links import fit
        source, = Path("/kaggle/input").rglob("support.bin")
        weights = fit(source, out)
    manifest = json.loads((root / "dev_index_manifest.json").read_text())
    assert model.fast.fingerprint() == manifest["model"]

    beam_path, = Path("/kaggle/input").rglob("beam_index_manifest.json")
    beam_manifest = json.loads(beam_path.read_text())
    assert beam_manifest["model"] == manifest["model"]

    pinned = {}
    for bench in ("lme", "locomo", "beam"):
        pinned[bench] = json.loads((work / f"experiments/dama_fast_2026-12-13/out_colab_stage1b/{bench}_qids.json").read_text()) \
            if (work / f"experiments/dama_fast_2026-12-13/out_colab_stage1b/{bench}_qids.json").exists() else None

    entries = [e for e in manifest["histories"] if e["bench"] in ("lme", "locomo")]
    entries.extend(dict(e, bench="beam") for e in beam_manifest["histories"])
    if mode == "step11confirm":
        from step11confirm import run
        run(model, data, beam_path, beam_manifest["histories"], out)
        return
    if mode == "step11j0":
        from step11j0 import run
        run(model, data, beam_path, beam_manifest["histories"], out)
        return
    beam_groups = {hid: (raw, qs) for hid, raw, qs in benchmark("beam", data)}

    if mode == "step11":
        from step11 import compare as compare_timeline
        arms = [("adapt_gate", dict(advice_mode="adaptive", provenance_pack=True))]
    elif mode == "step10pack":
        from dama_model.event_pool import EventPool
        common = dict(advice_mode="adaptive", provenance_pack=True)
        arms = [("adapt_gate", common), ("local", common)]
    elif mode == "step10":
        from dama_model.event_pool import EventPool
        from step10 import compare
        arms = [("base", {})]
    elif mode == "linkaudit":
        from link_audit import diagnose
        checkpoint, = Path("/kaggle/input").rglob("event_link.json")
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == "f802ae2cc699968f5d7049acd0f4fd96d5946943eb81608af2141370bcaf5100"
        weights = np.array(json.loads(checkpoint.read_text())["weights"])
        arms = [("adapt_gate", dict(advice_mode="adaptive", provenance_pack=True))]
    elif mode == "provenance":
        arms = [
            ("base", dict(advice_mode="off", provenance_pack=False, exchange_retrieval=False)),
            ("adaptive", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=False)),
            ("prov", dict(advice_mode="off", provenance_pack=True, exchange_retrieval=False)),
            ("adapt_prov", dict(advice_mode="adaptive", provenance_pack=True, exchange_retrieval=False)),
        ]
    elif mode == "exchange":
        arms = [
            ("base", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=False, exchange_include_reply=False)),
            ("exch", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=True, exchange_include_reply=False)),
            ("exch_reply", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=True, exchange_include_reply=True)),
            ("exch_prov", dict(advice_mode="adaptive", provenance_pack=True, exchange_retrieval=True, exchange_include_reply=False)),
        ]
    elif mode == "calib":
        arms = [
            ("adapt", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=False)),
            ("adapt_gate", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=False)),
            ("exch_legacy", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=True, exchange_rrf_mode="legacy")),
            ("exch_tail", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=True, exchange_rrf_mode="tail")),
        ]
    elif mode == "step9":
        common = dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True)
        arms = [("adapt_gate", common), ("linked", dict(common, event_weights=weights))]
    elif mode == "unified":
        common = dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True)
        arms = [
            ("adapt_gate", common),
            ("adapt_unified", common),
        ]
    elif mode == "step8":
        common = dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True)
        arms = [("adapt_gate", common), ("witness", dict(common, witness_pack=True))]
    elif mode in ("step5", "step7"):
        from dama_model.fast import FastNet, FastSelector
        res_selectors = {}
        for rname in ("res_base", "res_budget"):
            rjson, = Path("/kaggle/input").rglob(f"fastnet_{rname}/fastnet.json")
            rdir = rjson.parent
            rinfo = json.loads(rjson.read_text())
            assert rinfo["colbert_sha"] == manifest["model"]["colbert_sha"]
            assert rinfo["pool_factor"] == manifest["model"]["pool_factor"]
            assert rinfo["dim"] == manifest["model"]["dim"]
            rnet = FastNet(
                d=int(rinfo["args"].get("d", 128)),
                layers=int(rinfo["args"].get("layers", 2)),
                dim=int(rinfo["dim"]),
                residual_dim=int(rinfo["residual_dim"]),
                residual_hidden=int(rinfo["residual_hidden"]),
            )
            rnet.load_state_dict(torch.load(rdir / "fastnet.pt", map_location="cpu", weights_only=True))
            rsel = FastSelector(model.fast.colbert, rnet, device="cpu")
            assert rsel.fingerprint()["fastnet_sha"] == rinfo["fastnet_sha"]
            res_selectors[rname] = rsel
            print(f"[step5] loaded {rname} fastnet_sha={rinfo['fastnet_sha']}", flush=True)
        arms = [
            ("adapt", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=False, _fast=model.fast)),
            ("det_ctrl", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=True, exchange_rrf_mode="tail", _fast=model.fast)),
            ("res_base_gate", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=True, exchange_rrf_mode="tail", _fast=res_selectors["res_base"])),
            ("res_budget_gate", dict(advice_mode="adaptive", provenance_pack=True, provenance_gate=True, exchange_retrieval=True, exchange_rrf_mode="tail", _fast=res_selectors["res_budget"])),
            ("res_budget_pure", dict(advice_mode="adaptive", provenance_pack=False, exchange_retrieval=True, exchange_rrf_mode="tail", _fast=res_selectors["res_budget"])),
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "step7":
        arms = [a for a in arms if a[0] in ("det_ctrl", "res_base_gate")]

    random.Random(20261225).shuffle(entries)
    rows = []
    beam_diag = []
    lme_unrestricted = []

    t_start = time.perf_counter()
    for i, e in enumerate(entries):
        bench = e["bench"]
        style = "two_people" if bench == "locomo" else "assistant"
        if bench == "beam":
            folder = beam_path.parent / "beam_indexes" / e["directory"]
            raw, questions = beam_groups.pop(e["hid"])
            turns = turns_of(raw)
        else:
            folder = root / "dev_indexes" / e["directory"]
            turns, questions = json.loads((folder / "inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        assert [q[0] for q in questions] == e["qids"]

        # Balanced rotation of arm order per history
        rot = i % len(arms)
        ordered_arms = arms[rot:] + arms[:rot]
        for position, (arm_name, kw) in enumerate(ordered_arms):
            arm_kw = dict(kw)
            fast_sel = arm_kw.pop("_fast", model.fast)
            m = DamaMemory(
                model.encode_docs,
                model.encode_query,
                fast=fast_sel,
                parallel_queries=True,
                render_reserve_ms=10,
                compact_ids=True,
                stop_expired=True,
                **arm_kw,
            )
            try:
                t_res = time.perf_counter()
                m.add(turns)
                DamaHub._restore_indexes(m, folder, e)
                assert not m._needs_build()
                if mode == "unified" and arm_name == "adapt_unified":
                    m.unified_dense = True
                    m._reader.vectors = m._fast_store.dense_means()
                    m.encode_query = model.fast.colbert.embed_queries
                    m._reader.encode_query = model.fast.colbert.embed_queries
                if mode == "step10pack" and arm_name == "local":
                    m._reader.event_pool = EventPool(m._turns, m._reader.vectors)
                if mode == "step10":
                    events = EventPool(m._turns, m._reader.vectors)
                    for qid, q, evidence in questions:
                        rows.append(compare(m, events, bench, qid, q, evidence))
                    del events
                    continue
                if mode == "step11":
                    rows.extend(compare_timeline(m, model, bench, style, questions))
                    continue
                m.prepare_annotations(count_tokens=True)
                restore_ms = 1000.0 * (time.perf_counter() - t_res)
                warm = "When did the conversation begin?"
                assert all(q != warm for _, q, _ in questions)
                m.deadline_ms = None
                m.packet(warm, style)
                m.deadline_ms = 100
                for qid, q, evidence in questions:
                    if mode == "linkaudit":
                        m.deadline_ms = None
                        rows.append(diagnose(m, style, bench, qid, q, evidence, weights))
                        continue
                    t0 = time.perf_counter()
                    pk = m.packet(q, style)
                    elapsed = 1000.0 * (time.perf_counter() - t0)
                    assert pk["tokens"] <= 1500 and pk["ms"]["index"] == 0
                    gold = set(map(str, evidence))
                    packed = {tid.rsplit(":", 1)[0] if bench == "beam" else base_id(tid) for tid in pk["ids"]}
                    rules = READER_SYSTEM if bench == "beam" else m.messages(q, style, packet=pk)[0]["content"]
                    sha = hashlib.sha256(pk["text"].encode()).hexdigest()
                    user_tok = sum(int(m._reader.ntok[m._turn_by_id[tid]["i"]]) for tid in pk["ids"]
                                   if m._turn_by_id[tid]["speaker"].casefold() == "user")
                    rows.append({
                        "bench": bench,
                        "qid": qid,
                        "hid": e["hid"],
                        "arm": arm_name,
                        "position": position,
                        "question": q,
                        "ms": round(elapsed, 3),
                        "restore_ms": round(restore_ms, 3),
                        "stages": {k: round(float(v), 3) for k, v in pk["ms"].items()},
                        "degraded": bool(pk["degraded"]),
                        "budget_tokens": int(pk["tokens"]),
                        "rendered_tokens": int(pk["rendered_tokens"]),
                        "user_tokens": int(user_tok),
                        "evidence_all": (gold <= packed) if gold else None,
                        "evidence_hits": len(gold & packed) if gold else 0,
                        "evidence_total": len(gold),
                        "ids": pk["ids"],
                        "sha": sha,
                        "packet": pk["text"],
                        "rules": rules,
                    })
                # Unrestricted LME parity check for provenance mode
                if mode == "provenance" and bench == "lme" and arm_name in ("base", "prov"):
                    m.deadline_ms = None
                    for qid, q, evidence in questions:
                        pk = m.packet(q, style)
                        gold = set(map(str, evidence))
                        packed = {base_id(tid) for tid in pk["ids"]}
                        lme_unrestricted.append({
                            "qid": qid,
                            "arm": arm_name,
                            "evidence_all": (gold <= packed) if gold else None,
                            "ids": pk["ids"],
                            "budget_tokens": int(pk["tokens"]),
                        })
            finally:
                m.close()

        # Offline BEAM candidate-recall & cheapest-cited-fit diagnostic (runs AFTER timed 100 ms reads)
        if mode == "exchange" and bench == "beam":
            diag_configs = [
                ("base", dict(exchange_retrieval=False, exchange_include_reply=False, adaptive_dense_k=False)),
                ("exch", dict(exchange_retrieval=True, exchange_include_reply=False, adaptive_dense_k=False)),
                ("exch_reply", dict(exchange_retrieval=True, exchange_include_reply=True, adaptive_dense_k=False)),
                ("adaptive_ceil", dict(exchange_retrieval=False, exchange_include_reply=False, adaptive_dense_k=True)),
            ]
            per_q = {qid: {"qid": qid, "hid": e["hid"], "cat": qid.split(":")[2], "gold": len(set(map(str, ev))), "arms": {}}
                     for qid, _, ev in questions}
            cheapest_done = False
            for dname, dkw in diag_configs:
                dm = DamaMemory(
                    model.encode_docs, model.encode_query, fast=model.fast,
                    parallel_queries=False, compact_ids=True, **dkw,
                )
                try:
                    dm.add(turns)
                    DamaHub._restore_indexes(dm, folder, e)
                    assert not dm._needs_build()
                    if not cheapest_done:
                        for qid, _, ev in questions:
                            gold = set(map(str, ev))
                            per_q[qid]["cheapest_gold_tokens"] = _beam_cheapest_gold_tokens(turns, dm._reader.ntok, gold) if gold else 0
                        cheapest_done = True
                    for qid, q, ev in questions:
                        gold = set(map(str, ev))
                        r_rows, r_ms = dm._prepare([q], include_items=False)
                        row = r_rows[0]
                        cand_mids = {turns[int(idx_i)]["dia"].rsplit(":", 1)[0] for idx_i in row["idx"].tolist()}
                        probs, win = dm._score(r_rows)
                        fin = dm._finish(r_rows, probs, win, r_ms, degraded=False, style="assistant")[0]
                        pkt_mids = {tid.rsplit(":", 1)[0] for tid in fin["ids"]}
                        per_q[qid]["arms"][dname] = {
                            "pool": int(len(row["idx"])),
                            "pool_ms": round(float(r_ms["pool"]), 3),
                            "cand_hits": len(gold & cand_mids) if gold else 0,
                            "cand_full": (gold <= cand_mids) if gold else None,
                            "pkt_hits": len(gold & pkt_mids) if gold else 0,
                            "pkt_full": (gold <= pkt_mids) if gold else None,
                        }
                finally:
                    dm.close()
            beam_diag.extend(per_q.values())

        if (i + 1) % 30 == 0 or (i + 1) == len(entries):
            print(f"[{mode}] histories {i + 1}/{len(entries)} rows={len(rows)} elapsed={(time.perf_counter() - t_start)/60:.1f}m", flush=True)

    assert not beam_groups
    expected_total = len(arms) * 1048
    assert len(rows) == expected_total, (len(rows), expected_total)
    if mode == "step10":
        assert len({(r["bench"],r["qid"]) for r in rows}) == 1048
        (out / "step10.json").write_text(json.dumps(rows))
        return
    if mode == "step11":
        assert len({(r["bench"], r["qid"]) for r in rows}) == 1048
        (out / "step11.json").write_text(json.dumps(rows))
        return
    if mode == "linkaudit":
        assert len({(r["bench"], r["qid"]) for r in rows}) == 1048
        (out / "link_audit.json").write_text(json.dumps(rows))
        return
    summary = _summarize_rows(rows)
    payload = {
        "mode": mode,
        "model": manifest["model"],
        "summary": summary,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "affinity": len(os.sched_getaffinity(0)),
        "rows": rows,
    }
    if lme_unrestricted:
        payload["lme_unrestricted"] = lme_unrestricted
        u_sum = {}
        for an in ("base", "prov"):
            sub = [r for r in lme_unrestricted if r["arm"] == an and r["evidence_all"] is not None]
            u_sum[an] = f"{sum(r['evidence_all'] for r in sub)}/{len(sub)}"
        payload["lme_unrestricted_summary"] = u_sum
        print("LME_UNRESTRICTED:", json.dumps(u_sum), flush=True)

    out_gz = out / f"{mode}_cpu.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    (out / f"{mode}_summary.json").write_text(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)

    if beam_diag:
        assert len(beam_diag) == 530
        diag_summary = {}
        for dname in ("base", "exch", "exch_reply", "adaptive_ceil"):
            by_cat = defaultdict(lambda: Counter())
            for r in beam_diag:
                a = r["arms"][dname]
                c = by_cat[r["cat"]]
                c["n"] += 1
                c["pool_sum"] += a["pool"]
                if r["gold"] > 0:
                    c["ann"] += 1
                    c["gold_tot"] += r["gold"]
                    c["cand_hits"] += a["cand_hits"]
                    c["cand_full"] += int(bool(a["cand_full"]))
                    c["pkt_hits"] += a["pkt_hits"]
                    c["pkt_full"] += int(bool(a["pkt_full"]))
                    if r["cheapest_gold_tokens"] is not None and r["cheapest_gold_tokens"] <= 1500:
                        c["fit_1500"] += 1
            tot = Counter()
            for c in by_cat.values():
                tot.update(c)
            diag_summary[dname] = {"total": dict(tot), "by_cat": {k: dict(v) for k, v in sorted(by_cat.items())}}
        (out / "beam_recall_diag.json").write_text(json.dumps({"summary": diag_summary, "rows": beam_diag}))
        print("BEAM_DIAG_TOTALS:", json.dumps({k: v["total"] for k, v in diag_summary.items()}, indent=2), flush=True)

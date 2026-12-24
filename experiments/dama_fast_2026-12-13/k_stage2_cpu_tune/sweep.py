"""Measure each pinned warm read and save the exact CPU packets for paired judging."""
import hashlib
import json
from pathlib import Path
import resource
import time


def sweep(mode, work, data, beam_root):
    import torch
    import numpy as np
    from build_rows import turns_of
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory, base_id
    from eval_stage1b import benchmark

    torch.set_num_threads(int(mode.split("_")[-1]))
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work / "B", device="cpu", onnx_dir=work / "ort", onnx_quant="int8",
                            bge_threads=1 if not mode.startswith("parallel") else None,
                            colbert_spin=mode.startswith("spin"))
    beam_manifest = json.loads((beam_root / "beam_index_manifest.json").read_text())
    assert model.fast.fingerprint() == beam_manifest["model"]
    if "lme" in FROZEN:
        dev_path, = Path("/kaggle/input").rglob("dev_index_manifest.json")
        dev_manifest = json.loads(dev_path.read_text())
        previous, = Path("/kaggle/input").rglob("beam_cpu_packets.json")
        report = json.loads(previous.read_text())
        assert report["mode"] == mode and report["model"] == dev_manifest["model"] == beam_manifest["model"]
        entries, rows = dev_manifest["histories"], report["rows"]
        target = "cpu_packets.json"
    else:
        beam_groups = {hid: (raw, qs) for hid, raw, qs in benchmark("beam", data)}
        entries, rows = beam_manifest["histories"], []
        target = "beam_cpu_packets.json"
    for index, entry in enumerate(entries):
        bench = entry.get("bench", "beam")
        hid = entry["hid"]
        if bench == "beam":
            location = beam_root / "beam_indexes" / entry["directory"]
            raw, questions = beam_groups.pop(hid)
            turns = turns_of(raw)
        else:
            location = dev_path.parent / "dev_indexes" / entry["directory"]
            turns, questions = json.loads((location / "inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == entry["turns_sha256"]
        assert [q[0] for q in questions] == entry["qids"]
        memory = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast,
                            unified_dense=model.unified_dense, parallel_queries=True,
                            render_reserve_ms=10)
        memory.add(turns)
        DamaHub._restore_indexes(memory, location, entry)
        assert not memory._needs_build()
        style = "two_people" if bench == "locomo" else "assistant"
        if index == 0:
            memory.packet("When did the conversation begin?", style=style)
        for deadline in (None, 100):
            memory.deadline_ms = deadline
            for qid, question, evidence in questions:
                start = time.perf_counter()
                packet = memory.packet(question, style=style)
                elapsed = (time.perf_counter() - start) * 1000
                assert packet["ms"]["index"] == 0
                gold = set(map(str, evidence))
                packed = {tid.rsplit(":", 1)[0] if bench == "beam" else base_id(tid) for tid in packet["ids"]}
                rows.append(dict(bench=bench, hid=hid, qid=qid, question=question, deadline=deadline,
                                 ms=elapsed, stages=packet["ms"], degraded=packet["degraded"],
                                 packet=packet["text"], rendered_tokens=packet["rendered_tokens"],
                                 budget_tokens=packet["tokens"], evidence_all=gold <= packed if gold else None))
        del memory
        if len(rows) % 100 == 0:
            print(len(rows), "reads", flush=True)
    for bench, frozen in FROZEN.items():
        for deadline in (None, 100):
            group = [r for r in rows if r["bench"] == bench and r["deadline"] == deadline]
            assert sorted(r["qid"] for r in group) == sorted(frozen)
            print(bench, deadline, np.percentile([r["ms"] for r in group], [50, 95]),
                  sum(r["degraded"] for r in group), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if "lme" in FROZEN:
        peak = max(peak, report["rss_kib"])
    report = dict(mode=mode, model=beam_manifest["model"], rss_kib=peak, rows=rows)
    (Path("/kaggle/working") / target).write_text(json.dumps(report, allow_nan=False))

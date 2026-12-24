"""Measure Stage 1B evidence coverage, candidate recall, latency and memory."""
import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch

import build_rows as rows
from dama_model.memory import DamaMemory, PACKET_HEAD, base_id, ntok, render
from dmbm import beam

RELEASE = rows.ROOT / "experiments/dama_release_2026-11-27"


def benchmark(name, directory, frozen_ids=None):
    if name == "lme":
        return [(hid, turns, [(qid, q, ev) for qid, q, ev, _ in qs])
                for hid, turns, qs in rows.groups("lme_dev", 0)]
    if name == "locomo":
        import v2lib as data
        source = directory / "locomo10.json"
        if not source.exists():
            urlretrieve("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", source)
        convs, questions = data.load_locomo(source)
        if frozen_ids is None:
            expected = json.loads((RELEASE / "expected_ua1500.json").read_text())
            frozen_ids = [qid for qid, value in expected.items() if value[2] == "locomo"]
        allowed = set(frozen_ids)
        grouped = defaultdict(list)
        for q in questions:
            if q["qid"] in allowed:
                grouped[q["ci"]].append((q["qid"], q["question"], q["evidence"]))
        return [(str(c["ci"]), c["turns"], grouped[c["ci"]]) for c in convs if c["ci"] in grouped]

    groups = []
    for split, indices in (("100K", range(2, 20)), ("500K", range(35))):
        dataset = beam.load(beam.download(split, directory))
        for index in indices:
            raw = dataset[index]
            conv = beam.conversation(raw, split)
            review = [(q["qid"], q["question"], q["evidence"])
                      for q in beam.questions(raw, conv["hid"]) if q["j"] == 0]
            groups.append((conv["hid"], conv["turns"], review))
    return groups


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def measure(groups, model, device, unified, bench, checkpoint=None):
    torch.set_num_threads(4)
    base = DamaMemory.load(fast_dir=model, device=device, unified_dense=unified)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    run = dict(bench=bench, device=device, unified=unified, model=base.fast.fingerprint(),
               hardware=torch.cuda.get_device_name() if gpu else platform.machine(),
               torch_version=str(torch.__version__), budget=base.budget)
    findings, histories = [], []
    # Resume only a complete prefix of histories from the same input and model.
    saved = []
    if checkpoint and checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["run"] != run or len(state["histories"]) > len(groups):
            raise ValueError(f"Incompatible Stage 1B checkpoint: {checkpoint}")
        saved = state["histories"]
    offset = 0
    for hid, turns, questions in groups:
        digest = hashlib.sha256(json.dumps([hid, turns, questions], sort_keys=True).encode()).hexdigest()
        if len(histories) < len(saved):
            history = saved[len(histories)]
            previous = state["rows"][offset:offset + len(questions)]
            if history["input_sha"] != digest or [r["qid"] for r in previous] != [q[0] for q in questions]:
                raise ValueError(f"Checkpoint input mismatch at {hid}")
            histories.append(history)
            findings.extend(previous)
            offset += len(previous)
            continue
        memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast, unified_dense=unified)
        memory.add(rows.turns_of(turns))
        started = time.perf_counter()
        memory._build()
        if gpu:
            torch.cuda.synchronize()
        index_ms = (time.perf_counter() - started) * 1000
        store = memory._fast_store
        arrays = (store._buf, store._st, store._ln, store.means, memory._reader.vectors)
        indexed = memory.turns
        history_tokens = ntok(PACKET_HEAD + "\n".join(render(t, True) for t in indexed))
        evidence_id = (lambda turn: turn.rsplit(":", 1)[0]) if bench == "beam" else base_id
        memory.packet(questions[0][1])
        for qid, question, evidence in questions:
            started = time.perf_counter()
            packet = memory.packet(question)
            if gpu:
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - started) * 1000
            if packet["degraded"]:
                raise RuntimeError(f"Unexpected fallback during unconstrained evaluation: {qid}")
            candidates, _ = memory._prepare([question])
            pool = {evidence_id(indexed[int(i)]["dia"]) for i in candidates[0]["idx"]}
            packed = {evidence_id(dia) for dia in packet["ids"]}
            gold = set(map(str, evidence))
            findings.append(dict(qid=qid, latency_ms=latency_ms, tokens=packet["rendered_tokens"],
                                 budget_tokens=packet["tokens"], history_tokens=history_tokens,
                                 packet_sha=hashlib.sha256(packet["text"].encode()).hexdigest(),
                                 annotated=len(gold), candidate_hits=len(gold & pool),
                                 packet_hits=len(gold & packed)))
        histories.append(dict(hid=hid, index_ms=index_ms, vector_bytes=sum(a.nbytes for a in arrays),
                              input_sha=digest, peak_rss=peak_rss(),
                              peak_cuda=torch.cuda.max_memory_allocated() if gpu else None))
        if checkpoint:
            save_json(checkpoint, dict(run=run, histories=histories, rows=findings))
        del memory, store, arrays, indexed
        if len(histories) % 20 == 0:
            print(f"{bench}: {len(histories)}/{len(groups)} histories", flush=True)
    scored = [r for r in findings if r["annotated"]]
    latencies = [r["latency_ms"] for r in findings]
    return dict(device=device, run=run, questions=len(findings), scored_questions=len(scored),
                packet_recall=np.mean([r["packet_hits"] / r["annotated"] for r in scored]).item(),
                rendered_history_fraction=sum(r["tokens"] for r in findings) / sum(r["history_tokens"] for r in findings),
                over_100ms=sum(ms > 100 for ms in latencies),
                packet_all=np.mean([r["packet_hits"] == r["annotated"] for r in scored]).item(),
                candidate_all=np.mean([r["candidate_hits"] == r["annotated"] for r in scored]).item(),
                candidate_recall=np.mean([r["candidate_hits"] / r["annotated"] for r in scored]).item(),
                read_ms={f"p{p}": np.percentile(latencies, p).item() for p in (50, 95)},
                peak_process_rss_bytes=max(h["peak_rss"] for h in histories),
                peak_cuda_bytes=max(h["peak_cuda"] for h in histories) if gpu else None,
                histories=histories, rows=findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", choices=("lme", "locomo", "beam"))
    parser.add_argument("model", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    manifest = args.output.parent / f"{args.bench}_qids.json"
    frozen = json.loads(manifest.read_text()) if manifest.exists() else None
    groups = benchmark(args.bench, args.data_dir, frozen)
    qids = [q[0] for _, _, qs in groups for q in qs]
    expected = {"lme": 218, "locomo": 300, "beam": 530}
    if len(qids) != expected[args.bench] or len(set(qids)) != len(qids):
        raise ValueError(f"Wrong question count or duplicate IDs for {args.bench}")
    if frozen is not None and frozen != qids:
        raise ValueError(f"Question order differs from {manifest}")
    if frozen is None:
        save_json(manifest, qids)
    info = json.loads((args.model / "fastnet.json").read_text())
    checkpoint = args.output.with_suffix(".partial.json")
    result = measure(groups, args.model, args.device, info["retrieval"] == "unified", args.bench, checkpoint)
    save_json(args.output, result)
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

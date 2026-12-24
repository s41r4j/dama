"""Export Arm B's BEAM dev indexes on GPU and profile restored reads on CPU."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

OUT = Path("/kaggle/working")
PROFILE_HISTORIES = {"beam100K:3", "beam500K:1"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def setup():
    bundle, = Path("/kaggle/input").rglob("bundle.bin")
    work = Path("/kaggle/temp/stage2_index")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(work)
    if "HUB_SOURCE" in globals():
        (work / "code/dama_model/hub.py").write_bytes(base64.b64decode(HUB_SOURCE))
    model = work / "B"
    shutil.copytree(work / "shared", model / "colbert", dirs_exist_ok=True)
    (model / "colbert/bert/model.safetensors").symlink_to(bundle.parent / "model.safetensors")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tiktoken", "sentence_transformers", "onnx", "onnxruntime"], check=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(work / "code"))
    sys.path.insert(0, str(work / "experiments/dama_fast_2026-12-13"))
    return bundle.parent, work, model


def export(memory, entry, destination):
    import numpy as np

    destination.mkdir(parents=True)
    if memory._needs_build():
        raise ValueError("Expected a complete GPU index before export")
    np.save(destination / "dense.npy", memory._reader.vectors, allow_pickle=False)
    np.savez(destination / "fast.npz", **memory._fast_store.to_arrays())
    entry["dense_dim"] = int(memory._reader.vectors.shape[1])
    entry["vector_bytes"] = sum(p.stat().st_size for p in destination.iterdir())
    save_json(destination / "index.json", entry)


def profile(model, samples, fingerprint):
    import numpy as np
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory

    reports = []
    for mode in ("torch_fp32", "dual_onnx_int8"):
        opts = {"onnx_dir": OUT / "onnx_int8", "onnx_quant": "int8"} if mode == "dual_onnx_int8" else {}
        base = DamaMemory.load(fast_dir=model, device="cpu", **opts)
        if base.fast.fingerprint() != fingerprint:
            raise ValueError("CPU and GPU model fingerprints differ")
        for entry, location, turns, questions in samples:
            if digest(turns) != entry["turns_sha256"]:
                raise ValueError("History changed since export")
            memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast,
                                unified_dense=base.unified_dense)
            memory.add(turns)
            started = time.perf_counter()
            DamaHub._restore_indexes(memory, location, entry)
            restore_ms = 1000 * (time.perf_counter() - started)
            if memory._needs_build():
                raise RuntimeError(f"Index restoration failed for {entry['hid']}")
            for deadline in (None, 100):
                memory.deadline_ms = deadline
                memory.packet(questions[0][1])
                rows = []
                for qid, question, evidence in questions:
                    gold = set(map(str, evidence))
                    started = time.perf_counter()
                    packet = memory.packet(question)
                    latency = 1000 * (time.perf_counter() - started)
                    if packet["ms"]["index"] != 0:
                        raise RuntimeError("A timed read rebuilt an index")
                    packed = {tid.rsplit(":", 1)[0] for tid in packet["ids"]}
                    rows.append({"qid": qid, "read_ms": latency, "stages_ms": packet["ms"],
                                 "read_candidates": packet["cap_read"], "degraded": packet["degraded"],
                                 "packet_sha256": hashlib.sha256(packet["text"].encode()).hexdigest(),
                                 "evidence_all": gold <= packed if gold else None})
                reports.append({"mode": mode, "hid": entry["hid"], "deadline_ms": deadline,
                                "restore_ms": restore_ms, "rows": rows,
                                "read_p95_ms": float(np.percentile([r["read_ms"] for r in rows], 95)),
                                "fallbacks": sum(r["degraded"] for r in rows)})
                print(mode, entry["hid"], deadline, "p95", reports[-1]["read_p95_ms"], flush=True)
            del memory
        del base
        save_json(OUT / "cpu_stage_profile.json", reports)


def main():
    data, work, model = setup()
    import torch
    from build_rows import turns_of
    from dama_model.memory import DamaMemory
    from eval_stage1b import benchmark

    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required for document embedding export")
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    groups = benchmark("beam", data)
    pinned = json.loads((work / "beam_qids.json").read_text())
    actual = [qid for _, _, questions in groups for qid, _, _ in questions]
    if actual != pinned or len(set(actual)) != 530 or len(groups) != 53:
        raise ValueError("Unexpected BEAM dev manifest")
    sample_ids = {hid for hid, _, _ in groups if hid in PROFILE_HISTORIES}
    if sample_ids != PROFILE_HISTORIES:
        raise ValueError(f"Missing profiling histories: {sorted(PROFILE_HISTORIES - sample_ids)}")
    groups.sort(key=lambda group: group[0] not in PROFILE_HISTORIES)
    index_root = OUT / "beam_indexes"
    index_root.mkdir()
    base = DamaMemory.load(fast_dir=model, device="cuda")
    fingerprint = base.fast.fingerprint()
    manifest = {"schema": 1, "arm": "B", "model": fingerprint, "unified_dense": base.unified_dense,
                "gpu": torch.cuda.get_device_name(), "cpu_threads": torch.get_num_threads(),
                "cpu_affinity": len(os.sched_getaffinity(0)), "histories": []}
    samples = []
    for i, (hid, turns, questions) in enumerate(groups):
        turns = turns_of(turns)
        memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast, unified_dense=base.unified_dense)
        memory.add(turns)
        started = time.perf_counter()
        memory._build()
        torch.cuda.synchronize()
        entry = {"hid": hid, "directory": f"history_{i:02}", "turns_sha256": digest(turns),
                 "turn_count": len(turns), "gpu_index_s": time.perf_counter() - started,
                 "qids": [qid for qid, _, _ in questions], "has_dense": True, "has_fast": True}
        location = index_root / entry["directory"]
        export(memory, entry, location)
        manifest["histories"].append(entry)
        save_json(OUT / "beam_index_manifest.json", manifest)
        del memory
        print(f"Exported {i + 1}/{len(groups)} {hid} in {entry['gpu_index_s']:.1f}s", flush=True)
        if hid in PROFILE_HISTORIES:
            samples.append((entry, location, turns, questions))
            if len(samples) == len(PROFILE_HISTORIES):
                try:
                    profile(model, samples, fingerprint)
                except Exception as error:
                    import traceback
                    save_json(OUT / "cpu_profile_error.json", {"error": str(error), "traceback": traceback.format_exc()})
                    manifest["cpu_profile_error"] = str(error)
                    print("CPU profile failed. Continuing the GPU export.", flush=True)
    manifest["cpu_profile_complete"] = (OUT / "cpu_stage_profile.json").exists() and "cpu_profile_error" not in manifest
    save_json(OUT / "beam_index_manifest.json", manifest)


if __name__ == "__main__":
    main()

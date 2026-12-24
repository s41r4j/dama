"""Compare CPU inference thread settings on identical, GPU-built BEAM indexes."""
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
SAMPLES = {"beam100K:3", "beam500K:1"}
MODES = {"parallel_2": 2, "split_2": 2, "split_3": 3, "spin_2": 2, "spin_3": 3}


def child(mode, work, bundle_parent, index_root):
    import numpy as np
    import torch
    from build_rows import turns_of
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory
    from eval_stage1b import benchmark
    from threadpoolctl import threadpool_info

    torch.set_num_threads(MODES[mode])
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work / "B", device="cpu", onnx_dir=Path("/kaggle/temp/tuned_onnx"),
                            onnx_quant="int8", bge_threads=1 if not mode.startswith("parallel") else None,
                            colbert_spin=mode.startswith("spin"))
    manifest = json.loads((index_root / "beam_index_manifest.json").read_text())
    assert model.fast.fingerprint() == manifest["model"]
    groups = {hid: (turns, questions) for hid, turns, questions in benchmark("beam", bundle_parent)
              if hid in SAMPLES}
    entries = [h for h in manifest["histories"] if h["hid"] in SAMPLES]
    assert {h["hid"] for h in entries} == SAMPLES
    result = {"mode": mode, "threads": MODES[mode], "affinity": len(os.sched_getaffinity(0)),
              "threadpools": threadpool_info(), "histories": {}}
    times = {}

    def instrument(obj, name, stage):
        original = getattr(obj, name)

        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times[stage] = 1000 * (time.perf_counter() - start)

        setattr(obj, name, measured)

    instrument(model.fast.colbert, "queries", "colbert_query")
    instrument(model.fast.net, "forward", "fastnet")
    for entry in entries:
        hid = entry["hid"]
        turns, questions = groups[hid]
        turns = turns_of(turns)
        digest = hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest()
        assert digest == entry["turns_sha256"]
        assert [q[0] for q in questions] == entry["qids"]
        memory = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast,
                            unified_dense=model.unified_dense, parallel_queries=True,
                            render_reserve_ms=10)
        memory.add(turns)
        DamaHub._restore_indexes(memory, index_root / "beam_indexes" / entry["directory"], entry)
        assert not memory._needs_build()
        instrument(memory._fast_store, "maxsim", "maxsim")
        history = {}
        for deadline in (None, 100):
            memory.deadline_ms = deadline
            for _, q, _ in questions[:2]:
                memory.packet(q, style="assistant")
            samples = []
            for qid, q, evidence in questions * 3:
                times.clear()
                start = time.perf_counter()
                packet = memory.packet(q, style="assistant")
                ms = 1000 * (time.perf_counter() - start)
                assert packet["ms"]["index"] == 0
                gold = set(map(str, evidence))
                packed = {tid.rsplit(":", 1)[0] for tid in packet["ids"]}
                samples.append({"qid": qid, "elapsed_ms": ms, "stages_ms": packet["ms"],
                                "evidence_all": gold <= packed if gold else None,
                                "scorer_ms": dict(times) if deadline is None else {},
                                "degraded": packet["degraded"],
                                "sha": hashlib.sha256(packet["text"].encode()).hexdigest()})
            history[str(deadline)] = {"samples": samples, "p95_ms": float(np.percentile(
                [s["elapsed_ms"] for s in samples], 95)), "fallbacks": sum(s["degraded"] for s in samples)}
        result["histories"][hid] = history
    (OUT / f"{mode}.json").write_text(json.dumps(result, indent=2))
    print(mode, {h: {d: round(s["p95_ms"], 1) for d, s in v.items()}
                 for h, v in result["histories"].items()}, flush=True)


def main():
    bundle, = Path("/kaggle/input").rglob("bundle.bin")
    manifest, = Path("/kaggle/input").rglob("dev_index_manifest.json" if "GPU" in globals() else "beam_index_manifest.json")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken", "sentence_transformers",
                    "onnx", "onnxruntime", "threadpoolctl"], check=True)
    work = Path("/kaggle/temp/cpu_tune")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(work)
    (work / "code/dama_model/hub.py").write_bytes(base64.b64decode(HUB_SOURCE))
    (work / "code/dama_model/memory.py").write_bytes(base64.b64decode(MEMORY_SOURCE))
    (work / "code/dama_model/hybrid.py").write_bytes(base64.b64decode(HYBRID_SOURCE))
    (work / "code/dama_model/advice.py").write_bytes(base64.b64decode(ADVICE_SOURCE))
    (work / "code/dama_model/adaptive.py").write_bytes(base64.b64decode(ADAPTIVE_SOURCE))
    shutil.copytree(work / "shared", work / "B/colbert", dirs_exist_ok=True)
    (work / "B/colbert/bert/model.safetensors").symlink_to(bundle.parent / "model.safetensors")
    code = work / "code"
    (code / "dama_model/fast.py").write_bytes(base64.b64decode(FAST_SOURCE))
    for mode in ([SWEEP_MODE] if SWEEP_MODE else MODES):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (
            code, work / "experiments/dama_fast_2026-12-13"))), TOKENIZERS_PARALLELISM="false")
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS=str(MODES[mode]),
                   BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        subprocess.run([sys.executable, __file__, mode, str(work), str(bundle.parent), str(manifest.parent)],
                       env=env, check=True)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        run = sweep if SWEEP_MODE else child
        run(sys.argv[1], *map(Path, sys.argv[2:]))
    else:
        main()

"""Time the Stage 2 INT8 selector on two pinned BEAM dev histories."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import zipfile

OUT = Path("/kaggle/working")


def packet_stats(memory, questions, deadline_ms):
    memory.deadline_ms = deadline_ms
    results = {}
    for qid, question, _ in questions:
        start = time.perf_counter()
        packet = memory.packet(question)
        results[qid] = {
            "read_ms": 1000 * (time.perf_counter() - start),
            "sha": hashlib.sha256(packet["text"].encode()).hexdigest(),
            "degraded": packet["degraded"],
            "tokens": packet["rendered_tokens"],
        }
    return results


def main():
    bundle, = Path("/kaggle/input").rglob("bundle.bin")
    work = Path("/kaggle/temp/stage2")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(work)
    model = work / "B"
    shutil.copytree(work / "shared", model / "colbert", dirs_exist_ok=True)
    weight = model / "colbert/bert/model.safetensors"
    if not weight.exists():
        weight.symlink_to(bundle.parent / "model.safetensors")
    for package in ("sentence_transformers", "tiktoken", "onnx", "onnxruntime", "pyarrow"):
        if importlib.util.find_spec(package) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(work / "code"))
    sys.path.insert(0, str(work / "experiments/dama_fast_2026-12-13"))
    import torch
    from dama_model.memory import DamaMemory
    from dmbm import beam
    from build_rows import turns_of

    torch.set_num_threads(4)
    frozen = set(json.loads((work / "beam_qids.json").read_text()))
    start = time.perf_counter()
    base = DamaMemory.load(fast_dir=model, device="cpu")
    report = {"arm": "B", "threads": torch.get_num_threads(), "model_setup_s": time.perf_counter() - start,
              "histories": {}}
    histories = []
    for split, index in (("100K", 2), ("500K", 0)):
        raw = beam.load(beam.download(split, bundle.parent))[index]
        conv = beam.conversation(raw, split)
        questions = [(q["qid"], q["question"], q["evidence"])
                     for q in beam.questions(raw, conv["hid"]) if q["qid"] in frozen]
        if len(questions) != 10:
            raise ValueError(f"Unexpected pinned question count for {conv['hid']}")
        start = time.perf_counter()
        memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast, unified_dense=base.unified_dense)
        memory.add(turns_of(conv["turns"]))
        memory._build()
        result = {"hid": conv["hid"], "turns": len(memory.turns), "index_s": time.perf_counter() - start}
        memory.packet(questions[0][1])
        result["fp32"] = packet_stats(memory, questions, None)
        report["histories"][split] = result
        histories.append((split, memory, questions))
        print(split, result["index_s"], "seconds to build index", flush=True)

    start = time.perf_counter()
    base.fast.colbert.use_onnx(OUT / "query_int8.onnx", threads=4, quantize="int8")
    report["int8_export_s"] = time.perf_counter() - start
    for split, memory, questions in histories:
        memory.packet(questions[0][1])
        result = report["histories"][split]
        result["int8"] = packet_stats(memory, questions, None)
        result["int8_deadline"] = packet_stats(memory, questions, 100)
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    (OUT / "cpu_pilot.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Export the remaining warm dev indexes using the same Arm B build as BEAM."""
import json
from pathlib import Path
import sys
import time

import index_profile
from index_profile import OUT, digest, export, save_json, setup


def main():
    _, work, model = setup()
    sources = Path(index_profile.__file__).parent
    sys.path.insert(0, str(sources))
    import torch
    from build_rows import turns_of
    from dama_model.memory import DamaMemory
    from eval_stage1b import benchmark

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for index construction")
    torch.set_num_threads(2)
    base = DamaMemory.load(fast_dir=model, device="cuda")
    manifest = {"model": base.fast.fingerprint(), "histories": []}
    for bench in ("locomo", "lme"):
        frozen = json.loads((sources / f"{bench}_qids.json").read_text())
        groups = benchmark(bench, work, frozen)
        qids = [q[0] for _, _, questions in groups for q in questions]
        if sorted(qids) != sorted(frozen) or len(set(qids)) != len(qids):
            raise ValueError(f"Invalid question list for {bench}")
        for i, (hid, raw, questions) in enumerate(groups):
            turns = turns_of(raw)
            memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast,
                                unified_dense=base.unified_dense)
            memory.add(turns)
            start = time.perf_counter()
            memory._build()
            torch.cuda.synchronize()
            entry = {"bench": bench, "hid": hid, "directory": f"{bench}_{i:03}",
                     "turns_sha256": digest(turns), "turn_count": len(turns),
                     "gpu_index_s": time.perf_counter() - start, "qids": [q[0] for q in questions],
                     "has_dense": True, "has_fast": True}
            location = OUT / "dev_indexes" / entry["directory"]
            export(memory, entry, location)
            save_json(location / "inputs.json", [turns, questions])
            manifest["histories"].append(entry)
            del memory
            if i % 10 == 0:
                print(bench, i + 1, len(groups), flush=True)
    save_json(OUT / "dev_index_manifest.json", manifest)


if __name__ == "__main__":
    main()

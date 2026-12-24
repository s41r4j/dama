"""CPU read time of a saved DAMA-fast model through the shipped path (DamaMemory.packet), LongMemEval-S dev histories.
Read = packet() time minus its index (write) part; torch threads 4 (as S0). Each question is timed 3 times after the build.
usage: DAMA_LMEM_S=... python latency_packet.py FAST_DIR [N]"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "experiments" / "v2_2026-10-28"))
from dama_model.memory import DamaMemory, unique_turn_ids  # noqa: E402
import v2lib as L                                          # noqa: E402


def main():
    fd, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10
    torch.set_num_threads(4)
    s_path = Path(os.environ["DAMA_LMEM_S"])
    items = sorted(L.load_lme(s_path, want=("dev",), meta=L.lme_splits(s_path)), key=lambda it: it["qid"])[:n]
    base = DamaMemory.load(None, device="cpu", fast_dir=fd)
    reads, writes = [], []
    for it in items:
        m = DamaMemory(base.encode_docs, base.encode_query, None, fast=base.fast)
        m.add(unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in it["turns"]]))
        t = time.perf_counter(); m.packet("warm up"); writes.append(time.perf_counter() - t)
        for _ in range(3):
            t = time.perf_counter(); pk = m.packet(it["question"]); reads.append((time.perf_counter() - t) * 1000 - pk["ms"]["index"])
        print(f"{it['qid']}: lines {len(m.turns)}, write {writes[-1]:.1f} s, read {np.median(reads[-3:]):.1f} ms", flush=True)
    print(f"READ p50 {np.percentile(reads, 50):.1f} ms, p95 {np.percentile(reads, 95):.1f} ms (n {len(reads)}); "
          f"WRITE per history median {np.median(writes):.1f} s")


if __name__ == "__main__":
    main()

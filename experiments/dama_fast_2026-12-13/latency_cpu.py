"""CPU read time of DAMA-fast on LongMemEval-S dev histories (the S1 measure: embed_query + pool + select + pack),
torch threads = 4 as in S0. Write-path cost (bge keys + ColBERT line vectors) is reported apart.

usage: DAMA_LMEM_S=... python latency_cpu.py [N] [--net cache/fastnet_v1]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "experiments" / "v2_2026-10-28")); sys.path.insert(0, str(HERE))
from dama_model.contract import read_cap, strip_id           # noqa: E402
from dama_model.memory import DamaMemory, pack, unique_turn_ids  # noqa: E402
import fastlib as F                                         # noqa: E402
import v2lib as L                                           # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
    torch.set_num_threads(4)
    s_path = Path(os.environ["DAMA_LMEM_S"])
    meta = L.lme_splits(s_path)
    items = sorted(L.load_lme(s_path, want=("dev",), meta=meta), key=lambda it: it["qid"])[:n]
    base = DamaMemory.load(None, device="cpu")
    cb = F.ColBERT("cpu")
    net = F.FastNet().eval()
    if "--net" in sys.argv:
        net.load_state_dict(torch.load(Path(sys.argv[sys.argv.index("--net") + 1]) / "fastnet.pt"))
    # warm-up
    cb.queries(["warm up"]); base.encode_query(["warm up"])
    rows = []
    for it in items:
        m = DamaMemory(base.encode_docs, base.encode_query, None)
        m.add(unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in it["turns"]]))
        t = time.perf_counter(); m._build(); t_bge = time.perf_counter() - t
        r = m._reader
        texts = [strip_id(x) for x in r.texts]
        t = time.perf_counter(); vecs = cb.docs(texts, batch=32); t_cb = time.perf_counter() - t
        means = np.stack([v.astype(np.float32).mean(0) for v in vecs])
        q = it["question"]
        T = {}
        t = time.perf_counter(); qv = m.encode_query([q])[0]; T["embed_bge"] = time.perf_counter() - t
        t = time.perf_counter(); cq = cb.queries([q])[0]; T["embed_colbert"] = time.perf_counter() - t
        t = time.perf_counter()
        idx, feats, _ = r.pool(q, np.asarray(qv, dtype=np.float32))
        o = np.argsort(idx, kind="stable"); idx, feats = idx[o], feats[o]
        cost = [int(r.ntok[int(i)]) for i in idx]
        cap = read_cap(feats[:, 2], cost)
        T["pool"] = time.perf_counter() - t
        t = time.perf_counter()
        ms = F.maxsim(cq, [vecs[int(i)] for i in idx])
        row = {"idx": idx, "feats": feats, "ms": ms, "qmean": cq.mean(0), "hid": "h", "cap": cap, "cost": cost}
        with torch.no_grad():
            Fe, S, I, C, K, Y, M = F.batch_tensors([row], "cpu", {"h": means})
            sc = net(Fe, S, I, C, K, M)[0].numpy()
        T["select"] = time.perf_counter() - t
        t = time.perf_counter(); pack(sc, cost, 1500); T["pack"] = time.perf_counter() - t
        T = {k: v * 1000 for k, v in T.items()}
        T["read"] = sum(T.values()); T["write_bge_s"] = t_bge; T["write_colbert_s"] = t_cb; T["lines"] = len(texts); T["pool_lines"] = len(idx)
        rows.append(T)
        print({k: round(v, 1) for k, v in T.items()}, flush=True)
    for k in ("embed_bge", "embed_colbert", "pool", "select", "pack", "read"):
        v = [x[k] for x in rows]
        print(f"{k:14s} p50 {np.percentile(v, 50):7.1f} ms  p95 {np.percentile(v, 95):7.1f} ms")
    print("write per history: bge %.1f s, colbert %.1f s, lines p50 %d" % (np.median([x["write_bge_s"] for x in rows]),
          np.median([x["write_colbert_s"] for x in rows]), np.median([x["lines"] for x in rows])))


if __name__ == "__main__":
    main()

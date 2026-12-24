"""CPU read time of DAMA-fast models on a Kaggle CPU machine (no GPU), through DamaMemory.packet, torch threads 4.
Both models: small (fine-tuned ColBERT-small, dama-fast-ft) and gte (fine-tuned GTE-ModernColBERT, dama-fast-gte).
Read = packet() minus its index part; each of N dev questions is timed 3 times after the build. Also the query-encoder share."""
import glob
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

N = 8
OUT = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("out_lat")
OUT.mkdir(parents=True, exist_ok=True)
root = Path(min(glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True), key=len)).parents[1]
code = root / "code" if (root / "code").exists() else root
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(code)); sys.path.insert(0, str(exp / "v2_2026-10-28"))
import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
torch.set_num_threads(4)
from dama_model.memory import DamaMemory, unique_turn_ids   # noqa: E402
import v2lib as L                                    # noqa: E402

s = Path("/tmp/longmemeval_s_cleaned.json")
if not s.exists():
    urllib.request.urlretrieve(L.LME_URL, s)
items = sorted(L.load_lme(s, want=("dev",), meta=L.lme_splits(s)), key=lambda it: it["qid"])[:N]
res = {"cpu": os.cpu_count(), "torch": torch.__version__}
for name, pat in (("small", "/kaggle/input/**/dama-fast-ft/cache/fastnet_ft/fastnet.json"),
                  ("gte", "/kaggle/input/**/dama-fast-gte/cache/fastnet_ft_distill/fastnet.json")):
    fd = str(Path(min(glob.glob(pat, recursive=True), key=len)).parent)
    base = DamaMemory.load(None, device="cpu", fast_dir=fd)
    reads, qenc, writes = [], [], []
    for it in items:
        m = DamaMemory(base.encode_docs, base.encode_query, None, fast=base.fast)
        m.add(unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in it["turns"]]))
        t = time.perf_counter(); m.packet("warm up"); writes.append(time.perf_counter() - t)
        for _ in range(3):
            t = time.perf_counter(); pk = m.packet(it["question"]); reads.append((time.perf_counter() - t) * 1000 - pk["ms"]["index"])
            t = time.perf_counter(); base.fast.colbert.queries([it["question"]]); qenc.append((time.perf_counter() - t) * 1000)
        print(name, it["qid"], f"write {writes[-1]:.0f} s read {np.median(reads[-3:]):.1f} ms", flush=True)
    res[name] = {"read_p50": round(float(np.percentile(reads, 50)), 1), "read_p95": round(float(np.percentile(reads, 95)), 1),
                 "query_encode_p50": round(float(np.percentile(qenc, 50)), 1), "write_s_median": round(float(np.median(writes)), 1), "n": len(reads)}
    print(name, res[name], flush=True)
    del base
(OUT / "latency_cpu.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res), flush=True)

"""CPU read time with int8 query encoders (Kaggle CPU, torch threads 4). For each DAMA-fast model (small, gte) the index is
built once in fp32; then each question is read with (a) fp32 query encoders and (b) int8 dynamic-quantized query
encoders (bge-small for the pool + the ColBERT query side; torch.ao quantize_dynamic on nn.Linear). Reports read p50/p95
and how many packets are identical to fp32 (the stored line vectors are fp32 in both)."""
import copy
import glob
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

N = 10
OUT = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("out_lat_int8")
OUT.mkdir(parents=True, exist_ok=True)
root = Path(min(glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True), key=len)).parents[1]
code = root / "code" if (root / "code").exists() else root
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(code)); sys.path.insert(0, str(exp / "v2_2026-10-28"))
import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
torch.set_num_threads(4)
from dama_model.fast import FastSelector             # noqa: E402
from dama_model.memory import BGE_PREFIX, DamaMemory, unique_turn_ids   # noqa: E402
import v2lib as L                                    # noqa: E402

s = Path("/tmp/longmemeval_s_cleaned.json")
if not s.exists():
    urllib.request.urlretrieve(L.LME_URL, s)
items = sorted(L.load_lme(s, want=("dev",), meta=L.lme_splits(s)), key=lambda it: it["qid"])[:N]
q8 = lambda mod: torch.ao.quantization.quantize_dynamic(copy.deepcopy(mod), {torch.nn.Linear}, dtype=torch.qint8)
res = {"cpu": os.cpu_count(), "torch": torch.__version__, "n_questions": N}
for name, pat in (("small", "/kaggle/input/**/dama-fast-ft/cache/fastnet_ft/fastnet.json"),
                  ("gte", "/kaggle/input/**/dama-fast-gte/cache/fastnet_ft_distill/fastnet.json")):
    fd = str(Path(min(glob.glob(pat, recursive=True), key=len)).parent)
    base = DamaMemory.load(None, device="cpu", fast_dir=fd)
    from sentence_transformers import SentenceTransformer
    from dama_model.memory import EMBED_ID
    emb8 = SentenceTransformer(EMBED_ID, device="cpu")
    emb8[0].auto_model = q8(emb8[0].auto_model)
    query8 = lambda xs: emb8.encode([BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True)
    cb8 = copy.copy(base.fast.colbert); cb8.bert = q8(base.fast.colbert.bert); cb8.lin = base.fast.colbert.lin
    fast8 = FastSelector(cb8, base.fast.net, "cpu")
    R = {"fp32": [], "int8": []}; same, qcos = 0, []
    for it in items:
        m = DamaMemory(base.encode_docs, base.encode_query, None, fast=base.fast)
        m.add(unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in it["turns"]]))
        m.packet("warm up")
        q = it["question"]
        for mode in ("fp32", "int8"):
            m.encode_query = base.encode_query if mode == "fp32" else query8
            m.fast = base.fast if mode == "fp32" else fast8
            m.packet("warm up again")
            for _ in range(3):
                t = time.perf_counter(); pk = m.packet(q); R[mode].append((time.perf_counter() - t) * 1000 - pk["ms"]["index"])
            if mode == "fp32":
                ids32 = pk["ids"]
            else:
                same += pk["ids"] == ids32
        a, b = base.fast.colbert.queries([q])[0], cb8.queries([q])[0]
        nz = np.linalg.norm(a, axis=1) > 0
        qcos.append(float((a[nz] * b[nz]).sum(1).mean()))
        print(name, it["qid"], {k: round(float(np.median(v[-3:])), 1) for k, v in R.items()}, "same packet", pk["ids"] == ids32, flush=True)
    res[name] = {mode: {"read_p50": round(float(np.percentile(v, 50)), 1), "read_p95": round(float(np.percentile(v, 95)), 1)} for mode, v in R.items()}
    res[name]["int8_same_packet"] = f"{same}/{len(items)}"
    res[name]["colbert_query_cos_int8_vs_fp32"] = round(float(np.mean(qcos)), 4)
    print(name, res[name], flush=True)
    del base
(OUT / "latency_int8.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res), flush=True)

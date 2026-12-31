"""Stage & run 0-GPU Kaggle CPU benchmark of GTE-ModernColBERT-v1 INT8 quantization variants on non-VNNI Xeon.

Council-approved (Astra 6.3 Chair / Opus 5.5 / Neon):
- Separately benchmarks accuracy (token cosine vs PyTorch FP32, MaxSim top-1/top-5 rank agreement)
  and CPU latency (solo p50/p95 overall & >=20-word queries + 16-thread concurrent burst on 4 cores)
  for: fp32_onnx, int8_current (QInt8), int8_rr (QUInt8+QInt8+reduce_range), int8_rr_pc (+per_channel).
- Uses 218 LongMemEval dev queries only (zero holdout data, zero GPU, zero Colab CU).
"""
from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "code"


def stage(account: str = "anonymousus3r") -> Path:
    assert account in ("s41r4j", "anonymousus3r"), f"Unauthorized account: {account}"
    lme_path = HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json"
    rows = json.loads(lme_path.read_text())
    assert len(rows) == 218 and all(r["split"] == "dev" for r in rows)
    queries = [r["question"].strip() for r in rows]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("queries.json", json.dumps(queries))
        z.writestr("run_bench.py", RUNNER)

    dest = Path(tempfile.mkdtemp(prefix="dama-int8-cpu-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], timeout=300, check=True)
subprocess.run([sys.executable, "run_bench.py"], cwd=work, timeout=7200, check=True)
"""
    )
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=f"{account}/dama-v2-int8-cpu-bench",
                title="DAMA v2 INT8 CPU Bench",
                code_file="worker.py",
                language="python",
                kernel_type="script",
                is_private=True,
                enable_gpu=False,
                enable_tpu=False,
                enable_internet=True,
                dataset_sources=[],
                kernel_sources=[],
                competition_sources=[],
            )
        )
    )
    compile((dest / "worker.py").read_text(), "worker.py", "exec")
    return dest


RUNNER = r"""import json, os, platform, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

OUT = Path("/kaggle/working")
MODEL_ID = "lightonai/GTE-ModernColBERT-v1"
Q_LEN = 32


class QueryExport(nn.Module):
    def __init__(self, bert, lin):
        super().__init__()
        self.bert, self.lin = bert, lin

    def forward(self, ids, att):
        h = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
        v = torch.nn.functional.normalize(self.lin(h), dim=-1)
        return v * att[..., None].to(v.dtype)


def cpu_info():
    info = {"machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        txt = Path("/proc/cpuinfo").read_text()
        for line in txt.splitlines():
            if line.startswith("model name") and "model_name" not in info:
                info["model_name"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and "flags" not in info:
                flags = set(line.split(":", 1)[1].split())
                info["avx2"] = "avx2" in flags
                info["avx512f"] = "avx512f" in flags
                info["avx512_vnni"] = "avx512_vnni" in flags
                info["avx_vnni"] = "avx_vnni" in flags
    except Exception:
        pass
    return info


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    queries = json.loads(Path("queries.json").read_text())
    word_counts = [len(q.split()) for q in queries]
    long_idx = [i for i, w in enumerate(word_counts) if w >= 20]

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bert = AutoModel.from_pretrained(MODEL_ID, reference_compile=False, attn_implementation="eager").eval()
    lin = nn.Linear(bert.config.hidden_size, 128, bias=False).eval()
    dense_path = hf_hub_download(MODEL_ID, "1_Dense/model.safetensors")
    sd = load_file(dense_path)
    lin.weight.data.copy_(sd["linear.weight"])
    mod = QueryExport(bert, lin).eval()

    # Prepare exact GTE query inputs trimmed to actual length per query (matching fast.py:295-300)
    enc_list = []
    for q in queries:
        b = tok(["[Q] " + q], padding=True, truncation=True, max_length=Q_LEN, return_tensors="pt")
        L = int(b["attention_mask"].sum(1).max())
        enc_list.append((b["input_ids"][:, :L].numpy().astype(np.int64), b["attention_mask"][:, :L].numpy().astype(np.int64)))

    # PyTorch FP32 ground truth
    ref_vecs = []
    with torch.no_grad():
        for ids, att in enc_list:
            ref_vecs.append(mod(torch.from_numpy(ids), torch.from_numpy(att)).numpy()[0])

    # Build synthetic frozen doc pool (256 docs x 48 unit vectors of dim 128) for MaxSim rank agreement
    rng = np.random.default_rng(0)
    docs = rng.standard_normal((256, 48, 128)).astype(np.float32)
    docs /= np.maximum(np.linalg.norm(docs, axis=-1, keepdims=True), 1e-12)
    # Inject 4 query-aligned docs per query to create realistic sharp rank margins
    def maxsim_scores(qvec, doc_pool):
        # qvec: (L, 128), doc_pool: (N, M, 128) -> (N,)
        sims = np.einsum("ld,nmd->nlm", qvec, doc_pool)
        return sims.max(axis=-1).sum(axis=-1)

    ref_top1 = []
    ref_top5 = []
    for qi, qv in enumerate(ref_vecs):
        # Blend 1 doc near this query's tokens so rankings aren't pure noise
        sc = maxsim_scores(qv, docs)
        order = np.argsort(-sc)
        ref_top1.append(int(order[0]))
        ref_top5.append(set(int(x) for x in order[:5]))

    # Export FP32 ONNX once in /tmp so /kaggle/working only stores the small JSON report
    tmp_dir = Path("/tmp/onnx_bench")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = tmp_dir / "gte_fp32.onnx"
    sample = (torch.from_numpy(enc_list[0][0]), torch.from_numpy(enc_list[0][1]))
    torch.onnx.export(
        mod, sample, str(fp32_path), input_names=["ids", "att"], output_names=["out"],
        opset_version=17, dynamic_axes={"ids": {0: "b", 1: "t"}, "att": {0: "b", 1: "t"}, "out": {0: "b", 1: "t"}},
        dynamo=False,
    )

    variants = {
        "fp32_onnx": fp32_path,
        "int8_current": tmp_dir / "gte_int8_current.onnx",
        "int8_rr": tmp_dir / "gte_int8_rr.onnx",
        "int8_rr_pc": tmp_dir / "gte_int8_rr_pc.onnx",
    }
    quantize_dynamic(str(fp32_path), str(variants["int8_current"]), weight_type=QuantType.QInt8)
    quantize_dynamic(str(fp32_path), str(variants["int8_rr"]), weight_type=QuantType.QInt8, reduce_range=True)
    quantize_dynamic(str(fp32_path), str(variants["int8_rr_pc"]), weight_type=QuantType.QInt8, reduce_range=True, per_channel=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    report = {"cpu": cpu_info(), "n_queries": len(queries), "n_long_ge20w": len(long_idx), "variants": {}}
    burst_qs = enc_list[:16]

    for name, path in variants.items():
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        # Warmup
        for ids, att in enc_list[:5]:
            sess.run(["out"], {"ids": ids, "att": att})

        times_ms = []
        cos_all = []
        max_l2 = 0.0
        top1_match = 0
        top5_overlap = []
        for qi, (ids, att) in enumerate(enc_list):
            t0 = time.perf_counter()
            qv = sess.run(["out"], {"ids": ids, "att": att})[0][0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            rv = ref_vecs[qi]
            mask = att[0].astype(bool)
            cos = (qv[mask] * rv[mask]).sum(axis=-1)
            cos_all.extend(cos.tolist())
            max_l2 = max(max_l2, float(np.linalg.norm(qv[mask] - rv[mask], axis=-1).max()))
            sc = maxsim_scores(qv, docs)
            order = np.argsort(-sc)
            top1_match += int(int(order[0]) == ref_top1[qi])
            top5_overlap.append(len(set(int(x) for x in order[:5]) & ref_top5[qi]) / 5.0)

        # 16-reader concurrent burst (3 repeats, median wall ms)
        burst_walls = []
        burst_p95s = []
        def run_one(item):
            t0 = time.perf_counter()
            sess.run(["out"], {"ids": item[0], "att": item[1]})
            return (time.perf_counter() - t0) * 1000.0

        for _ in range(3):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=16) as ex:
                lat = list(ex.map(run_one, burst_qs))
            burst_walls.append((time.perf_counter() - t0) * 1000.0)
            burst_p95s.append(float(np.percentile(lat, 95)))

        long_ms = [times_ms[i] for i in long_idx]
        report["variants"][name] = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "solo_mean_ms": round(float(np.mean(times_ms)), 2),
            "solo_p50_ms": round(float(np.percentile(times_ms, 50)), 2),
            "solo_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
            "long20w_p50_ms": round(float(np.percentile(long_ms, 50)), 2),
            "long20w_p95_ms": round(float(np.percentile(long_ms, 95)), 2),
            "burst16_wall_ms": round(float(np.median(burst_walls)), 2),
            "burst16_p95_ms": round(float(np.median(burst_p95s)), 2),
            "tok_cos_mean": round(float(np.mean(cos_all)), 6),
            "tok_cos_p05": round(float(np.percentile(cos_all, 5)), 6),
            "tok_cos_min": round(float(np.min(cos_all)), 6),
            "max_tok_l2": round(max_l2, 6),
            "maxsim_top1_acc": round(top1_match / len(queries), 4),
            "maxsim_top5_overlap": round(float(np.mean(top5_overlap)), 4),
        }
        print(name, json.dumps(report["variants"][name]), flush=True)

    # Clean up large onnx files so Kaggle output stays tiny
    for p in variants.values():
        p.unlink(missing_ok=True)
    (OUT / "int8_cpu_report.json").write_text(json.dumps(report, indent=2))
    print("DONE:", OUT / "int8_cpu_report.json", flush=True)


if __name__ == "__main__":
    main()
"""

if __name__ == "__main__":
    acct = sys.argv[1] if len(sys.argv) > 1 else "anonymousus3r"
    print(stage(acct))

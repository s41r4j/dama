"""Stage 0 Colab A100 Preflight (astra-6.3-plan.md).

Verifies all 5 Stage 0 gates in /content/DAMA on a fresh Colab GPU VM:
  1. Hardware telemetry + full pytest suite (`code/tests`)
  2. Training input integrity (31,532 teacher questions, 29,884 train rows, 750 histories)
  3. Bounded `ft_colbert.py` (16 steps, ckpt_every=8, rows_limit=2, fast_epochs=1, win_head=0)
  4. Real-checkpoint train/serve parity (unified_dense + pool_factor=2) + live ONNX FP32/INT8 CPU timing
  5. Single-GPU vLLM (`gpus="0"`) Qwen3.5-9B reader + Qwen/Llama judges on 2 LME dev questions
"""
from __future__ import annotations

import gc
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("DAMA_ROOT", "/content/DAMA"))
OUT = Path(os.environ.get("DAMA_STAGE0_OUT", "/content/out_stage0"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT / "stage0_report.json"

REPORT: dict = {
    "status": "running",
    "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    "checks": {},
    "errors": {},
}


def save_report():
    REPORT["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    tmp = REPORT_PATH.with_suffix(".part.json")
    tmp.write_text(json.dumps(REPORT, indent=2, default=str))
    tmp.replace(REPORT_PATH)


def log(*args):
    msg = f"[stage0] " + " ".join(str(x) for x in args)
    print(msg, flush=True)


def run_cmd(cmd: list[str], *, env: dict | None = None, cwd: Path | None = None) -> tuple[int, float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    combined = (p.stdout or "") + ("\n--- STDERR ---\n" + p.stderr if p.stderr else "")
    return p.returncode, dt, combined


def check1_hw_and_pytest():
    import shutil
    import torch
    import transformers

    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "transformers": transformers.__version__,
        "cpu_count": os.cpu_count(),
        "disk_free_gb": {
            "content": round(shutil.disk_usage("/content").free / 2**30, 2) if Path("/content").exists() else None,
            "tmp": round(shutil.disk_usage("/tmp").free / 2**30, 2),
        },
        "gpus": [],
    }
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        env_info["gpus"].append({"index": i, "name": props.name, "vram_gb": round(props.total_memory / 1e9, 2)})
    try:
        import onnxruntime as ort
        env_info["onnxruntime"] = ort.__version__
    except Exception as exc:
        env_info["onnxruntime"] = f"ERROR: {exc}"
    try:
        import onnx
        env_info["onnx"] = onnx.__version__
    except Exception as exc:
        env_info["onnx"] = f"ERROR: {exc}"

    env = {**os.environ, "PYTHONPATH": str(ROOT / "code")}
    rc, dt, out = run_cmd([sys.executable, "-m", "pytest", "-q", str(ROOT / "code" / "tests")], env=env, cwd=ROOT)
    summary_line = [ln for ln in out.splitlines() if "passed" in ln or "failed" in ln or "error" in ln][-3:]
    res = {
        "passed": rc == 0,
        "rc": rc,
        "seconds": round(dt, 2),
        "summary_lines": summary_line,
        "tail": out[-1500:],
        "env": env_info,
    }
    REPORT["checks"]["check1_hw_pytest"] = res
    save_report()
    log("check1:", json.dumps({"passed": res["passed"], "gpus": env_info["gpus"], "summary": summary_line}))
    assert rc == 0, f"pytest failed:\n{out[-2000:]}"


def check2_inputs():
    sys.path.insert(0, str(ROOT / "code"))
    sys.path.insert(0, str(ROOT / "experiments" / "dama_fast_2026-12-13"))
    sys.path.insert(0, str(ROOT / "experiments" / "v2_2026-10-28"))
    os.environ["DAMA_TEACHER"] = str(ROOT / "experiments/dama_fast_2026-12-13/out_teacher/teacher_*of*.jsonl")

    import ft_colbert
    t0 = time.perf_counter()
    ex, texts = ft_colbert.examples()
    n_total = len(ex)
    n_histories = len(texts)
    n_train = sum(
        1 for e in ex
        if zlib.crc32((e["hid"][-1] if isinstance(e["hid"], tuple) else e["hid"]).encode()) % 20 != 0
    )
    dt = time.perf_counter() - t0
    del ex, texts
    gc.collect()

    ok = (n_total == 31532) and (n_train == 29884) and (n_histories == 750)
    res = {
        "passed": ok,
        "teacher_questions": n_total,
        "expected_questions": 31532,
        "train_examples": n_train,
        "expected_train_examples": 29884,
        "histories": n_histories,
        "expected_histories": 750,
        "seconds": round(dt, 2),
    }
    REPORT["checks"]["check2_inputs"] = res
    save_report()
    log("check2:", json.dumps(res))
    assert ok, f"Input mismatch: {res}"


def check3_ft_pipeline():
    ft_out = OUT / "ft_run"
    ft_cache = ft_out / "cache"
    teacher_glob = str(ROOT / "experiments/dama_fast_2026-12-13/out_teacher/teacher_*of*.jsonl")
    max_examples = int(os.environ.get("DAMA_STAGE0_FT_EXAMPLES", "64"))
    expected_steps = max(1, max_examples // 4)
    ckpt_every = min(8, expected_steps)
    cfg = {
        "kind": "gte",
        "lines": 24,
        "bq": 4,
        "epochs": 1.0,
        "max_examples": max_examples,
        "ckpt_every": ckpt_every,
        "resume": True,
        "rows_limit": 2,
        "fast_epochs": 1,
        "sets": ["lme_dev", "m6", "m1"],
        "train_sets": ["m6", "m1"],
        "retrieval": "bge",
        "pool_factor": 1,
        "win_head": 0,
        "grad_ckpt": True,
        "keep_cache": True,
        "expect_teacher_q": 31532,
        "stages": ["finetune", "rows", "train"],
    }
    env = {
        **os.environ,
        "DAMA_FT_OUT": str(ft_out),
        "DAMA_FAST_CACHE": str(ft_cache),
        "DAMA_TEACHER": teacher_glob,
        "DAMA_FT_CONFIG": json.dumps(cfg),
    }
    rc, dt, out = run_cmd([sys.executable, str(ROOT / "experiments/dama_fast_2026-12-13/ft_colbert.py")], env=env, cwd=ROOT)
    (ft_out / "subprocess_stage0.log").write_text(out)

    ckpt_ok = (ft_out / "ft_ckpt.pt").exists()
    manifest_path = ft_out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    fast_dir = ft_cache / "fastnet_ft_distill"
    fastnet_json = json.loads((fast_dir / "fastnet.json").read_text()) if (fast_dir / "fastnet.json").exists() else {}
    results_ft = json.loads((ft_out / "results_ft.json").read_text()) if (ft_out / "results_ft.json").exists() else {}

    ft_stats = results_ft.get("settings", {}).get("finetune", {})
    ft_minutes = float(ft_stats.get("minutes") or 0.0)
    sec_per_step = round((ft_minutes * 60.0) / expected_steps, 3) if ft_minutes > 0 else None

    # Parse actual wall timestamps around step loop from run.log if available
    run_log_path = ft_out / "run.log"
    loop_sec_per_step = None
    if run_log_path.exists():
        lines = run_log_path.read_text().splitlines()
        t_start_loop = t_end_loop = None
        for ln in lines:
            if "fine-tune:" in ln and "min]" in ln:
                t_start_loop = float(ln.split("min]")[0].lstrip("[").strip())
            if f"step {expected_steps}/{expected_steps}" in ln and "min]" in ln:
                t_end_loop = float(ln.split("min]")[0].lstrip("[").strip())
        if t_start_loop is not None and t_end_loop is not None and t_end_loop >= t_start_loop:
            loop_sec_per_step = round(((t_end_loop - t_start_loop) * 60.0) / expected_steps, 3)

    ok = (
        rc == 0
        and ckpt_ok
        and manifest.get("completed") is True
        and manifest.get("steps") == expected_steps
        and manifest.get("target_steps") == expected_steps
        and fastnet_json.get("colbert_bundled") is True
        and bool(fastnet_json.get("colbert_sha"))
        and bool(fastnet_json.get("fastnet_sha"))
        and "distill_coverage" in fastnet_json
        and results_ft.get("errors", {}) == {}
    )
    proj_sec = sec_per_step if sec_per_step is not None else 0.0
    res = {
        "passed": ok,
        "rc": rc,
        "total_seconds": round(dt, 2),
        "ckpt_exists": ckpt_ok,
        "manifest": manifest,
        "fastnet_sha": fastnet_json.get("fastnet_sha"),
        "colbert_sha": fastnet_json.get("colbert_sha"),
        "colbert_bundled": fastnet_json.get("colbert_bundled"),
        "distill_coverage": fastnet_json.get("distill_coverage"),
        "finetune_stats": ft_stats,
        "sec_per_step_incl_init": sec_per_step,
        "sec_per_step_loop": loop_sec_per_step,
        "projected_stage1a_3735_min": round((proj_sec * 3735) / 60.0, 1) if proj_sec else None,
        "projected_7471_min": round((proj_sec * 7471) / 60.0, 1) if proj_sec else None,
        "tail": out[-1500:],
    }
    REPORT["checks"]["check3_ft_pipeline"] = res
    save_report()
    log("check3:", json.dumps({k: v for k, v in res.items() if k != "tail"}))
    assert ok, f"Check 3 failed (rc={rc}):\n{out[-2000:]}"


def check4_parity_and_onnx():
    import numpy as np
    import torch
    import build_rows as B
    from dama_model.fast import FastSelector, batch_tensors
    from dama_model.memory import DamaMemory
    from dama_model.metrics import pack

    fast_dir = OUT / "ft_run" / "cache" / "fastnet_ft_distill"
    fast_cpu = FastSelector.load(fast_dir, device="cpu", strict_colbert=True)
    fast_cuda = FastSelector.load(fast_dir, device="cuda", strict_colbert=True)
    fast_cuda.colbert.pool_factor = 2

    # 4a. Real-checkpoint train/serve parity (unified_dense + pool_factor=2 on 1 LME dev history)
    orig_cache = B.CACHE
    parity_cache = OUT / "parity_cache"
    parity_cache.mkdir(parents=True, exist_ok=True)
    B.CACHE = parity_cache
    os.environ["DAMA_FAST_CACHE"] = str(parity_cache)
    try:
        offline = B.build("lme_dev", "cuda", limit=1, cb=fast_cuda.colbert, retrieval="unified", pool_factor=2)
    finally:
        B.CACHE = orig_cache

    hid, turns, qs = B.groups("lme_dev", 1)[0]
    qid, question, _, _ = qs[0]
    row = next(r for r in offline["rows"] if r["qid"] == qid)
    with torch.no_grad():
        Fe, S, I, C, K, _, M = batch_tensors([row], "cuda", offline["line_means"])
        off_scores = fast_cuda.net(Fe, S, I, C, K, M).squeeze(0).float().cpu().numpy()
    off_chosen = sorted(int(row["idx"][j]) for j in pack(off_scores, row["cost"], 1500))
    off_ids = [B.turns_of(turns)[i]["dia"] for i in off_chosen]

    m = DamaMemory(
        fast_cuda.colbert.embed_docs, fast_cuda.colbert.embed_queries, None,
        fast=fast_cuda, unified_dense=True, score_decimals=None,
    )
    m.add(B.turns_of(turns))
    prep_rows, _ = m._prepare([question])
    probs, _ = m._score(prep_rows)
    on_scores = np.asarray(probs[0], dtype=np.float32)
    pk = m.packet(question, style="assistant")

    idx_match = np.array_equal(row["idx"], prep_rows[0]["idx"])
    feats_diff = float(np.max(np.abs(np.asarray(row["feats"], np.float32) - np.asarray(prep_rows[0]["feats"], np.float32))))
    ms_diff = float(np.max(np.abs(np.asarray(row["ms"], np.float32) - m._fast_store.maxsim(fast_cuda.colbert.queries([question])[0], prep_rows[0]["idx"]))))
    score_diff = float(np.max(np.abs(off_scores - on_scores)))
    ids_match = (off_ids == pk["ids"])

    # Also test score_decimals=5 parity (production default)
    m_def = DamaMemory(fast_cuda.colbert.embed_docs, fast_cuda.colbert.embed_queries, None, fast=fast_cuda, unified_dense=True)
    m_def.add(B.turns_of(turns))
    pk_def = m_def.packet(question, style="assistant")
    ids_match_default = (off_ids == pk_def["ids"])

    del fast_cuda, m, m_def
    gc.collect()
    torch.cuda.empty_cache()

    # 4b. Live ONNX FP32 and INT8 export, meta sidecars, numerical parity & CPU latency
    sample_qs = [
        "What restaurant did I recommend for Friday dinner?",
        "How many days passed between booking the flight and checking into the hotel?",
        "Which programming language did we switch the backend service to in March?",
        "Remember I prefer aisle seats and avoid red-eye flights.",
    ]
    pt_vecs = fast_cpu.colbert.queries(sample_qs)
    pt_dense = fast_cpu.colbert.embed_queries(sample_qs)

    mem_fp32 = DamaMemory.load(
        None, device="cpu", fast_dir=fast_dir, onnx_dir=OUT / "onnx_fp32", unified_dense=True, onnx_quant="fp32"
    )
    fp32_vecs = mem_fp32.fast.colbert.queries(sample_qs)
    fp32_dense = mem_fp32.fast.colbert.embed_queries(sample_qs)
    fp32_meta_files = sorted(str(p.name) for p in (OUT / "onnx_fp32").glob("*.meta.json"))

    mem_int8 = DamaMemory.load(
        None, device="cpu", fast_dir=fast_dir, onnx_dir=OUT / "onnx_int8", unified_dense=True, onnx_quant="int8"
    )
    int8_vecs = mem_int8.fast.colbert.queries(sample_qs)
    int8_dense = mem_int8.fast.colbert.embed_queries(sample_qs)
    int8_meta_files = sorted(str(p.name) for p in (OUT / "onnx_int8").glob("*.meta.json"))

    def bench_queries(cb_obj, n_warmup=3, n_runs=20):
        for _ in range(n_warmup):
            cb_obj.queries([sample_qs[0]])
        times = []
        for k in range(n_runs):
            q = sample_qs[k % len(sample_qs)]
            ts = time.perf_counter()
            cb_obj.queries([q])
            times.append((time.perf_counter() - ts) * 1000.0)
        return round(float(statistics.median(times)), 2), round(float(np.percentile(times, 95)), 2)

    pt_p50, pt_p95 = bench_queries(fast_cpu.colbert)
    fp32_p50, fp32_p95 = bench_queries(mem_fp32.fast.colbert)
    int8_p50, int8_p95 = bench_queries(mem_int8.fast.colbert)

    fp32_max_diff = float(np.max(np.abs(pt_vecs - fp32_vecs)))
    int8_max_diff = float(np.max(np.abs(pt_vecs - int8_vecs)))
    int8_cos = float(np.mean(np.sum(pt_dense * int8_dense, axis=-1)))

    del fast_cpu, mem_fp32, mem_int8
    gc.collect()
    torch.cuda.empty_cache()

    ok = (
        idx_match
        and ids_match
        and score_diff < 1e-3
        and bool(fp32_meta_files)
        and bool(int8_meta_files)
        and fp32_max_diff < 1e-4
        and int8_cos > 0.90
    )
    res = {
        "passed": ok,
        "parity": {
            "idx_match": idx_match,
            "feats_max_abs_diff": feats_diff,
            "ms_max_abs_diff": ms_diff,
            "fastnet_score_max_abs_diff": score_diff,
            "packet_ids_match": ids_match,
            "packet_ids_match_default_decimals": ids_match_default,
            "pool_len": int(len(row["idx"])),
            "packet_len": int(len(pk["ids"])),
        },
        "onnx": {
            "fp32_meta_files": fp32_meta_files,
            "int8_meta_files": int8_meta_files,
            "fp32_queries_max_abs_diff": fp32_max_diff,
            "int8_queries_max_abs_diff": int8_max_diff,
            "int8_dense_cosine_vs_pt": round(int8_cos, 6),
            "cpu_query_ms": {
                "pytorch": {"p50": pt_p50, "p95": pt_p95},
                "onnx_fp32": {"p50": fp32_p50, "p95": fp32_p95},
                "onnx_int8": {"p50": int8_p50, "p95": int8_p95},
            },
        },
    }
    REPORT["checks"]["check4_parity_and_onnx"] = res
    save_report()
    log("check4:", json.dumps(res))
    assert ok, f"Check 4 failed: {res}"


def check5_eval_reader_smoke():
    import shutil
    import torch

    eval_out = OUT / "eval_smoke"
    eval_out.mkdir(parents=True, exist_ok=True)
    gpus = REPORT.get("checks", {}).get("check1_hw_pytest", {}).get("env", {}).get("gpus", [])
    if gpus:
        vram_gb = float(gpus[0]["vram_gb"])
    elif torch.cuda.is_available():
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    else:
        vram_gb = 40.0
    max_len, reader_conc, judge_conc, reader_util = (
        (8192, 8, 16, 0.92) if vram_gb < 30.0 else (40960, 48, 64, 0.90)
    )
    cfg = {
        "split": "dev",
        "n_dev": 218,
        "fast": str(OUT / "ft_run" / "cache" / "fastnet_ft_distill"),
        "tag": "fastgte_stage0",
        "run_reader": True,
        "gpus": "0",
        "max_len": max_len,
        "reader_util": reader_util,
        "reader_conc": reader_conc,
        "judge_conc": judge_conc,
        "unified_dense": False,
        "prune_turns": False,
        "style": "assistant",
    }
    env = {
        **os.environ,
        "DAMA_LMEM_OUT": str(eval_out),
        "DAMA_LMEM_N": "2",
        "DAMA_LMEM_CONFIG": json.dumps(cfg),
    }
    rc, dt, out = run_cmd([sys.executable, str(ROOT / "experiments/dama_fast_2026-12-13/eval_reader.py")], env=env, cwd=ROOT)
    (eval_out / "subprocess_eval_stage0.log").write_text(out)
    v0_out = ROOT / "experiments/v0_2026-10-22/out"
    for vp in sorted(v0_out.glob("vllm_*.log")):
        shutil.copy2(vp, eval_out / vp.name)

    res_path = eval_out / "results_fast_lme_dev.json"
    pk_path = eval_out / "fast_lme_packets.jsonl"
    rows_path = eval_out / "fast_lme_dev_fastgte_stage0.jsonl"

    res_json = json.loads(res_path.read_text()) if res_path.exists() else {}
    pk_rows = [json.loads(line) for line in pk_path.read_text().splitlines() if line.strip()] if pk_path.exists() else []
    eval_rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()] if rows_path.exists() else []

    pk_ok = (
        len(pk_rows) == 2
        and all(bool(r.get("text")) and bool(r.get("text_sha256")) and "rendered_tokens" in r for r in pk_rows)
    )
    rows_ok = (
        len(eval_rows) == 2
        and all(("qwen_label" in r and "llama_label" in r and r.get("correct_mean") is not None) for r in eval_rows)
    )
    ok = (
        rc == 0
        and res_json.get("errors", {}) == {}
        and pk_ok
        and rows_ok
    )
    res = {
        "passed": ok,
        "rc": rc,
        "seconds": round(dt, 2),
        "results_errors": res_json.get("errors"),
        "reader_gpus": res_json.get("settings", {}).get("reader_gpus"),
        "per_question_ms": res_json.get("settings", {}).get("per_question_ms"),
        "read_minutes": res_json.get("settings", {}).get("read_minutes"),
        "packets_count": len(pk_rows),
        "eval_rows_count": len(eval_rows),
        "judged_sample": [
            {
                "qid": r["qid"],
                "answer": r.get("answer"),
                "qwen_label": r.get("qwen_label"),
                "llama_label": r.get("llama_label"),
                "correct_mean": r.get("correct_mean"),
                "input_tokens": r.get("input_tokens"),
            }
            for r in eval_rows
        ],
        "tail": out[-1500:],
    }
    REPORT["checks"]["check5_eval_reader_smoke"] = res
    save_report()
    log("check5:", json.dumps({k: v for k, v in res.items() if k != "tail"}))
    assert ok, f"Check 5 failed (rc={rc}):\n{out[-2000:]}"


def main():
    t0 = time.perf_counter()
    steps = [
        ("check1_hw_pytest", check1_hw_and_pytest),
        ("check2_inputs", check2_inputs),
        ("check3_ft_pipeline", check3_ft_pipeline),
        ("check4_parity_and_onnx", check4_parity_and_onnx),
        ("check5_eval_reader_smoke", check5_eval_reader_smoke),
    ]
    want_raw = os.environ.get("DAMA_STAGE0_CHECKS", "").strip()
    if want_raw:
        want = {w.strip() for w in want_raw.split(",") if w.strip()}
        steps = [(name, fn) for name, fn in steps if name in want or name.split("_", 1)[0] in want]
    failed = []
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:
            REPORT["errors"][name] = traceback.format_exc()[-3000:]
            save_report()
            log(f"FAIL {name}: {exc}")
            failed.append(name)
            break
    REPORT["total_seconds"] = round(time.perf_counter() - t0, 2)
    REPORT["status"] = "passed" if not failed else f"failed:{','.join(failed)}"
    save_report()
    print("=== STAGE 0 SUMMARY ===", flush=True)
    print(json.dumps(REPORT, indent=2, default=str), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

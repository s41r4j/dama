"""Sealed Goal 2 LongMemEval-S ENGRAM runner for Colab H100 / A100 (council-approved, resumable).

Council guardrails (29 Dec 2026, Opus 5.5 / Astra / Neon unanimous):
- GPU order: H100 -> A100 (skip L4 due to 95M prefill FLOPs > 140 CU).
- Shared FP32 CUDA bge-small embedder (~0.2 GB, thread-locked) + vLLM --gpu-memory-utilization 0.85,
  --max-model-len 8192, --max-num-seqs 128, --dtype bfloat16.
- Length-stratified 4-history pilot (20/40/60/80th pct by turn count) after warmup; project total CU
  from (setup_CU + live_CU/hr * pilot_wall_s * total_turns / pilot_turns / 3600); abort if > 95 CU.
- Full run fans out 8 histories x 16 threads = 128 concurrent requests, reusing pilot checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "code"
SEALED_REF = HERE.parent / "dama_sealed_2026-12-03/out_sealed_lme/sealed_lme_holdout_ua1500.jsonl"


def sealed_qids() -> list[str]:
    rows = [json.loads(line) for line in SEALED_REF.open()]
    ids = sorted(r["qid"] for r in rows)
    assert len(ids) == 272 and hashlib.sha256(" ".join(ids).encode()).hexdigest()[:16] == "c85adf4db1a7fb8e"
    return ids


def pack_bundle() -> Path:
    sys.path.insert(0, str(SRC))
    from dama_model.memory import READER_MAX_NEW, READER_RULES

    dest = Path(tempfile.mkdtemp(prefix="colab-engram-")) / "engram_bundle.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/engram"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.write(HERE / "engram_batch.py", "engram_batch.py")
        z.writestr(
            "config.json",
            json.dumps(
                {
                    "qids": sealed_qids(),
                    "reader_rules": READER_RULES["assistant"],
                    "reader_max_new": READER_MAX_NEW["assistant"],
                }
            ),
        )
        z.writestr("run_sealed_engram.py", RUNNER)
    return dest


RUNNER = r"""import argparse, json, os, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

OUT = Path("/content/engram_out")
RES = OUT / "results"
BASE = "http://127.0.0.1:8011"


def parse_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[1].strip().split("\n")[0].strip()
    lines = [l for l in text.split("\n") if l.strip()]
    return lines[-1].strip() if lines else ""


class LockedEncoder:
    def __init__(self, device: str = "cuda"):
        from sentence_transformers import SentenceTransformer
        self._m = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
        self._lock = Lock()

    def encode(self, *args, **kw):
        with self._lock:
            return self._m.encode(*args, **kw)


def ensure_server():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            if r.status == 200:
                print("[engram] reusing running vLLM server", flush=True)
                return 0.0
    except OSError:
        pass
    t_setup = time.monotonic()
    os.environ.update(
        HF_HOME="/content/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    if not Path("/content/vllm_env/bin/vllm").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv", "tiktoken", "openai", "huggingface_hub", "sentence-transformers"], check=True)
        subprocess.run(["uv", "venv", "--python", "3.12", "/content/vllm_env"], check=True)
        subprocess.run(["uv", "pip", "install", "-q", "--python", "/content/vllm_env/bin/python", "vllm==0.32.0"], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/content/vllm_env/bin/vllm", "serve", "Qwen/Qwen3.5-9B", "--served-model-name", "m",
        "--host", "127.0.0.1", "--port", "8011", "--dtype", "bfloat16",
        "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
        "--max-num-seqs", "128", "--seed", "0",
    ]
    srv = subprocess.Popen(cmd, start_new_session=True, stdout=(OUT / "server.log").open("a"), stderr=subprocess.STDOUT)
    while time.monotonic() - t_setup < 900:
        if srv.poll() is not None:
            raise RuntimeError("vLLM exited early; check /content/engram_out/server.log")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    dur = round(time.monotonic() - t_setup, 1)
                    print(f"[engram] vLLM ready in {dur}s", flush=True)
                    return dur
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError("vLLM startup timeout")


def ensure_data(wanted: list[str]):
    from huggingface_hub import hf_hub_download
    items_dir = Path("/content/engram_items")
    items_dir.mkdir(parents=True, exist_ok=True)
    meta_path = items_dir / "_turn_counts.json"
    if meta_path.exists() and all((items_dir / f"{q}.json").exists() for q in wanted):
        return items_dir, json.loads(meta_path.read_text())
    raw_path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    want_set = set(wanted)
    counts = {}
    for it in json.loads(Path(raw_path).read_text()):
        qid = it["question_id"]
        if qid not in want_set:
            continue
        sessions = []
        nturns = 0
        for sid, date, sess in zip(it["haystack_session_ids"], it["haystack_dates"], it["haystack_sessions"]):
            turns = []
            for i, t in enumerate(sess):
                txt = (t.get("content") or "").strip()
                if txt:
                    turns.append(dict(dia=f"{qid}:{sid}:{i}", speaker=t.get("role", "user"), text=txt))
            if turns:
                sessions.append(dict(sid=f"{qid}:{sid}", date=date, turns=turns))
                nturns += len(turns)
        counts[qid] = nturns
        (items_dir / f"{qid}.json").write_text(
            json.dumps(dict(qid=qid, question=it["question"].strip(), date=it.get("question_date") or "", sessions=sessions))
        )
    assert len(counts) == len(want_set)
    meta_path.write_text(json.dumps(counts))
    return items_dir, counts


def run_one(qid: str, cfg: dict, items_dir: Path, encoder):
    from dmbm.schema import Session, Turn
    from dmbm.systems import base
    from engram_batch import ExtendedEngram

    out_file = RES / f"{qid}.json"
    if out_file.exists():
        return "cached"
    item = json.loads((items_dir / f"{qid}.json").read_text())
    sessions = [
        Session(s["sid"], s["date"], [Turn(t["speaker"], t["text"], t["dia"]) for t in s["turns"]])
        for s in item["sessions"]
    ]
    retries = dict(retry_attempts=0, retry_recovered=0, retry_failed=0)
    rlock = Lock()

    class SealedEngram(ExtendedEngram):
        def request(self, prompt):
            from dmbm.systems.engram import EPISODIC, PROCEDURAL, ROUTER, SEMANTIC, _json
            kind = next(k for k, t in [("route", ROUTER), ("episodic", EPISODIC),
                                       ("semantic", SEMANTIC), ("procedural", PROCEDURAL)]
                        if prompt.startswith(t.split("{")[0]))
            limit = 300 if kind == "route" else 1024
            resp = self.client.chat.completions.create(
                model=self.llm_model, messages=[{"role": "user", "content": prompt}], max_tokens=limit
            )
            ch = resp.choices[0]
            if ch.finish_reason == "length":
                with rlock:
                    retries["retry_attempts"] += 1
                resp2 = self.client.chat.completions.create(
                    model=self.llm_model, messages=[{"role": "user", "content": prompt}],
                    max_tokens=min(4096, 2 * limit),
                )
                ch2 = resp2.choices[0]
                if ch2.finish_reason == "stop" and (ch2.message.content or "").strip():
                    with rlock:
                        retries["retry_recovered"] += 1
                    ch = ch2
                else:
                    with rlock:
                        retries["retry_failed"] += 1
                    ch = ch2
            val = _json(ch.message.content or "")
            status = "parsed" if isinstance(val, dict) and val else "empty_or_invalid"
            with self.lock:
                self.counts[f"{kind}/{ch.finish_reason}/{status}"] += 1
            return val

    obj = SealedEngram(encoder=encoder, llm_url=BASE + "/v1", workdir=f"/content/engram_work/{qid}")
    t0 = time.monotonic()
    try:
        obj.ingest(qid, sessions)
        obj.measure_budget = 1500
        raw_packet = obj.context(qid, item["question"], item["date"])
        matched = obj.matched_packet
        tok = base.ntok(matched)
        assert 0 <= tok <= 1500
        user_msg = f"MEMORY:\n{matched}\n\nCURRENT DATE: {item['date']}\nQUESTION: {item['question']}\nNOTES:"
        reply = obj.client.chat.completions.create(
            model=obj.llm_model,
            messages=[
                {"role": "system", "content": cfg["reader_rules"]},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            max_tokens=cfg["reader_max_new"],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = reply.choices[0].message.content or ""
        assert reply.choices[0].finish_reason == "stop" and raw.strip()
        rec = dict(
            qid=qid,
            method="engram",
            bench="lme",
            sessions=len(sessions),
            done=obj.done,
            truncated=obj.truncated,
            seconds=round(time.monotonic() - t0, 2),
            stats=obj.stats,
            retries=retries,
            input_tokens=int(tok),
            native_tokens=int(base.ntok(raw_packet)),
            raw=raw,
            parsed=parse_answer(raw),
        )
        RES.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(rec))
        return f"ok {rec['seconds']}s tok={tok} retries={retries}"
    finally:
        obj.close(qid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = json.loads(Path("config.json").read_text())
    setup_s = ensure_server()
    items_dir, counts = ensure_data(cfg["qids"])
    encoder = LockedEncoder("cuda")

    # Warmup 1 short call to vLLM + 1 encode so timing excludes cold start
    from openai import OpenAI
    OpenAI(api_key="local", base_url=BASE + "/v1").chat.completions.create(
        model="m", messages=[{"role": "user", "content": "Say ok"}], max_tokens=8, temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    encoder.encode(["warmup"], normalize_embeddings=True)

    ordered = sorted(cfg["qids"], key=lambda q: (counts[q], q))
    if args.mode == "pilot":
        idxs = [int(p * (len(ordered) - 1)) for p in (0.20, 0.40, 0.60, 0.80)]
        target = [ordered[i] for i in idxs]
        workers = 4
    else:
        target = [q for q in cfg["qids"] if not (RES / f"{q}.json").exists()]
        workers = args.workers

    target_turns = sum(counts[q] for q in target)
    total_turns = sum(counts.values())
    t0 = time.monotonic()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_one, q, cfg, items_dir, encoder): q for q in target}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                msg = fut.result()
                done += 1
                print(f"[{done}/{len(target)}] {q} (turns={counts[q]}): {msg}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {q}: {type(exc).__name__}: {exc}", flush=True)
    wall = round(time.monotonic() - t0, 2)
    proj_h = round(wall * (total_turns / max(1, target_turns)) / 3600.0, 2)
    summary = dict(
        mode=args.mode, workers=workers, setup_seconds=setup_s,
        done=done, failed=failed, target_turns=target_turns, total_turns=total_turns,
        wall_seconds=wall, sec_per_history=round(wall / max(1, done), 2),
        projected_272_hours=proj_h,
    )
    (OUT / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY=" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
"""

if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        print(pack_bundle())
    else:
        raise SystemExit("Usage: python sealed_engram_colab.py pack")

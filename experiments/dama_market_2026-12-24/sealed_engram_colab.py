"""Sealed Goal 2 LongMemEval-S ENGRAM runner for Colab A100 (resumable, per-history checkpointed).

Run inside Colab VM after uploading the zipped bundle:
  python run_sealed_engram.py --start 0 --end 4 --workers 4   # 4-history pilot (~5 min after startup)
  python run_sealed_engram.py --start 0 --end 272 --workers 4 # full 272 sealed run (skips done qids)

Or locally to build the self-contained upload archive:
  python sealed_engram_colab.py pack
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


RUNNER = r"""import argparse, json, os, re, signal, subprocess, sys, time, urllib.request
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


def ensure_server():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            if r.status == 200:
                print("[engram] reusing running vLLM server", flush=True)
                return None
    except OSError:
        pass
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
        "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "64", "--seed", "0",
    ]
    srv = subprocess.Popen(cmd, start_new_session=True, stdout=(OUT / "server.log").open("a"), stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900:
        if srv.poll() is not None:
            raise RuntimeError("vLLM exited early; check /content/engram_out/server.log")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[engram] vLLM ready in {time.monotonic() - t0:.1f}s", flush=True)
                    return srv
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError("vLLM startup timeout")


def ensure_data(wanted: set[str]):
    from huggingface_hub import hf_hub_download
    items_dir = Path("/content/engram_items")
    items_dir.mkdir(parents=True, exist_ok=True)
    missing = [q for q in wanted if not (items_dir / f"{q}.json").exists()]
    if not missing:
        return items_dir
    raw_path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    miss_set = set(missing)
    for it in json.loads(Path(raw_path).read_text()):
        qid = it["question_id"]
        if qid not in miss_set:
            continue
        sessions = []
        for sid, date, sess in zip(it["haystack_session_ids"], it["haystack_dates"], it["haystack_sessions"]):
            turns = []
            for i, t in enumerate(sess):
                txt = (t.get("content") or "").strip()
                if txt:
                    turns.append(dict(dia=f"{qid}:{sid}:{i}", speaker=t.get("role", "user"), text=txt))
            if turns:
                sessions.append(dict(sid=f"{qid}:{sid}", date=date, turns=turns))
        (items_dir / f"{qid}.json").write_text(
            json.dumps(dict(qid=qid, question=it["question"].strip(), date=it.get("question_date") or "", sessions=sessions))
        )
    return items_dir


def run_one(qid: str, cfg: dict, items_dir: Path):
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

    obj = SealedEngram(llm_url=BASE + "/v1", workdir=f"/content/engram_work/{qid}")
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
        return f"ok {rec['seconds']}s tok={tok}"
    finally:
        obj.close(qid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = json.loads(Path("config.json").read_text())
    qids = cfg["qids"][args.start:args.end]
    ensure_server()
    items_dir = ensure_data(set(qids))

    # Warm BGE embedder once in main thread before concurrent workers
    from dmbm.systems.engram import _embedder
    _embedder()

    t0 = time.monotonic()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, q, cfg, items_dir): q for q in qids}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                msg = fut.result()
                done += 1
                print(f"[{done}/{len(qids)}] {q}: {msg}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {q}: {type(exc).__name__}: {exc}", flush=True)
    wall = round(time.monotonic() - t0, 2)
    print(json.dumps(dict(start=args.start, end=args.end, workers=args.workers,
                          done=done, failed=failed, wall_seconds=wall,
                          sec_per_history=round(wall / max(1, done), 2))), flush=True)


if __name__ == "__main__":
    main()
"""

if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        print(pack_bundle())
    else:
        raise SystemExit("Usage: python sealed_engram_colab.py pack")

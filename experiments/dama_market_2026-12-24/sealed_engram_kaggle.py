"""Kaggle-native, disconnect-safe, per-history checkpointed Sealed ENGRAM runner (0 Colab CU).

Runs on FREE Kaggle dual-T4 with:
- Exact 272 sealed LongMemEval-S holdout IDs (digest c85adf4db1a7fb8e)
- ExtendedEngram (300 route / 1024 extract + uniform 1 bounded 2x retry rule, logged per history)
- Shared thread-locked FP32 CUDA bge-small embedder on GPU 0 (~0.2 GB) + vLLM --gpu-memory-utilization 0.83,
  --max-model-len 8192, --max-num-seqs 64, 4 concurrent histories x 16 threads = 64 in-flight
- Per-history immediate checkpointing to /kaggle/working/results/<qid>.json + 10.5h hard cap inside Kaggle's 12h limit
- `missing` mode auto-resumes only uncompleted histories across shards (zero lost work on disconnect!)
"""
from __future__ import annotations

import base64
import hashlib
import io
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


def stage(account: str, shard_name: str, qids: list[str], workers: int = 4) -> Path:
    assert account in ("s41r4j", "anonymousus3r"), f"Unauthorized account: {account}"
    assert qids, "Empty shard"
    sys.path.insert(0, str(SRC))
    from dama_model.memory import READER_MAX_NEW, READER_RULES

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/engram"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.write(HERE / "engram_batch.py", "engram_batch.py")
        z.writestr(
            "shard.json",
            json.dumps(
                dict(
                    shard=shard_name,
                    workers=workers,
                    qids=qids,
                    reader_rules=READER_RULES["assistant"],
                    reader_max_new=READER_MAX_NEW["assistant"],
                )
            ),
        )
        z.writestr("run_sealed_engram.py", RUNNER)

    dest = Path(tempfile.mkdtemp(prefix=f"sealed-engram-{shard_name}-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
deps = ["tiktoken==0.14.0", "openai==2.54.0", "huggingface_hub", "sentence-transformers"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], timeout=420, check=True)
subprocess.run([sys.executable, "run_sealed_engram.py"], cwd=work, timeout=41400, check=True)
"""
    )
    slug = f"{account}/dama-market-engram-{shard_name}"
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=slug,
                title=f"DAMA Market Engram {shard_name.upper()}",
                code_file="worker.py",
                language="python",
                kernel_type="script",
                is_private=True,
                enable_gpu=True,
                enable_tpu=False,
                enable_internet=True,
                machine_shape="NvidiaTeslaT4",
                dataset_sources=[],
                kernel_sources=[],
                competition_sources=[],
            )
        )
    )
    compile((dest / "worker.py").read_text(), "worker.py", "exec")
    return dest


RUNNER = r"""import json, os, re, signal, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

OUT = Path("/kaggle/working")
RES = OUT / "results"
BASE = "http://127.0.0.1:8011"


def _lme_date_key(d: str) -> str:
    return re.sub(r"\s*\([A-Za-z]+\)\s*", " ", d or "").strip()


def parse_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[1].strip().split("\n")[0].strip()
    lines = [l for l in text.split("\n") if l.strip()]
    return lines[-1].strip() if lines else ""


class LockedEncoder:
    def __init__(self, device: str = "cuda:0"):
        from sentence_transformers import SentenceTransformer
        self._m = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
        self._lock = Lock()

    def encode(self, *args, **kw):
        with self._lock:
            return self._m.encode(*args, **kw)


def run_one(qid: str, cfg: dict, items_dir: Path, encoder, hard_end: float):
    from dmbm.schema import Session, Turn
    from dmbm.systems import base
    from engram_batch import ExtendedEngram

    if time.monotonic() >= hard_end:
        return "skipped_deadline"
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
                else:
                    with rlock:
                        retries["retry_failed"] += 1
                ch = ch2
            val = _json(ch.message.content or "")
            status = "parsed" if isinstance(val, dict) and val else "empty_or_invalid"
            with self.lock:
                self.counts[f"{kind}/{ch.finish_reason}/{status}"] += 1
            return val

    obj = SealedEngram(encoder=encoder, llm_url=BASE + "/v1", workdir=str(Path.cwd() / f"w_{qid}"))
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
        assert raw.strip(), f"Empty reader output for {qid}"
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
            reader_finish=reply.choices[0].finish_reason,
            raw=raw,
            parsed=parse_answer(raw),
        )
        RES.mkdir(parents=True, exist_ok=True)
        tmp = RES / f"{qid}.json.tmp"
        tmp.write_text(json.dumps(rec))
        tmp.replace(out_file)
        return f"ok {rec['seconds']}s tok={tok}"
    finally:
        obj.close(qid)


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def main():
    from huggingface_hub import hf_hub_download

    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    assert len(names) == 2 and all("T4" in n for n in names)
    os.environ.update(
        HF_HOME="/tmp/dama_market_hf",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="1",
    )
    cfg = json.loads(Path("shard.json").read_text())
    wanted = set(cfg["qids"])
    raw_path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    items_dir = Path("items")
    items_dir.mkdir(exist_ok=True)
    found = 0
    for it in json.loads(Path(raw_path).read_text()):
        qid = it["question_id"]
        if qid not in wanted:
            continue
        sessions = []
        ordered = sorted(
            zip(it["haystack_dates"], it["haystack_session_ids"], it["haystack_sessions"]),
            key=lambda x: _lme_date_key(x[0]),
        )
        for date, sid, sess in ordered:
            turns = [dict(dia=f"{qid}:{sid}:{i}", speaker=t.get("role", "user"), text=(t.get("content") or "").strip())
                     for i, t in enumerate(sess) if (t.get("content") or "").strip()]
            if turns:
                sessions.append(dict(sid=f"{qid}:{sid}", date=date, turns=turns))
        (items_dir / f"{qid}.json").write_text(
            json.dumps(dict(qid=qid, question=it["question"].strip(), date=it.get("question_date") or "", sessions=sessions))
        )
        found += 1
    assert found == len(wanted), (found, len(wanted))

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True, timeout=150)
    subprocess.run(["uv", "venv", "--python", "3.12", "env"], check=True, timeout=180)
    subprocess.run(["uv", "pip", "install", "-q", "--python", "env/bin/python", "vllm==0.32.0"], check=True, timeout=720)
    # 0.83 utilization + 8192 max_model_len leaves ~2.5 GB/T4 for FP32 CUDA bge-small + ample KV cache
    cmd = [
        "env/bin/vllm", "serve", "Qwen/Qwen3.5-9B", "--served-model-name", "m",
        "--host", "127.0.0.1", "--port", "8011", "--dtype", "half",
        "--tensor-parallel-size", "2", "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.83", "--max-num-seqs", "64", "--seed", "0",
        "--disable-custom-all-reduce",
    ]
    server = subprocess.Popen(cmd, start_new_session=True, stdout=(OUT / "server.log").open("w"), stderr=subprocess.STDOUT)
    try:
        start = time.monotonic()
        while time.monotonic() - start < 1200:
            if server.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("startup")

        encoder = LockedEncoder("cuda:0")
        encoder.encode(["warmup"], normalize_embeddings=True)
        t_run = time.monotonic()
        hard_end = t_run + 37200  # 10.3h safety margin inside Kaggle 12h limit
        done = failed = skipped = 0
        statuses = {}
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            futs = {pool.submit(run_one, q, cfg, items_dir, encoder, hard_end): q for q in cfg["qids"]}
            for fut in as_completed(futs):
                q = futs[fut]
                try:
                    msg = fut.result()
                    if msg == "skipped_deadline":
                        skipped += 1
                    else:
                        done += 1
                    statuses[q] = msg
                except Exception as exc:
                    failed += 1
                    statuses[q] = f"FAIL:{type(exc).__name__}:{exc}"[:200]
        (OUT / "shard_summary.json").write_text(
            json.dumps(dict(shard=cfg["shard"], workers=cfg["workers"], wall_seconds=round(time.monotonic() - t_run, 2),
                            done=done, failed=failed, skipped=skipped, total=len(cfg["qids"]), statuses=statuses), indent=2)
        )
    finally:
        stop(server)


if __name__ == "__main__":
    main()
"""

if __name__ == "__main__":
    if sys.argv[2] == "missing":
        acct, shard_name, limit = sys.argv[1], sys.argv[3], int(sys.argv[4])
        w = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        all_ids = set(sealed_qids())
        done = set()
        for d in sorted(HERE.glob("out_engram_s*")):
            if not (d / "results").exists():
                continue
            for p in (d / "results").glob("*.json"):
                r = json.loads(p.read_text())
                if r.get("done") == r.get("sessions") and not r.get("truncated") and 0 <= int(r["input_tokens"]) <= 1500 and (r.get("raw") or "").strip():
                    done.add(r["qid"])
        missing = sorted(all_ids - done)[:limit]
        print(stage(acct, shard_name, missing, w))
    else:
        acct, name, s, e = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        w = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        print(stage(acct, name, sealed_qids()[s:e], w))

"""Stage sealed Goal 2 LongMemEval-S Mem0 shards on free Kaggle dual-T4 (zero Colab CU).

Council-approved protocol (28 Dec 2026, Opus 5.5 / Astra / Neon unanimous):
- Exact 272 sealed holdout IDs (digest c85adf4db1a7fb8e); no gold answers or labels sent to worker.
- Concurrency: 8 isolated Mem0 processes sharing 1 dual-T4 Qwen/Qwen3.5-9B vLLM server (40,960 ctx, temp 0, thinking off).
- Uniform length_stop rule: 1 bounded retry at min(4096, max(64, 2 * max_tokens)) per length-stopped writer call,
  logged per history; if retry also stops on length, keep Mem0 default and flag retry_failed.
- Budget: <= 1,500 o200k_base tokens (longest complete line prefix if native ever exceeds 1,500).
- Reader: sealed P4 assistant prompt, Qwen/Qwen3.5-9B, temp 0, thinking off, max_new=400, original date.
- Per-history JSON checkpointing under /kaggle/working/results/<qid>.json.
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


def stage(account: str, shard_name: str, start: int, end: int, workers: int = 8,
          explicit_qids: list[str] | None = None, *, method: str = "mem0_fixed",
          session_date_prompt: bool = True, dev_items: list[dict] | None = None) -> Path:
    assert account in ("s41r4j", "anonymousus3r"), f"Unauthorized account: {account}"
    assert method in ("mem0", "mem0_fixed")
    all_ids = sealed_qids()
    qids = [it["qid"] for it in dev_items] if dev_items is not None else (explicit_qids if explicit_qids is not None else all_ids[start:end])
    assert qids, "Empty shard"

    sys.path.insert(0, str(SRC))
    from dama_model.memory import READER_MAX_NEW, READER_RULES

    cfg_meta = {
        "method": method,
        "session_date_prompt": bool(session_date_prompt),
        "chronological_sort": True,
        "reader_max_new": READER_MAX_NEW["assistant"],
    }
    config_hash = hashlib.sha256(json.dumps(cfg_meta, sort_keys=True).encode()).hexdigest()[:12]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/thirdparty"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.writestr(
            "shard.json",
            json.dumps(
                {
                    "shard": shard_name,
                    "method": method,
                    "session_date_prompt": bool(session_date_prompt),
                    "config_hash": config_hash,
                    "mode": "dev" if dev_items is not None else "sealed",
                    "start": start,
                    "end": end,
                    "workers": workers,
                    "qids": qids,
                    "reader_rules": READER_RULES["assistant"],
                    "reader_max_new": READER_MAX_NEW["assistant"],
                }
            ),
        )
        if dev_items is not None:
            z.writestr("dev_items.json", json.dumps(dev_items))
        z.writestr("run_sealed_mem0.py", RUNNER)

    slug_prefix = "dama-market-mem0-fixed" if method == "mem0_fixed" else "dama-market-mem0"
    dest = Path(tempfile.mkdtemp(prefix=f"sealed-{method}-{shard_name}-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
deps = ["mem0ai==2.2.1", "chromadb==1.5.9", "qdrant-client==1.21.0", "tiktoken==0.14.0", "openai==2.54.0", "huggingface_hub"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], timeout=420, check=True)
subprocess.run([sys.executable, "run_sealed_mem0.py"], cwd=work, timeout=41400, check=True)
"""
    )
    slug = f"{account}/{slug_prefix}-{shard_name}"
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=slug,
                title=f"DAMA Market {method.replace('_', ' ').title()} {shard_name.upper()}",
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


def install_bounded_retry(counters):
    from openai.resources.chat import completions as cc
    orig = cc.Completions.create
    lock = Lock()

    def wrapped(self, *args, **kw):
        res = orig(self, *args, **kw)
        try:
            if res.choices[0].finish_reason != "length":
                return res
        except Exception:
            return res
        limit = kw.get("max_tokens") or 2048
        new_limit = min(4096, max(64, int(2 * limit)))
        with lock:
            counters["retry_attempts"] += 1
        retry = orig(self, *args, **dict(kw, max_tokens=new_limit))
        try:
            ch = retry.choices[0]
            if ch.finish_reason == "stop" and (ch.message.content or "").strip():
                with lock:
                    counters["retry_recovered"] += 1
                return retry
        except Exception:
            pass
        with lock:
            counters["retry_failed"] += 1
        return retry

    cc.Completions.create = wrapped
    return orig


def fit_budget(packet: str, limit: int = 1500):
    from dmbm.systems.base import ntok
    native = ntok(packet)
    if native <= limit:
        return packet, native, native, False
    lines = [ln for ln in packet.splitlines() if ln.strip()]
    for k in range(len(lines), 0, -1):
        cand = "\n".join(lines[:k])
        tok = ntok(cand)
        if tok <= limit:
            return cand, tok, native, True
    return "", 0, native, True


def run_one(qid: str):
    from openai import OpenAI
    from dmbm.schema import Session, Turn
    from dmbm.systems import base, thirdparty

    cfg = json.loads(Path("shard.json").read_text())
    item = json.loads((Path("items") / f"{qid}.json").read_text())
    base.USAGE.clear()
    sessions = [
        Session(s["sid"], s["date"], [Turn(t["speaker"], t["text"], t["dia"]) for t in s["turns"]])
        for s in item["sessions"]
    ]
    obj = thirdparty.Mem0(
        llm_url=BASE + "/v1",
        workdir=str(Path.cwd() / f"w_{qid}"),
        session_date_prompt=bool(cfg.get("session_date_prompt", False)),
    )
    counters = dict(retry_attempts=0, retry_recovered=0, retry_failed=0)
    orig = install_bounded_retry(counters)
    t0 = time.monotonic()
    try:
        obj.ingest(qid, sessions)
        packet = obj.context(qid, item["question"], item["date"])
        from openai.resources.chat import completions as cc
        cc.Completions.create = orig
        matched, tok, native_tok, trimmed = fit_budget(packet, 1500)
        assert 0 <= tok <= 1500
        user_msg = f"MEMORY:\n{matched}\n\nCURRENT DATE: {item['date']}\nQUESTION: {item['question']}\nNOTES:"
        client = OpenAI(api_key="local", base_url=BASE + "/v1")
        reply = client.chat.completions.create(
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
        elapsed = round(time.monotonic() - t0, 2)
        rec = dict(
            qid=qid,
            method=cfg.get("method", "mem0_fixed"),
            config_hash=cfg.get("config_hash", ""),
            session_date_prompt=bool(cfg.get("session_date_prompt", False)),
            patched_dates_count=sum(d is not None for d in getattr(obj, "patched_dates", [])),
            bench="lme",
            batch_size=cfg["workers"],
            sessions=len(sessions),
            done=obj.done,
            truncated=obj.truncated,
            seconds=elapsed,
            usage=dict(base.USAGE),
            retries=counters,
            input_tokens=int(tok),
            native_tokens=int(native_tok),
            trimmed=trimmed,
            reader_finish=reply.choices[0].finish_reason,
            raw=raw,
            parsed=parse_answer(raw),
        )
        RES.mkdir(parents=True, exist_ok=True)
        tmp = RES / f"{qid}.json.tmp"
        tmp.write_text(json.dumps(rec))
        tmp.replace(RES / f"{qid}.json")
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
        MEM0_TELEMETRY="False",
        ANONYMIZED_TELEMETRY="False",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="1",
    )
    cfg = json.loads(Path("shard.json").read_text())
    items_dir = Path("items")
    items_dir.mkdir(exist_ok=True)
    if cfg.get("mode") == "dev":
        for it in json.loads(Path("dev_items.json").read_text()):
            (items_dir / f"{it['qid']}.json").write_text(json.dumps(it))
    else:
        wanted = set(cfg["qids"])
        raw_path = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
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
            found += 1
        assert found == len(wanted), (found, len(wanted))

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True, timeout=150)
    subprocess.run(["uv", "venv", "--python", "3.12", "env"], check=True, timeout=180)
    subprocess.run(["uv", "pip", "install", "-q", "--python", "env/bin/python", "vllm==0.32.0"], check=True, timeout=720)
    cmd = [
        "env/bin/vllm", "serve", "Qwen/Qwen3.5-9B", "--served-model-name", "m",
        "--host", "127.0.0.1", "--port", "8011", "--dtype", "half",
        "--tensor-parallel-size", "2", "--max-model-len", "40960",
        "--gpu-memory-utilization", "0.90", "--max-num-seqs", "16", "--seed", "0",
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

        queue = list(cfg["qids"])
        active = {}
        statuses = {}
        t_run = time.monotonic()
        hard_end = t_run + 37800  # 10.5h safety margin inside Kaggle 12h limit
        err_dir = OUT / "errors"
        err_dir.mkdir(parents=True, exist_ok=True)
        try:
            while (queue or active) and time.monotonic() < hard_end:
                while queue and len(active) < cfg["workers"]:
                    q = queue.pop(0)
                    err_f = (err_dir / f"{q}.err").open("w")
                    active[q] = (subprocess.Popen(
                        [sys.executable, __file__, q],
                        start_new_session=True,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                        stdout=subprocess.DEVNULL,
                        stderr=err_f,
                    ), err_f)
                for q in list(active):
                    p, ef = active[q]
                    rc = p.poll()
                    if rc is not None:
                        ef.close()
                        if rc == 0:
                            (err_dir / f"{q}.err").unlink(missing_ok=True)
                        statuses[q] = rc
                        del active[q]
                time.sleep(3)
        finally:
            for p, ef in active.values():
                stop(p)
                ef.close()
        wall = round(time.monotonic() - t_run, 2)
        (OUT / "shard_summary.json").write_text(
            json.dumps(dict(shard=cfg["shard"], workers=cfg["workers"], wall_seconds=wall,
                            done=sum(v == 0 for v in statuses.values()), total=len(cfg["qids"]), statuses=statuses), indent=2)
        )
    finally:
        stop(server)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_one(sys.argv[1])
    else:
        main()
"""

if __name__ == "__main__":
    if sys.argv[2] == "dev5":
        from itertools import groupby
        acct = sys.argv[1]
        rows = json.loads((HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text())
        assert len(rows) == 218 and all(r["split"] == "dev" for r in rows)
        chosen = sorted((r for r in rows if r.get("type") == "temporal-reasoning" and not r["abs"]), key=lambda r: r["qid"])[:5]
        dev_items = []
        for r in chosen:
            sessions = []
            for sid, grp in groupby(r["turns"], lambda t: t["session"]):
                g = list(grp)
                sessions.append(dict(sid=f"{r['qid']}:{sid}", date=g[0]["date"], turns=[{k: t[k] for k in ("dia", "speaker", "text")} for t in g]))
            dev_items.append(dict(qid=r["qid"], question=r["question"], date=r["date"], sessions=sessions))
        print(stage(acct, "dev5", 0, len(dev_items), workers=5, method="mem0_fixed", session_date_prompt=True, dev_items=dev_items))
    elif sys.argv[2] == "missing":
        acct, shard_name = sys.argv[1], sys.argv[3]
        limit = int(sys.argv[4]) if len(sys.argv) > 4 else 68
        offset = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        w = int(sys.argv[6]) if len(sys.argv) > 6 else 8
        all_ids = set(sealed_qids())
        done = set()
        # Isolated strictly to out_mem0_fixed_s* — NEVER reads legacy 2026-corrupted out_mem0_s*!
        for d in sorted(HERE.glob("out_mem0_fixed_s*")):
            for p in (d / "results").glob("*.json"):
                r = json.loads(p.read_text())
                if (r.get("method") == "mem0_fixed" and r.get("session_date_prompt") is True
                        and r["done"] == r["sessions"] and not r["truncated"]
                        and 0 <= r["input_tokens"] <= 1500 and r["raw"].strip()):
                    done.add(r["qid"])
        missing = sorted(all_ids - done)[offset:offset + limit]
        assert missing, "No missing mem0_fixed histories in requested slice!"
        print(stage(acct, shard_name, 0, len(missing), w, explicit_qids=missing, method="mem0_fixed", session_date_prompt=True))
    else:
        acct, name, s, e = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        w = int(sys.argv[5]) if len(sys.argv) > 5 else 8
        print(stage(acct, name, s, e, w, method="mem0_fixed", session_date_prompt=True))

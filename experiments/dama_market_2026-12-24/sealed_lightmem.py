"""Goal 2 LightMem parity probe (5 dev histories CPU vs GPU LLMLingua-2+MiniLM) & sealed 272-history runner.

Council-approved (29 Dec 2026, Opus 5.5 / Astra / Neon unanimous):
- Run LightMem's LLMLingua-2 (~0.6 GB) + all-MiniLM-L6-v2 (~0.1 GB) on GPU alongside vLLM (--gpu-memory-utilization 0.80)
  on Kaggle dual-T4 to eliminate LightMem's 11 min/history CPU bottleneck without waiting on Colab A100.
- First run `parity` mode on 5 LongMemEval dev histories comparing CPU vs GPU outputs (packets, tokens, offline_update
  status, wall time) before scaling to all 272 sealed holdout histories.
- Uniform length_stop rule: 1 bounded retry at min(4096, max(64, 2 * max_tokens)), logged per history.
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


def stage(account: str, mode: str, start: int = 0, end: int = 5, workers: int = 4,
          shard_name: str | None = None, custom_qids: list[str] | None = None) -> Path:
    assert account in ("s41r4j", "anonymousus3r"), f"Unauthorized account: {account}"
    assert mode in ("parity", "sealed")
    sys.path.insert(0, str(SRC))
    from dama_model.memory import READER_MAX_NEW, READER_RULES

    if mode == "parity":
        rows = json.loads((HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text())
        assert len(rows) == 218 and all(r["split"] == "dev" for r in rows)
        chosen = sorted((r for r in rows if not r["abs"]), key=lambda r: r["qid"])[:5]
        qids = [r["qid"] for r in chosen]
        dev_items = [
            dict(
                qid=r["qid"],
                question=r["question"],
                date=r["date"],
                turns=[{k: t[k] for k in ("session", "date", "dia", "speaker", "text")} for t in r["turns"]],
            )
            for r in chosen
        ]
        slug = f"{account}/dama-market-lightmem-parity"
        title = "DAMA Market LightMem Parity"
    else:
        qids = list(custom_qids) if custom_qids is not None else sealed_qids()[start:end]
        assert qids
        dev_items = None
        tag = shard_name or f"{start}-{end}"
        slug = f"{account}/dama-market-lightmem-{tag}"
        title = f"DAMA Market LightMem {tag.replace('-', ' ').upper()}"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/graph_light"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.writestr(
            "cfg.json",
            json.dumps(
                dict(
                    mode=mode,
                    qids=qids,
                    workers=workers,
                    reader_rules=READER_RULES["assistant"],
                    reader_max_new=READER_MAX_NEW["assistant"],
                )
            ),
        )
        if dev_items is not None:
            z.writestr("dev5.json", json.dumps(dev_items))
        z.writestr("run_lightmem.py", RUNNER)

    dest = Path(tempfile.mkdtemp(prefix=f"lightmem-{mode}-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
deps = ["llmlingua==0.2.2", "qdrant-client==1.21.0", "tiktoken==0.14.0", "openai==2.54.0", "huggingface_hub", "nltk==3.9.1"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], timeout=420, check=True)
import nltk
for r in ("punkt", "punkt_tab"):
    nltk.download(r, quiet=True, raise_on_error=True)
subprocess.run([sys.executable, "run_lightmem.py"], cwd=work, timeout=41400, check=True)
"""
    )
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=slug,
                title=title,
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
from itertools import groupby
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


def make_lightmem(device: str, workdir: str):
    from dmbm.systems import graph_light

    class DeviceLightMem(graph_light.LightMem):
        def _config(self, tag):
            c = super()._config(tag)
            c["pre_compressor"]["configs"]["llmlingua_config"]["device_map"] = device
            c["text_embedder"]["configs"]["model_kwargs"] = {"device": device}
            return c

    return DeviceLightMem(llm_url=BASE + "/v1", workdir=workdir)


def run_one(qid: str, device: str, tag_suffix: str = ""):
    from openai import OpenAI
    from dmbm.schema import Session, Turn
    from dmbm.systems import base

    cfg = json.loads(Path("cfg.json").read_text())
    item = json.loads((Path("items") / f"{qid}.json").read_text())
    base.USAGE.clear()
    sessions = [
        Session(s["sid"], s["date"], [Turn(t["speaker"], t["text"], t["dia"]) for t in s["turns"]])
        for s in item["sessions"]
    ]
    obj = make_lightmem(device, str(Path.cwd() / f"w_{qid}_{tag_suffix}"))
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
            method="lightmem",
            device=device,
            bench="lme",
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
        fname = f"{qid}{tag_suffix}.json"
        tmp = RES / f"{fname}.tmp"
        tmp.write_text(json.dumps(rec))
        tmp.replace(RES / fname)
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
    cfg = json.loads(Path("cfg.json").read_text())
    items_dir = Path("items")
    items_dir.mkdir(exist_ok=True)
    if cfg["mode"] == "parity":
        for it in json.loads(Path("dev5.json").read_text()):
            sessions = []
            for sid, grp in groupby(it["turns"], lambda t: t["session"]):
                g = list(grp)
                sessions.append(dict(sid=sid, date=g[0]["date"], turns=g))
            (items_dir / f"{it['qid']}.json").write_text(
                json.dumps(dict(qid=it["qid"], question=it["question"], date=it["date"], sessions=sessions))
            )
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
    # 0.79 utilization + 12288 max_model_len + balanced <=2 workers/GPU leaves ample VRAM headroom & KV cache
    cmd = [
        "env/bin/vllm", "serve", "Qwen/Qwen3.5-9B", "--served-model-name", "m",
        "--host", "127.0.0.1", "--port", "8011", "--dtype", "half",
        "--tensor-parallel-size", "2", "--max-model-len", "12288",
        "--gpu-memory-utilization", "0.79", "--max-num-seqs", "16", "--seed", "0",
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

        # Pre-vendor LightMem once in main process
        from dmbm.systems.graph_light import vendor_lightmem
        vendor_lightmem(str(Path.cwd()))

        if cfg["mode"] == "parity":
            summary = {"mode": "parity", "pairs": {}}
            for idx, q in enumerate(cfg["qids"]):
                # Run CPU and GPU sequentially per history to get exact paired timing + parity
                for dev, env_gpu in (("cpu", ""), ("cuda:0", "0")):
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=env_gpu)
                    p = subprocess.Popen([sys.executable, __file__, q, "cuda:0" if env_gpu else "cpu", f"_{dev.split(':')[0]}"],
                                         start_new_session=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    rc = p.wait(timeout=3600)
                    summary["pairs"].setdefault(q, {})[dev] = rc
            (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
        else:
            queue = list(cfg["qids"])
            active = {}
            statuses = {}
            t_run = time.monotonic()
            hard_end = t_run + 37800
            err_dir = OUT / "errors"
            err_dir.mkdir(parents=True, exist_ok=True)
            try:
                while (queue or active) and time.monotonic() < hard_end:
                    while queue and len(active) < cfg["workers"]:
                        q = queue.pop(0)
                        gpu_id = min(("0", "1"), key=lambda g: sum(1 for _, _, gg in active.values() if gg == g))
                        err_f = (err_dir / f"{q}.err").open("w")
                        active[q] = (subprocess.Popen(
                            [sys.executable, __file__, q, "cuda:0", ""],
                            start_new_session=True,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_id),
                            stdout=subprocess.DEVNULL,
                            stderr=err_f,
                        ), err_f, gpu_id)
                    for q in list(active):
                        p, ef, _ = active[q]
                        rc = p.poll()
                        if rc is not None:
                            ef.close()
                            if rc == 0:
                                (err_dir / f"{q}.err").unlink(missing_ok=True)
                            statuses[q] = rc
                            del active[q]
                    time.sleep(3)
            finally:
                for p, ef, _ in active.values():
                    stop(p)
                    ef.close()
            (OUT / "shard_summary.json").write_text(
                json.dumps(dict(wall_seconds=round(time.monotonic() - t_run, 2),
                                done=sum(v == 0 for v in statuses.values()),
                                total=len(cfg["qids"]), statuses=statuses), indent=2)
            )
    finally:
        stop(server)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_one(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        main()
"""

if __name__ == "__main__":
    acct, mode = sys.argv[1], sys.argv[2]
    if mode == "missing":
        shard_name = sys.argv[3]
        limit = int(sys.argv[4]) if len(sys.argv) > 4 else 55
        offset = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        w = int(sys.argv[6]) if len(sys.argv) > 6 else 4
        done_ids = {p.stem for p in HERE.glob("out_lightmem_s*/results/*.json")}
        missing = [q for q in sealed_qids() if q not in done_ids][offset:offset + limit]
        assert missing, "No missing LightMem sealed histories in requested slice!"
        print(stage(acct, "sealed", workers=w, shard_name=shard_name, custom_qids=missing))
    else:
        s = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        e = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        w = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        print(stage(acct, mode, s, e, w))

"""30-min Graphiti JSON-collapse diagnostic on 2 real sessions of dev history 0a995998 (Opus 5.5 / Astra check).

Logs per-call status (finish_reason, prompt_tokens, completion_tokens, json_valid, error_type) without saving
private conversation text, so we distinguish a harness/xgrammar bug from genuine Graphiti infeasibility.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import zipfile
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "code"


def stage(account: str = "s41r4j") -> Path:
    assert account in ("s41r4j", "anonymousus3r")
    rows = json.loads((HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text())
    row, = [r for r in rows if r["qid"] == "0a995998" and not r["abs"]]
    sessions = []
    for sid, grp in groupby(row["turns"], lambda t: t["session"]):
        g = list(grp)
        sessions.append(dict(sid=sid, date=g[0]["date"], turns=[{k: t[k] for k in ("speaker", "text", "dia")} for t in g]))
    # Only first 2 sessions for a fast 15-30 min diagnostic
    sample = dict(qid=row["qid"], question=row["question"], date=row["date"], sessions=sessions[:2])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/graph_light"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.writestr("sample2.json", json.dumps(sample))
        z.writestr("run_diag.py", RUNNER)

    dest = Path(tempfile.mkdtemp(prefix="graphiti-diag-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
deps = ["graphiti-core[falkordb]==0.31.2", "falkordblite==0.14.0", "tiktoken==0.14.0", "openai==2.54.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], timeout=420, check=True)
subprocess.run([sys.executable, "run_diag.py"], cwd=work, timeout=2400, check=True)
"""
    )
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=f"{account}/dama-market-graphiti-diag",
                title="DAMA Market Graphiti Diag",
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


RUNNER = r"""import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
BASE = "http://127.0.0.1:8011"


def probe_child():
    from dmbm.schema import Session, Turn
    from dmbm.systems import base, graph_light
    from openai.resources.chat import completions as cc

    data = json.loads(Path("sample2.json").read_text())
    sessions = [
        Session(s["sid"], s["date"], [Turn(t["speaker"], t["text"], t["dia"]) for t in s["turns"]])
        for s in data["sessions"]
    ]
    base.count_llm()
    aorig = cc.AsyncCompletions.create
    calls = []

    async def traced(self, *args, **kw):
        t0 = time.monotonic()
        rf = kw.get("response_format")
        rf_type = rf.get("type") if isinstance(rf, dict) else str(type(rf).__name__)
        try:
            r = await aorig(self, *args, **kw)
            ch = r.choices[0]
            txt = ch.message.content or ""
            try:
                parsed = json.loads(txt)
                jstatus = f"ok:{type(parsed).__name__}:keys={len(parsed) if isinstance(parsed, dict) else len(parsed)}"
            except Exception as e:
                jstatus = f"invalid:{type(e).__name__}"
            u = r.usage
            calls.append(dict(
                sec=round(time.monotonic() - t0, 2),
                rf=rf_type,
                max_tokens=kw.get("max_tokens"),
                finish=ch.finish_reason,
                ptok=getattr(u, "prompt_tokens", None),
                ctok=getattr(u, "completion_tokens", None),
                chars=len(txt),
                json=jstatus,
            ))
            return r
        except Exception as exc:
            calls.append(dict(sec=round(time.monotonic() - t0, 2), rf=rf_type, error=f"{type(exc).__name__}: {exc}"[:200]))
            raise

    cc.AsyncCompletions.create = traced
    obj = graph_light.Graphiti(llm_url=BASE + "/v1", workdir=str(Path.cwd() / "g"))
    t0 = time.monotonic()
    err = None
    pkt_tok = 0
    try:
        obj.ingest(data["qid"], sessions)
        pkt = obj.context(data["qid"], data["question"], data["date"])
        pkt_tok = base.ntok(pkt)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"[:400]
    finally:
        obj.close(data["qid"])
    (OUT / "graphiti_diag.json").write_text(json.dumps(dict(
        done=obj.done, total_sessions=len(sessions), seconds=round(time.monotonic() - t0, 2),
        packet_tokens=pkt_tok, error=err, n_calls=len(calls), calls=calls,
    ), indent=2))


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
    os.environ.update(HF_HOME="/tmp/dama_market_hf", TOKENIZERS_PARALLELISM="false", VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True, timeout=150)
    subprocess.run(["uv", "venv", "--python", "3.12", "env"], check=True, timeout=180)
    subprocess.run(["uv", "pip", "install", "-q", "--python", "env/bin/python", "vllm==0.32.0"], check=True, timeout=720)
    config = json.dumps(dict(backend="xgrammar", disable_any_whitespace=True))
    cmd = [
        "env/bin/vllm", "serve", "Qwen/Qwen3.5-9B", "--served-model-name", "m",
        "--host", "127.0.0.1", "--port", "8011", "--dtype", "half",
        "--tensor-parallel-size", "2", "--max-model-len", "40960",
        "--gpu-memory-utilization", "0.90", "--max-num-seqs", "16", "--seed", "0",
        "--disable-custom-all-reduce", "--structured-outputs-config", config,
    ]
    server = subprocess.Popen(cmd, start_new_session=True, stdout=(OUT / "server.log").open("w"), stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1200:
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
        p = subprocess.Popen([sys.executable, __file__, "child"], start_new_session=True,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                             stdout=(OUT / "child.log").open("w"), stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=1500)
        except subprocess.TimeoutExpired:
            rc = "timeout"
        finally:
            stop(p)
        (OUT / "status.json").write_text(json.dumps({"rc": rc}))
    finally:
        stop(server)


if __name__ == "__main__":
    if sys.argv[1:] == ["child"]:
        probe_child()
    else:
        main()
"""

if __name__ == "__main__":
    print(stage(sys.argv[1] if len(sys.argv) > 1 else "s41r4j"))

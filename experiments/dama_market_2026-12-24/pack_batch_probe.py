"""Stage a 4-history concurrent Mem0 throughput probe on anonymousus3r dual-T4 (dev only, no holdout)."""
import base64
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "code"


def build():
    rows = json.loads((HERE.parent / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text())
    assert len(rows) == 218 and all(r["split"] == "dev" for r in rows)
    chosen = sorted((r for r in rows if not r["abs"]), key=lambda r: r["qid"])[:4]
    assert len(chosen) == 4
    items = [
        {
            "qid": r["qid"],
            "split": r["split"],
            "question": r["question"],
            "date": r["date"],
            "turns": [{k: t[k] for k in ("session", "date", "dia", "speaker", "text")} for t in r["turns"]],
        }
        for r in chosen
    ]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("schema", "timeparse_shim", "systems/base", "systems/thirdparty"):
            p = SRC / f"dmbm/{name}.py"
            z.write(p, p.relative_to(SRC))
        z.writestr("dmbm/__init__.py", "")
        z.writestr("dmbm/systems/__init__.py", "")
        z.writestr("dev4.json", json.dumps(items))
        z.writestr("run_batch.py", RUNNER)

    dest = Path(tempfile.mkdtemp(prefix="market-batch4-"))
    (dest / "worker.py").write_text(
        f"""import base64, io, subprocess, sys, tempfile, zipfile
work = tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
deps = ["mem0ai==2.2.1", "chromadb==1.5.9", "qdrant-client==1.21.0", "tiktoken==0.14.0", "openai==2.54.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], timeout=420, check=True)
subprocess.run([sys.executable, "run_batch.py"], cwd=work, timeout=7200, check=True)
"""
    )
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id="anonymousus3r/dama-market-mem0-batch4",
                title="DAMA Market Mem0 Batch4",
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


RUNNER = """from itertools import groupby
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
BASE = "http://127.0.0.1:8011"


def one(idx):
    from dmbm.schema import Session, Turn
    from dmbm.systems import base, thirdparty

    data = json.loads(Path("dev4.json").read_text())[idx]
    assert data["split"] == "dev"
    base.USAGE.clear()
    sessions = []
    for sid, group in groupby(data["turns"], lambda t: t["session"]):
        g = list(group)
        sessions.append(Session(sid, g[0]["date"], [Turn(t["speaker"], t["text"], t["dia"]) for t in g]))
    obj = thirdparty.Mem0(llm_url=BASE + "/v1", workdir=str(Path.cwd() / f"mem0_{idx}"))
    t0 = time.monotonic()
    try:
        obj.ingest(data["qid"], sessions)
        packet = obj.context(data["qid"], data["question"], data["date"])
        elapsed = time.monotonic() - t0
        rep = dict(
            qid=data["qid"],
            sessions=len(sessions),
            done=obj.done,
            truncated=obj.truncated,
            seconds=round(elapsed, 2),
            usage=dict(base.USAGE),
            tokens=base.ntok(packet),
            nonempty=bool(packet.strip() and packet != base.NOT_FOUND),
        )
        (OUT / f"mem0_{idx}.json").write_text(json.dumps(rep))
    finally:
        obj.close(data["qid"])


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

        t_batch = time.monotonic()
        procs = {}
        try:
            for i in range(4):
                procs[i] = subprocess.Popen(
                    [sys.executable, __file__, str(i)],
                    start_new_session=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            end = time.monotonic() + 4200
            while any(p.poll() is None for p in procs.values()) and time.monotonic() < end:
                time.sleep(5)
            wall = round(time.monotonic() - t_batch, 2)
            statuses = {str(k): p.poll() for k, p in procs.items()}
            (OUT / "summary.json").write_text(json.dumps(dict(wall_seconds=wall, statuses=statuses)))
        finally:
            for p in procs.values():
                stop(p)
    finally:
        stop(server)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(int(sys.argv[1]))
    else:
        main()
"""

if __name__ == "__main__":
    print(build())

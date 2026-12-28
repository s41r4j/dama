"""Build a private development-only dual judge batch from verified P4 answers."""
import base64
import hashlib
import io
import json
import sys
import subprocess
import os
import tempfile
import zipfile
from pathlib import Path

from verify_engram_read import HERE, parse_answer, verify as verify_engram
from verify_memory_read import verify as verify_memory

ROOT = HERE.parents[1]


def collect(include_retry):
    fast = HERE.parent / "dama_fast_2026-12-13"
    data = json.loads((fast / "out_kaggle_stage2/lme_complete.json").read_text())
    assert len(data) == 218 and all(r["split"] == "dev" for r in data)
    by_id = {r["qid"]:r for r in data}
    assert len(by_id) == len(data)
    verify_engram(HERE / "out_engram_read")
    verify_memory(HERE / "out_memory_read")
    sources = [("engram", "engram_read", "01493427"), ("engram", "engram_read", "0a995998"),
               ("mem0", "memory_read", "0a995998"), ("lightmem", "memory_read", "0a995998")]
    if include_retry:
        verify_memory(HERE / "out_memoryos_retry", ("memoryos",))
        sources.append(("memoryos", "memoryos_retry", "0a995998"))
    jobs = []
    for method, folder, qid in sources:
        result = json.loads((HERE / f"out_{folder}/{method}_{qid}.json").read_text())
        if method == "memoryos":
            assert "retries" in result
        row = {k:by_id[qid][k] for k in ("qid","question","type","gold")}
        row.update(bench="lme", answer=parse_answer(result["raw"]), method=method if method != "memoryos" else "memoryos_retry")
        row["digest"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        jobs.append(row)
    return jobs


def preflight(payload):
    """Exercise the assembled imports and judge prompt path without models or checkout paths."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(root)
        smoke = """
import json, sys
from pathlib import Path
root = Path.cwd()
sys.path[:0] = [str(root), str(root / 'code'), *map(str, (root / 'experiments').iterdir())]
import dama_paper_v3b as runner
import dama_model.contract
from judge_worker import strict_client
assert Path(dama_model.contract.__file__).is_relative_to(root)
rows = json.loads(Path('jobs.json').read_text())
def fake(messages, **kwargs):
    return ['yes'] * len(messages), [], []
runner.Bm.judge(strict_client(fake), rows)
assert rows and all(r['qwen_correct'] is True for r in rows)
"""
        subprocess.run([sys.executable, "-I", "-c", smoke], cwd=root, check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"), timeout=90)


def stage(jobs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for prefix in ("v0", "v1", "v2", "v2b", "v2c", "v3b"):
            folder, = HERE.parent.glob(prefix + "_*")
            for f in folder.glob("*.py"):
                z.write(f, f.relative_to(ROOT))
        for pkg in ("dama_agent", "dama_train", "dama_model"):
            for f in (ROOT/"code"/pkg).rglob("*.py"):
                z.write(f, f.relative_to(ROOT))
        z.writestr("jobs.json", json.dumps(jobs))
        z.write(HERE/"judge_worker.py", "judge_worker.py")
    preflight(buf.getvalue())
    worker = """import base64, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
work = Path(tempfile.mkdtemp())
with zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))) as z:
    z.extractall(work)
paths = [work / 'code', *(work / 'experiments').iterdir()]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), HF_HUB_DISABLE_XET='1')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken', 'sentence_transformers'], check=True)
subprocess.run([sys.executable, '-u', str(work / 'judge_worker.py')], env=env, check=True)
""" % base64.b64encode(buf.getvalue()).decode()
    compile(worker, "worker.py", "exec")
    dest = Path(tempfile.mkdtemp(prefix="market-judges-"))
    (dest/"worker.py").write_text(worker)
    meta = dict(id="s41r4j/dama-market-dev-judges", title="DAMA Market Dev Judges",
                code_file="worker.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=True, enable_tpu=False, machine_shape="NvidiaTeslaT4", enable_internet=True,
                dataset_sources=[], kernel_sources=[], competition_sources=[])
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))
    print(dest)


def check(jobs, labels):
    assert len(labels) == len(jobs)
    for row, label in zip(jobs, labels, strict=True):
        assert row["digest"] == label["digest"]
        pair = [label[k] for k in ("qwen", "llama")]
        assert all(type(value) is int and value in (0,1) for value in pair)
        print(row["method"], row["qid"], pair, sum(pair)/2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["stage","verify"])
    parser.add_argument("--include-retry", action="store_true")
    args = parser.parse_args()
    jobs = collect(args.include_retry)
    if args.action == "stage":
        stage(jobs)
    else:
        check(jobs, json.loads((HERE/"out_dev_judges/labels.json").read_text()))

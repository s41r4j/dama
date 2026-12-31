"""Stage and verify official 272-question dual-judge evaluation for any sealed Goal 2 method (mem0, engram, lightmem).

Usage:
  python judge_sealed.py stage mem0 s41r4j        # preflight-checks & stages 272-row dual-judge Kaggle job
  python judge_sealed.py verify mem0              # merges out_judge_mem0/labels.json -> out/mem0.jsonl & runs audit.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEALED_REF = HERE.parent / "dama_sealed_2026-12-03/out_sealed_lme/sealed_lme_holdout_ua1500.jsonl"


def load_ref() -> dict[str, dict]:
    rows = [json.loads(line) for line in SEALED_REF.open()]
    by_id = {r["qid"]: r for r in rows}
    ids = sorted(by_id)
    assert len(ids) == 272 and hashlib.sha256(" ".join(ids).encode()).hexdigest()[:16] == "c85adf4db1a7fb8e"
    return by_id


def collect_method(method: str) -> tuple[dict[str, dict], list[dict]]:
    ref = load_ref()
    found: dict[str, dict] = {}
    for d in sorted(HERE.glob(f"out_{method}_s*")):
        res_dir = d / "results"
        if not res_dir.exists():
            continue
        for p in sorted(res_dir.glob("*.json")):
            r = json.loads(p.read_text())
            if r.get("done") == r.get("sessions") and not r.get("truncated") and 0 <= int(r["input_tokens"]) <= 1500 and (r.get("raw") or "").strip():
                qid = r["qid"]
                if qid in found:
                    raise ValueError(f"{method} duplicate qid {qid} in {d.name}")
                found[qid] = r
    missing = sorted(set(ref) - set(found))
    assert not missing, f"{method} incomplete: {len(found)}/272 done, missing {len(missing)} (e.g. {missing[:5]})"
    jobs = []
    for qid in sorted(ref):
        meta = ref[qid]
        rec = found[qid]
        row = {
            "qid": qid,
            "bench": "lme",
            "method": method,
            "question": meta["question"],
            "type": meta["type"],
            "gold": meta["gold"],
            "answer": rec["parsed"],
        }
        row["digest"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        jobs.append(row)
    return found, jobs


SEALED_WORKER = r"""import json, re
from pathlib import Path


def strict_client(client):
    def call(messages, **kwargs):
        response = client(messages, **kwargs)
        outputs = response[0]
        if len(outputs) != len(messages) or any(not re.fullmatch(r"(?i)\s*(yes|no)[.!]?\s*", o or "") for o in outputs):
            raise ValueError("Missing or ambiguous judge verdict")
        return response
    return call


def main():
    import torch
    import dama_paper_v3b as runner

    rows = json.loads(Path(__file__).with_name("jobs.json").read_text())
    assert torch.cuda.device_count() == 2 and len(rows) == 272
    assert all(r["bench"] == "lme" for r in rows)
    if not runner.Bm.install_vllm(runner.VLLM):
        raise RuntimeError("vLLM setup failed")
    labels = [dict(qid=r["qid"], digest=r["digest"]) for r in rows]
    for name, model in (("qwen", runner.JUDGE_ID), ("llama", "unsloth/Llama-3.1-8B-Instruct")):
        server = runner.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=48)
        try:
            if not server.start():
                raise RuntimeError(f"Judge startup failed: {name}")
            client = runner.Cli(model, 8016, conc=48)
            runner.Bm.judge(strict_client(client), rows)
            assert not client.failed
            for r, label in zip(rows, labels, strict=True):
                label[name] = int(r.pop("qwen_correct"))
        finally:
            server.stop(drop_weights=True)
    Path("/kaggle/working/labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()
"""


def preflight(payload: bytes):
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
rows = json.loads(Path('jobs.json').read_text())[:4]
def fake(messages, **kwargs):
    return ['yes'] * len(messages), [], []
runner.Bm.judge(strict_client(fake), rows)
assert len(rows) == 4 and all(r['qwen_correct'] is True for r in rows)
"""
        subprocess.run([sys.executable, "-I", "-c", smoke], cwd=root, check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"), timeout=90)


def stage(method: str, account: str) -> Path:
    assert account in ("s41r4j", "anonymousus3r")
    _, jobs = collect_method(method)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for prefix in ("v0", "v1", "v2", "v2b", "v2c", "v3b"):
            folder, = HERE.parent.glob(prefix + "_*")
            for f in folder.glob("*.py"):
                z.write(f, f.relative_to(ROOT))
        for pkg in ("dama_agent", "dama_train", "dama_model"):
            for f in (ROOT / "code" / pkg).rglob("*.py"):
                z.write(f, f.relative_to(ROOT))
        z.writestr("jobs.json", json.dumps(jobs))
        z.writestr("judge_worker.py", SEALED_WORKER)
    preflight(buf.getvalue())
    worker = f"""import base64, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
work = Path(tempfile.mkdtemp())
with zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))) as z:
    z.extractall(work)
paths = [work / 'code', *(work / 'experiments').iterdir()]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), HF_HUB_DISABLE_XET='1')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken', 'sentence_transformers'], check=True)
subprocess.run([sys.executable, '-u', str(work / 'judge_worker.py')], env=env, check=True)
"""
    compile(worker, "worker.py", "exec")
    dest = Path(tempfile.mkdtemp(prefix=f"sealed-judge-{method}-"))
    (dest / "worker.py").write_text(worker)
    (dest / "kernel-metadata.json").write_text(
        json.dumps(
            dict(
                id=f"{account}/dama-market-judge-{method}",
                title=f"DAMA Market Judge {method.title()}",
                code_file="worker.py",
                language="python",
                kernel_type="script",
                is_private=True,
                enable_gpu=True,
                enable_tpu=False,
                machine_shape="NvidiaTeslaT4",
                enable_internet=True,
                dataset_sources=[],
                kernel_sources=[],
                competition_sources=[],
            )
        )
    )
    return dest


def verify(method: str):
    ref = load_ref()
    found, jobs = collect_method(method)
    labels = json.loads((HERE / f"out_judge_{method}/labels.json").read_text())
    assert len(labels) == len(jobs) == 272
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{method}.jsonl"
    with out_path.open("w") as f:
        for job, lab in zip(jobs, labels, strict=True):
            assert job["qid"] == lab["qid"] and job["digest"] == lab["digest"]
            q_lbl, l_lbl = bool(lab["qwen"]), bool(lab["llama"])
            assert lab["qwen"] in (0, 1) and lab["llama"] in (0, 1)
            meta = ref[job["qid"]]
            rec = found[job["qid"]]
            row = {
                "qid": job["qid"],
                "method": method,
                "bench": "lme",
                "question": meta["question"],
                "gold": meta["gold"],
                "type": meta["type"],
                "abs": meta["abs"],
                "input_tokens": int(rec["input_tokens"]),
                "native_tokens": int(rec.get("native_tokens", rec["input_tokens"])),
                "retries": rec.get("retries", {}),
                "raw": rec["raw"],
                "parsed": rec["parsed"],
                "qwen_label": q_lbl,
                "llama_label": l_lbl,
                "correct_mean": (int(q_lbl) + int(l_lbl)) / 2.0,
            }
            f.write(json.dumps(row) + "\n")
    sys.path.insert(0, str(HERE))
    import audit
    print(json.dumps(audit.audit(), indent=2))


if __name__ == "__main__":
    cmd, method = sys.argv[1], sys.argv[2]
    if cmd == "stage":
        acct = sys.argv[3] if len(sys.argv) > 3 else "s41r4j"
        print(stage(method, acct))
    elif cmd == "verify":
        verify(method)
    else:
        raise SystemExit("Usage: python judge_sealed.py stage|verify <method> [account]")

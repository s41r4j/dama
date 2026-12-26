"""Stage private Kaggle dual-T4 job for DAMA v2 residual FastNet training (res_base vs res_budget)."""
import base64
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAST = HERE.parent / "dama_fast_2026-12-13"
DATA_SHA = "45c158311c2aa9146079a550bd3687d7eb8794d3f2b9247f7a51e50fc9ad5e3d"

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT / "code/dama_model").glob("*.py"):
        z.write(f, f"code/dama_model/{f.name}")
    for f in ("fastlib.py", "build_rows.py"):
        z.write(FAST / f, f"experiments/fast/{f}")
    z.write(HERE / "train_residual.py", "train_residual.py")

code_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

worker = f"""import base64, hashlib, io, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

DATA_SHA = {DATA_SHA!r}
CODE_B64 = {code_b64!r}
WORK = Path("/kaggle/temp/residual_train")
CACHE = Path("/kaggle/temp/residual_cache")
OUT = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

source, = Path("/kaggle/input").rglob("support.bin")
bundle, = Path("/kaggle/input").rglob("bundle.bin")
with source.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == DATA_SHA

with zipfile.ZipFile(bundle) as z:
    for name in z.namelist():
        if name.startswith(("shared/", "B/")):
            z.extract(name, WORK)
with zipfile.ZipFile(source) as z:
    z.extractall(WORK)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))) as z:
    z.extractall(WORK)

shutil.copytree(WORK / "shared", WORK / "B/colbert", dirs_exist_ok=True)
st = WORK / "B/colbert/bert/model.safetensors"
if not st.exists():
    st.symlink_to(bundle.parent / "model.safetensors")

for name in ("m1.pkl", "lme_dev.pkl"):
    matches = sorted(Path("/kaggle/input").rglob(name))
    assert matches, f"Missing {{name}} in /kaggle/input"
    (CACHE / name).symlink_to(matches[0])

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken", "sentence_transformers"], check=True, timeout=360)
gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
assert len(gpus) == 2 and all("T4" in g for g in gpus), gpus

env = dict(
    os.environ,
    PYTHONPATH=os.pathsep.join([str(WORK / "code"), str(WORK / "experiments/fast"), str(WORK)]),
    DAMA_V2_WORK=str(WORK),
    DAMA_FAST_CACHE=str(CACHE),
    DAMA_V2_OUT=str(OUT),
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_DISABLE_XET="1",
    PYTHONHASHSEED="13",
)

def run_pair(cmds, timeout_s):
    start = time.monotonic()
    procs = []
    try:
        for gpu_id, args in enumerate(cmds):
            procs.append(subprocess.Popen(
                [sys.executable, "-u", str(WORK / "train_residual.py"), *args],
                cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu_id)),
            ))
        while any(p.poll() is None for p in procs):
            if time.monotonic() - start > timeout_s or any(p.poll() not in (0, None) for p in procs):
                raise RuntimeError(f"Worker failure or timeout for {{cmds}}")
            time.sleep(5)
        assert all(p.returncode == 0 for p in procs)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
    print("DONE PAIR", cmds, round(time.monotonic() - start, 1), "s", flush=True)

# 1. Parallel 2-GPU M6 exchange-pool extraction (~11 min)
run_pair([["extract_m6", "0"], ["extract_m6", "1"]], 3600)

# 2. Precompute frozen Arm B hidden states + 24 residual features (~30s on GPU 0)
subprocess.run(
    [sys.executable, "-u", str(WORK / "train_residual.py"), "precompute"],
    cwd=WORK, env=dict(env, CUDA_VISIBLE_DEVICES="0"), check=True, timeout=1800,
)

# 3. Parallel 2-GPU training: res_base (GPU 0) vs res_budget (GPU 1) (~3 min)
run_pair([["train", "res_base"], ["train", "res_budget"]], 2400)
"""

compile(worker, "worker.py", "exec")
dest = Path(tempfile.mkdtemp(prefix="dama-v2-residual-"))
(dest / "worker.py").write_text(worker)
(dest / "kernel-metadata.json").write_text(json.dumps({
    "id": "anonymousus3r/dama-v2-residual-train",
    "title": "DAMA V2 Residual Train",
    "code_file": "worker.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [
        "anonymousus3r/dama-stage1b-beam-inputs",
        "anonymousus3r/dama-v2-support-data",
    ],
    "kernel_sources": [
        "anonymousus3r/dama-v2-train",
        "anonymousus3r/dama-stage-2-dev-index",
    ],
    "competition_sources": [],
}))
print(dest)

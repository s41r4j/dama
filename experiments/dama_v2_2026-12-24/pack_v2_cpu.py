"""Stage private Kaggle CPU evaluation jobs for DAMA v2 Step 1 (provenance) and Step 2 (exchange)."""
import base64
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

mode = sys.argv[1] if len(sys.argv) > 1 else "provenance"
assert mode in ("provenance", "exchange", "calib", "step5", "step7", "step8", "step9", "linkaudit", "step10", "step10pack", "step11", "step11confirm", "step11j0", "unified"), f"Unknown CPU mode {mode!r}"

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT / "code/dama_model").glob("*.py"):
        z.write(f, f"code/dama_model/{f.name}")
    if mode == "step10":
        z.write(HERE / "step10.py", "step10.py")
    if mode in ("step11", "step11confirm", "step11j0"):
        z.write(HERE / f"{mode}.py", f"{mode}.py")
    if mode == "linkaudit":
        z.write(HERE / "link_audit.py", "link_audit.py")
    if mode == "step9":
        z.write(HERE / "train_links.py", "train_links.py")
    z.write(HERE / "v2_cpu_eval.py", "v2_cpu_eval.py")

code_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

worker = f"""import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

MODE = {mode!r}
CODE_B64 = {code_b64!r}
OUT = Path("/kaggle/working")

def main():
    bundle, = Path("/kaggle/input").rglob("bundle.bin")
    manifest, = Path("/kaggle/input").rglob("dev_index_manifest.json")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tiktoken", "sentence_transformers", "onnx", "onnxruntime"],
        check=True,
    )
    work = Path("/kaggle/temp/v2_cpu")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(work)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))) as z:
        z.extractall(work)
    shutil.copytree(work / "shared", work / "B/colbert", dirs_exist_ok=True)
    safetensors = work / "B/colbert/bert/model.safetensors"
    if not safetensors.exists():
        safetensors.symlink_to(bundle.parent / "model.safetensors")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (
            work / "code",
            work / "experiments/dama_fast_2026-12-13",
            work,
        ))),
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        BLIS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    cmd = [
        sys.executable, "-c",
        "from pathlib import Path; import sys, v2_cpu_eval; "
        "v2_cpu_eval.run_eval(sys.argv[1], *map(Path, sys.argv[2:]))",
        MODE, str(work), str(bundle.parent), str(manifest.parent), str(OUT),
    ]
    subprocess.run(cmd, env=env, check=True)

if __name__ == "__main__":
    main()
"""

compile(worker, "worker.py", "exec")
dest = Path(tempfile.mkdtemp(prefix=f"dama-v2-{mode}-"))
(dest / "worker.py").write_text(worker)
slug = f"anonymousus3r/dama-v2-{mode}-cpu"
title = f"DAMA V2 {mode.title()} CPU"
(dest / "kernel-metadata.json").write_text(json.dumps({
    "id": slug,
    "title": title,
    "code_file": "worker.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": ["anonymousus3r/dama-stage1b-beam-inputs",
                        *(["anonymousus3r/dama-v2-support-data"] if mode == "step9" else [])],
    "kernel_sources": [
        *(["anonymousus3r/dama-v2-step9-cpu"] if mode == "linkaudit" else []),
        "anonymousus3r/dama-stage-2-dev-index",
        "anonymousus3r/dama-stage-2-index-profile",
        *(["anonymousus3r/dama-v2-residual-train"] if mode in ("step5", "step7") else []),
    ],
    "competition_sources": [],
}))
print(dest)

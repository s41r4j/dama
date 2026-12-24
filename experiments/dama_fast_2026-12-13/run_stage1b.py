"""Run the Stage 1B training arms on Colab using the saved Stage 1A control."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("DAMA_STAGE1B_ROOT", "/content/DAMA"))
OUT = Path(os.environ.get("DAMA_STAGE1B_OUT", "/content/out_stage1b"))
HERE = ROOT / "experiments/dama_fast_2026-12-13"
ARMS = {"B": ("bge", 2), "C": ("unified", 1), "D": ("unified", 2)}
SOURCE_SHA = "23956a10cbf267993840294a273250c63f1588b4d629f770688a934e31dfa3b9"


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def prepare():
    OUT.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    inputs = OUT / "inputs.tar.gz"
    with inputs.open("wb") as dst:
        for part in ("aa", "ab"):
            with Path(f"/content/input-part-{part}").open("rb") as src:
                shutil.copyfileobj(src, dst)
    with tarfile.open(inputs) as tf:
        tf.extractall(ROOT, filter="data")
    archive = OUT / "stage1a_colbert_ft.tar.gz"
    parts = sorted(Path("/content").glob("stage1a_colbert_ft.tar.gz.part[0-9][0-9]"))
    if len(parts) != 14:
        raise RuntimeError(f"Expected 14 checkpoint chunks, found {len(parts)}")
    with archive.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SOURCE_SHA:
            raise RuntimeError("Stage 1A checkpoint archive checksum mismatch")
    control = OUT / "A"
    control.mkdir(exist_ok=True)
    for source in (archive, HERE / "out_colab_stage1a/stage1a_rows_train.tar.gz"):
        with tarfile.open(source) as tf:
            tf.extractall(control, filter="data")
    bundle = control / "cache/fastnet_ft_distill/colbert"
    shutil.copytree(control / "colbert_ft", bundle, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("colbert.json"), copy_function=os.link)
    backups = {
        "B": ("B.tar.gz", "0599d72a4882f21f66a0ada7f9ad3a290cb9aa2ad22a8f6b695497459d8e465e"),
        "C": ("C_eval.tar.gz", "ae7757ba9be7e24d2dd28ee09e065db0f35c2c441afe55a0965c216b7c6ed17b"),
    }
    for name, (filename, digest) in backups.items():
        completed = Path("/content") / filename
        if not completed.exists():
            continue
        with completed.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Saved Arm {name} archive checksum mismatch")
        with tarfile.open(completed) as tf:
            tf.extractall(OUT, filter="data")
        bundle = OUT / name / "cache/fastnet_ft_distill/colbert"
        shutil.copytree(control / "colbert_ft", bundle, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("colbert.json"), copy_function=os.link)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ijson", "rank-bm25"], check=True)


def train_arm(name, retrieval, pool_factor, deadline):
    arm = OUT / name
    arm.mkdir(exist_ok=True)
    control = OUT / "A"
    checkpoint = arm / "colbert_ft"
    if not checkpoint.exists():
        checkpoint.symlink_to(control / "colbert_ft", target_is_directory=True)
    manifest = arm / "manifest.json"
    if not manifest.exists():
        shutil.copy2(control / "manifest_phase1.json", manifest)
    config = dict(stages=["rows", "train"], retrieval=retrieval, pool_factor=pool_factor,
                  device=os.environ.get("DAMA_STAGE1B_DEVICE", "cuda"), expect_teacher_q=31532)
    env = dict(os.environ, DAMA_FT_OUT=str(arm), DAMA_FAST_CACHE=str(arm / "cache"),
               DAMA_TEACHER=str(HERE / "out_teacher/teacher_*of*.jsonl"),
               DAMA_FT_CONFIG=json.dumps(config), PYTHONUNBUFFERED="1")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Stage 1B training window expired")
    subprocess.run([sys.executable, str(HERE / "ft_colbert.py")], cwd=ROOT, env=env,
                   check=True, timeout=remaining)
    result = json.loads(manifest.read_text())
    if not result["completed"] or result["steps"] != 3735:
        raise RuntimeError(f"Invalid manifest for arm {name}")
    if (result["retrieval"], result["pool_factor"]) != (retrieval, pool_factor):
        raise RuntimeError(f"Retrieval configuration mismatch for arm {name}")
    val = json.loads((arm / "results_ft.json").read_text())
    for bench, count in (("lme_dev", 218), ("m6", 19359), ("m1", 12173)):
        if val["settings"][f"rows_{bench}"]["rows"] != count:
            raise RuntimeError(f"Row count mismatch for {name}/{bench}")

    cache = arm / "cache"
    temp = OUT / f"{name}.part"
    with tarfile.open(temp, "w:gz") as tf:
        for rel in ("manifest.json", "results_ft.json", "run.log", "cache/lme_dev.pkl",
                    "cache/fastnet_ft_distill/fastnet.pt", "cache/fastnet_ft_distill/fastnet.json",
                    "cache/fastnet_ft_distill/colbert/colbert.json"):
            tf.add(arm / rel, arcname=f"{name}/{rel}")
    temp.replace(OUT / f"{name}.tar.gz")
    for bench in ("m1", "m6"):
        (cache / f"{bench}.pkl").unlink()


def worker():
    minutes = float(os.environ.get("DAMA_STAGE1B_TRAIN_MINUTES", "145"))
    deadline = time.monotonic() + 60 * minutes
    selected = os.environ.get("DAMA_STAGE1B_ARMS", "".join(ARMS))
    if not selected or set(selected) - ARMS.keys():
        raise ValueError(f"Unknown Stage 1B arms: {selected!r}")
    for name, (retrieval, pool_factor) in ARMS.items():
        if name not in selected or (OUT / f"{name}.tar.gz").exists():
            continue
        write_json(OUT / "status.json", {"state": "training", "arm": name})
        try:
            train_arm(name, retrieval, pool_factor, deadline)
        except Exception as exc:
            write_json(OUT / "status.json", {"state": "failed", "arm": name, "error": str(exc)})
            raise
    write_json(OUT / "status.json", {"state": "trained"})


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    worker()

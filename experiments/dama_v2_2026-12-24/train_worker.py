"""Kaggle private training launcher. Two T4s. Never extract BEAM data."""
import base64
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

work=Path("/kaggle/temp/support")
cache=Path("/kaggle/working/cache")
work.mkdir(parents=True)
cache.mkdir()
source,=Path("/kaggle/input").rglob("support.bin")
bundle,=Path("/kaggle/input").rglob("bundle.bin")
with source.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==DATA_SHA
with zipfile.ZipFile(bundle) as z:
    for name in z.namelist():
        if name.startswith(("shared/","B/colbert/")):
            z.extract(name,work)
with zipfile.ZipFile(source) as z:
    z.extractall(work)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))) as z:
    z.extractall(work)
shutil.copytree(work/"shared",work/"B/colbert",dirs_exist_ok=True)
(work/"B/colbert/bert/model.safetensors").symlink_to(bundle.parent/"model.safetensors")
shutil.move(work/"lme_dev.pkl",cache/"lme_dev.pkl")
subprocess.run([sys.executable,"-m","pip","install","-q","tiktoken","sentence_transformers"],check=True,timeout=360)
gpus=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
assert len(gpus)==2 and all("T4" in gpu for gpu in gpus)
env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(work/"code"),str(work/"experiments/fast")]),
         DAMA_FAST_CACHE=str(cache),TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
         HF_HUB_DISABLE_XET="1",PYTHONHASHSEED="13")
for pair,timeout in [(("m6","m1"),9600),(("control","support"),2700)]:
    start=time.monotonic()
    jobs=[]
    try:
        for i,name in enumerate(pair):
            jobs.append(subprocess.Popen([sys.executable,"-u","train_support.py",name],cwd=work,
                        env=dict(env,CUDA_VISIBLE_DEVICES=str(i))))
        while any(p.poll() is None for p in jobs):
            if time.monotonic()-start>timeout or any(p.poll() not in (0,None) for p in jobs):
                raise RuntimeError(f"check {pair} workers")
            time.sleep(5)
        assert all(p.returncode==0 for p in jobs)
    finally:
        for p in jobs:
            if p.poll() is None:
                p.kill()
            p.wait()
    print("finished",pair,time.monotonic()-start,flush=True)

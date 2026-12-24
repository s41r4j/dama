"""One dev-only private job after the alternate G2 queue finishes. Never retry a push."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import time

FAST=Path(__file__).resolve().parent
sys.path.insert(0,str(FAST/"k_stage2_gpu"))
from matched_reader import fingerprint

FOLDER=FAST/"k_compact_reader_23"
OUT=FAST/"out_compact_reader_23"
G2=FAST.parent/"dama_fullctx_2026-12-12"
CLI=FAST.parents[1]/".venv/bin/kaggle"
OWNER="anonymousus3r"
SLUG=OWNER+"/dama-compact-reader"


def log(*args):
    print(time.strftime("%F %T %Z"), *args, flush=True)


def call(*args):
    for attempt in range(3):
        try:
            result=subprocess.run([CLI,*args],capture_output=True,text=True,timeout=240)
            if result.returncode==0:
                return result.stdout
        except subprocess.TimeoutExpired:
            pass
        if "push" in args:
            break
        time.sleep(30)
    raise RuntimeError("Kaggle request failed: "+args[0])


def digest():
    return hashlib.sha256(b"".join((FOLDER/p).read_bytes() for p in
        ("kernel-metadata.json","run_stage2.py","compact_keys.json"))).digest()


def main():
    meta=json.loads((FOLDER/"kernel-metadata.json").read_text())
    assert meta["id"]==SLUG and meta["is_private"] is True and meta["machine_shape"]=="NvidiaTeslaT4"
    assert all(s.startswith(OWNER+"/") for s in meta["kernel_sources"]+meta["dataset_sources"])
    expected=set(json.loads((FOLDER/"compact_keys.json").read_text()))
    assert len(expected)==415 and not OUT.exists()
    initial=digest()
    log("Waiting for alternate G2 completion")
    for _ in range(288):
        if (G2/"out_g2_6p1").is_dir() and OWNER+" finished" in (G2/"interleave_22.log").read_text():
            break
        time.sleep(300)
    else:
        raise TimeoutError("G2 still pending after 24 hours")
    os.environ["KAGGLE_API_TOKEN"]=(Path.home()/".kaggle_alt/access_token").read_text().strip()
    names={l.split()[0] for l in call("kernels","list","--mine","--page-size","70","--sort-by","dateRun").splitlines()
           if l.startswith(OWNER+"/")}
    assert OWNER+"/dama-fullctx-g2-6p1" in names and SLUG not in names
    for name in meta["kernel_sources"]+[OWNER+"/dama-fullctx-g2-6p1"]:
        assert "KernelWorkerStatus.COMPLETE" in call("kernels","status",name)
    assert "bundle.bin" in call("datasets","files",meta["dataset_sources"][0])
    left=float(re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h",call("quota"),re.M)[1])
    log("GPU hours remaining",left)
    assert left>=4 and initial==digest() and not OUT.exists()
    result=call("kernels","push","-p",str(FOLDER))
    assert "successfully" in result
    log("Submitted",SLUG)
    last=None
    for _ in range(180):
        time.sleep(300)
        state=re.search(r"KernelWorkerStatus\.(\w+)",call("kernels","status",SLUG))[1]
        if state!=last:
            log(state)
            last=state
        if state=="COMPLETE":
            break
        assert state in ("QUEUED","RUNNING","PENDING")
    else:
        raise TimeoutError("Check submitted job")
    OUT.mkdir()
    call("kernels","output",SLUG,"-p",str(OUT),"--file-pattern",r"^(compact_.*_complete\.json|dama-compact-reader\.log)$")
    for b in ("beam","lme","locomo"):
        for row in json.loads((OUT/f"compact_{b}_complete.json").read_text()):
            expected.remove(fingerprint(b,row))
            assert row["score"]==(row["qwen_label"]+row["llama_label"])/2
    assert not expected
    log("415 validated judgments")
    log(next(l for l in call("quota").splitlines() if l.startswith("GPU")))


if __name__=="__main__":
    main()

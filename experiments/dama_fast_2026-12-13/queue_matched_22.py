"""One private dev reader job after the alternate account validates the first G2 shard."""
import hashlib, json, os, re, sys, time
from pathlib import Path
FAST=Path(__file__).resolve().parent
sys.path.insert(0,str(FAST.parent/"dama_fullctx_2026-12-12"))
from queue_dec22 import command, log, PLAN, validate, checked_rows
from analyze_g2 import HERE
sys.path.insert(0,str(FAST/"k_stage2_gpu"))
from matched_reader import fingerprint

owner="anonymousus3r"
os.environ["KAGGLE_API_TOKEN"]=(Path.home()/".kaggle_alt/access_token").read_text().strip()
folder=FAST/"k_matched_reader_22"
out=FAST/"out_matched_reader_22"
slug=owner+"/dama-matched-reader"
def digest():
    return hashlib.sha256(b"".join((folder/f).read_bytes() for f in ("pending.json","kernel-metadata.json","run_stage2.py"))).digest()

def ready():
    for key,part in PLAN[owner][:1]:
        dest=HERE/("out_g2_"+key)
        if not dest.exists():
            return False
        assert set(checked_rows(dest.glob("fullctx_holdout_*_full.jsonl")))==validate(owner,key,part)[2]
    return True

def main():
    meta=json.loads((folder/"kernel-metadata.json").read_text())
    assert meta["id"]==slug and meta["is_private"] is True
    expected={h for b,q,p,h in json.loads((folder/"pending.json").read_text())}
    assert len(expected)==37 and not out.exists()
    initial=digest()
    log("Waiting for validated G2 shard 0 part 1/2")
    for _ in range(400):
        if ready():
            break
        time.sleep(300)
    else:
        raise TimeoutError("G2 pending")
    names={l.split()[0] for l in command("kernels","list","--mine","--page-size","70","--sort-by","dateRun").splitlines() if l.startswith(owner+"/")}
    assert names and slug not in names and not out.exists() and digest()==initial
    left=float(re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h",command("quota"),re.M)[1])
    assert left>=16
    log("Preflight remaining GPU hours",left)
    assert "successfully" in command("kernels","push","-p",str(folder))
    log("Reader submitted",slug)
    for _ in range(180):
        time.sleep(120)
        state=re.search(r"KernelWorkerStatus\.(\w+)",command("kernels","status",slug))[1]
        if state=="COMPLETE":
            break
        assert state in ("QUEUED","RUNNING","PENDING"),state
    else:
        raise TimeoutError("Reader pending")
    out.mkdir()
    command("kernels","output",slug,"-p",str(out),"--file-pattern",r"^(matched_.*_complete\.json|dama-matched-reader\.log)$")
    for b in ("beam","lme"):
        for row in json.loads((out/f"matched_{b}_complete.json").read_text()):
            expected.remove(fingerprint(b,row))
            assert row["score"]==(row["qwen_label"]+row["llama_label"])/2
    assert not expected
    log("Validated all 37 inputs and judgments")
    log(next(l for l in command("quota").splitlines() if l.startswith("GPU")))
if __name__=="__main__":
    main()

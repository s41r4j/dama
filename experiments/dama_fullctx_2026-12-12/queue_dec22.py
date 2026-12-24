"""Resume only the six registered G2 jobs. Never delete or resubmit a kernel."""
import hashlib, json, os, re, subprocess, sys, time, tempfile
from pathlib import Path
from analyze_g2 import DAMA, checked_rows

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
CLI = ROOT.parents[1]/".venv/bin/kaggle"
PLAN = {"s41r4j": [("4",""), ("3r","1,2,3/4"), ("6p0","0/2")],
        "anonymousus3r": [("0p1","1/2"), ("5",""), ("6p1","1/2")]}
ids = sorted(checked_rows([DAMA]))
assert len(ids)==272

def log(*args):
    print(time.strftime("%F %T %Z"), *args, flush=True)

def command(*args):
    for retry in range(4):
        try:
            res = subprocess.run([CLI,*args],capture_output=True,text=True,timeout=180)
            if res.returncode == 0:
                return res.stdout
        except subprocess.TimeoutExpired:
            pass
        if "push" in args:
            break
        time.sleep(30)
    raise RuntimeError("Kaggle command failed: "+args[0]+" "+args[1])

def validate(owner, key, part):
    folder = Path("k_g2_"+key)
    meta = json.loads((folder/"kernel-metadata.json").read_text())
    slug = owner+"/dama-fullctx-g2-"+key
    assert meta["id"]==slug and meta["is_private"]=="true"
    assert meta["dataset_sources"]==["s41r4j/dama-code"] and meta["code_file"]=="dama_fullctx_lme.py"
    script = (folder/meta["code_file"]).read_text()
    assert hashlib.sha1(re.sub(r"^_OVR.*\n","",script,flags=re.M).encode()).hexdigest()=="2eee296f1e0756efe6e4db7ccfd13a77fe56056d"
    cfg = json.loads(next(l for l in script.splitlines() if l.startswith("_OVR")).split("'''")[1])
    assert cfg == dict(split="holdout", prereg="G2", shard=key[0]+"/7", conc=1,
                       limit_h=11.5, reader_by_h=10.6, **({"part":part} if part else {}))
    qs = ids[int(key[0])::7]
    if part:
        a,b = part.split("/")
        qs = [q for k in a.split(",") for q in qs[int(k)::int(b)]]
    return folder, slug, set(qs)

def run(owner, *, first_only=False):
    profile={"s41r4j":".kaggle", "anonymousus3r":".kaggle_alt"}[owner]
    os.environ["KAGGLE_API_TOKEN"]=(Path.home()/profile/"access_token").read_text().strip()
    jobs=PLAN[owner][:1] if first_only else PLAN[owner]
    for index,(key,part) in enumerate(jobs):
        folder,slug,qs = validate(owner,key,part)
        dest=Path("out_g2_"+key)
        if dest.exists():
            assert set(checked_rows(dest.glob("fullctx_holdout_*_full.jsonl")))==qs
            continue
        listing=command("kernels","list","--mine","--page-size","70","--sort-by","dateRun")
        names={line.split()[0] for line in listing.splitlines() if line.startswith(owner+"/")}
        assert names
        if slug not in names:
            assert index>0
            assert not qs.intersection(checked_rows(ROOT.glob("out_g2_*/fullctx_holdout_*_full.jsonl")))
            quota=command("quota")
            left=float(re.search(r"^GPU\s+[\d.]+h\s+([\d.]+)h",quota,re.M)[1])
            log(slug,"remaining h",left)
            assert left>=11.5
            assert "successfully" in command("kernels","push","-p",str(folder))
            log(slug,"submitted")
            time.sleep(45)
        previous=None
        for _ in range(200):
            state=command("kernels","status",slug)
            state=re.search(r"KernelWorkerStatus\.(\w+)",state)[1]
            if previous!=state:
                log(slug,state)
                previous=state
            if state=="COMPLETE":
                break
            assert state in ("QUEUED","RUNNING","PENDING")
            time.sleep(300)
        else:
            raise TimeoutError(slug)
        tmp=Path(tempfile.mkdtemp(prefix=".partial_"+key+"_",dir=ROOT))
        command("kernels","output",slug,"-p",str(tmp),"--file-pattern",r"^(fullctx_holdout_.*_full\.jsonl|results_fullctx_.*\.json|run\.log)$")
        rows,=tmp.glob("fullctx_holdout_*_full.jsonl")
        assert len(rows.read_text().splitlines())==len(qs) and set(checked_rows([rows]))==qs
        tmp.rename(dest)
        log(slug,"validated",len(qs),"pairs")
    log(owner,"first shard validated" if first_only else "finished")

if __name__=="__main__":
    if sys.argv[1]=="check":
        done=checked_rows(ROOT.glob("out_g2_*/fullctx_holdout_*_full.jsonl"))
        all_ids=list(done)
        for owner,jobs in PLAN.items():
            for key,part in jobs:
                qs=validate(owner,key,part)[2]
                print(owner,key,len(qs))
                all_ids.extend(qs)
        assert sorted(all_ids)==ids
    else:
        run(sys.argv[1])

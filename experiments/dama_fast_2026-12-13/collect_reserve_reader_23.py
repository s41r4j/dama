"""Collect the existing private reader run only. Never submit a job."""
from pathlib import Path
import os, re, subprocess, sys, time, json

root=Path(__file__).resolve().parent
slug="anonymousus3r/dama-reserve-reader"
out=root/"out_reserve_reader_23"

def kaggle(*args):
    env=dict(os.environ,KAGGLE_API_TOKEN=(Path.home()/".kaggle_alt/access_token").read_text().strip())
    return subprocess.check_output([root.parents[1]/".venv/bin/kaggle","kernels",*args],env=env,text=True,timeout=90)

def collect():
    if not all((out/f"reserve_{b}_complete.json").exists() for b in ("lme","locomo","beam")):
        for _ in range(120):
            try:
                state=re.search(r"KernelWorkerStatus\.(\w+)",kaggle("status",slug))[1]
            except (subprocess.SubprocessError,TypeError):
                time.sleep(60)
                continue
            if state=="COMPLETE":
                break
            if state not in ("QUEUED","RUNNING","PENDING"):
                raise RuntimeError(state)
            time.sleep(60)
        else:
            raise TimeoutError(slug)
        out.mkdir(exist_ok=True)
        kaggle("output",slug,"-p",str(out),"--file-pattern",r"^(reserve_.*_complete\.json|dama-reserve-reader\.log)$")
    data=subprocess.check_output([sys.executable,"-B",root/"k_stage2_gpu/reserve_accuracy.py"],text=True)
    result=json.loads(data)
    with (out/"report.json").open("x") as f:
        f.write(data)
    print(result)


if __name__=="__main__":
    collect()

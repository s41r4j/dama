"""Collect the existing private CPU run only. Never submit a job."""
from pathlib import Path
import os, re, subprocess, sys, time, json

root=Path(__file__).resolve().parent
slug="anonymousus3r/dama-render-reserve"
out=root/"out_reserve_23"

def kaggle(*args):
    env=dict(os.environ,KAGGLE_API_TOKEN=(Path.home()/".kaggle_alt/access_token").read_text().strip())
    return subprocess.check_output([root.parents[1]/".venv/bin/kaggle","kernels",*args],env=env,text=True,timeout=90)

def collect():
    if not (out/"reserve.json").exists():
        for _ in range(60):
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
        kaggle("output",slug,"-p",str(out),"--file-pattern",r"^(reserve\.json|dama-render-reserve\.log)$")
    data=subprocess.check_output([sys.executable,"-B",root/"k_stage2_gpu/reserve_report.py"],text=True)
    result=json.loads(data)
    with (out/"report.json").open("x") as f:
        f.write(data)
    for a in ("10ms","5ms"):
        print(a,result[a]["all"],result[a]["unjudged"])
    print(result["second_vs_first"],result["unique_missing"],result["missing_for_paired_delta"])

if __name__=="__main__":
    collect()

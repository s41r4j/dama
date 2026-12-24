"""Read-only remote collection. Do not resubmit on any error."""
from collect_reserve_23 import kaggle,root
import re, time, subprocess

import sys
pending={f"locomo-factorial-{n}":f"factorial_{n}" for n in (0,1)}
for _ in range(80):
    for name,dest in list(pending.items()):
        slug="anonymousus3r/dama-"+name
        out=root/("out_"+dest)
        try:
            state=re.search(r"KernelWorkerStatus\.(\w+)",kaggle("status",slug))[1]
            if state in ("RUNNING","PENDING","QUEUED"):
                continue
            print(name,state,flush=True)
            out.mkdir(exist_ok=True)
            kaggle("output",slug,"-p",str(out),"--file-pattern",r"^(factorial_[01]\.json|dama-.*\.log)$")
            del pending[name]
        except (subprocess.SubprocessError,TypeError):
            continue
    if not pending:
        break
    time.sleep(25)
if pending:
    raise TimeoutError(pending)

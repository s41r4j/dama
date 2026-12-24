"""Collect already submitted private CPU jobs only."""
import re,time,sys
from pathlib import Path
from collect_reserve_23 import kaggle

pending=set(sys.argv[1:])
while pending:
    for n in sorted(pending):
        slug="anonymousus3r/dama-line-"+n
        state=re.search(r"KernelWorkerStatus\.(\w+)",kaggle("status",slug))[1]
        if state in ("RUNNING","PENDING","QUEUED"):
            continue
        print(n,state,flush=True)
        out=Path("out_line_"+n.replace("-","_"))
        out.mkdir()
        kaggle("output",slug,"-p",str(out),"--file-pattern",r"^(line_count\.json|dama-line-.*\.log)$")
        pending.remove(n)
    if pending:
        time.sleep(60)

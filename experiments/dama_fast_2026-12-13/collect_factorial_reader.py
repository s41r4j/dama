"""Collect only the existing run. Never submit or retry a kernel."""
from collect_reserve_23 import kaggle,root
import re,subprocess,time
slug="anonymousus3r/dama-factorial-reader"
last=None
for _ in range(110):
    try:
        state=re.search(r"KernelWorkerStatus\.(\w+)",kaggle("status",slug))[1]
    except (subprocess.SubprocessError,TypeError):
        time.sleep(60)
        continue
    if state!=last:
        print(time.ctime(),state,flush=True)
        last=state
    if state not in ("PENDING","RUNNING","QUEUED"):
        out=root/"out_factorial_reader"
        out.mkdir(exist_ok=True)
        kaggle("output",slug,"-p",str(out),"--file-pattern",r"^(contention_.*_complete\.json|dama-factorial-reader\.log)$")
        if state!="COMPLETE":
            raise RuntimeError(state)
        break
    time.sleep(60)
else:
    raise TimeoutError(slug)

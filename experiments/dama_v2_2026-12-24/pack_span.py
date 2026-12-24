import sys
"""Stage private M1/M6 training without extracting any dev or benchmark data."""
import base64
import io
import json
from pathlib import Path
import tempfile
import zipfile
from stage_training import ROOT

assert sys.argv[1:] in ([],["context"])
context=bool(sys.argv[1:])
here=Path(__file__).resolve().parent
dest=Path(tempfile.mkdtemp(prefix="span-job-"))
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT/"code/dama_model").glob("*.py"):
        z.write(f,f.relative_to(ROOT))
    for f in ("train_span.py","span_rank.py"):
        z.write(here/f,f)
src=(here/"train_worker.py").read_text().replace("with zipfile.ZipFile(source) as z:\n    z.extractall(work)",
    'with zipfile.ZipFile(source) as z:\n    z.extractall(work,[p for p in z.namelist() if p.startswith(("m1/","m6/"))])')
src=src.replace('shutil.move(work/"lme_dev.pkl",cache/"lme_dev.pkl")','')
src=src.replace('(("m6","m1"),9600),(("control","support"),2700)','(("m6","m1"),1800),(("train",),300)').replace("train_support.py","train_span.py")
src="DATA_SHA='45c158311c2aa9146079a550bd3687d7eb8794d3f2b9247f7a51e50fc9ad5e3d'\nCODE="+repr(base64.b64encode(buf.getvalue()))+"\n"+src
assert 'lme_dev' not in src and 'train_span.py' in src
if context:
    src=src.replace('"train_span.py",name]', '"train_span.py",name,"--context"]')
    assert "--context" in src
compile(src,"worker.py","exec")
(dest/"worker.py").write_text(src)
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-context" if context else "anonymousus3r/dama-v2-span",
    title="DAMA V2 Context" if context else "DAMA V2 Span",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape="NvidiaTeslaT4",
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs","anonymousus3r/dama-v2-support-data"],
    kernel_sources=[],competition_sources=[])))
print(dest)

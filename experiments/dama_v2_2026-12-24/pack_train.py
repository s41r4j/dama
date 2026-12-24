import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile
from stage_training import ROOT,FAST

here=Path(__file__).resolve().parent
dest=Path(tempfile.mkdtemp(prefix="support-job-"))
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT/"code/dama_model").glob("*.py"):
        z.write(f,f.relative_to(ROOT))
    for f in ("fastlib.py","train_fast.py","build_rows.py"):
        z.write(FAST/f,"experiments/fast/"+f)
    for f in ("train_support.py","support_loss.py"):
        z.write(here/f,f)
src=f"DATA_SHA={sys.argv[1]!r}\nCODE={base64.b64encode(buf.getvalue())!r}\n"+(here/"train_worker.py").read_text()
compile(src,"worker.py","exec")
(dest/"worker.py").write_text(src)
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-train",
    title="DAMA V2 Train",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape="NvidiaTeslaT4",
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs","anonymousus3r/dama-v2-support-data"],
    kernel_sources=[],competition_sources=[])))
print(dest)

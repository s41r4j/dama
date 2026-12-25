import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile
from stage_training import ROOT,FAST

reuse=sys.argv[2:]==["sessions"]
here=Path(__file__).resolve().parent
dest=Path(tempfile.mkdtemp(prefix="support-job-"))
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT/"code/dama_model").glob("*.py"):
        z.write(f,f.relative_to(ROOT))
    for f in ("fastlib.py","train_fast.py","build_rows.py"):
        z.write(FAST/f,"experiments/fast/"+f)
    for f in ("train_support.py","support_loss.py","session_loss.py"):
        z.write(here/f,f)
src=f"DATA_SHA={sys.argv[1]!r}\nCODE={base64.b64encode(buf.getvalue())!r}\n"+(here/"train_worker.py").read_text()
if reuse:
    src=src.replace('bundle,=Path("/kaggle/input").rglob("bundle.bin")','')
    src=src[:src.index("with zipfile.ZipFile(bundle)")] + src[src.index("with zipfile.ZipFile(source)"):]
    src=src[:src.index("shutil.copytree")] + """for name in ("m1.pkl","m6.pkl","lme_dev.pkl"):
    saved,=Path("/kaggle/input").rglob(name)
    (cache/name).symlink_to(saved)
""" + src[src.index("subprocess.run"): ]
    src=src.replace('(("m6","m1"),9600),(("control","support"),2700)','(("sessions","within"),1200)')
    src+='\nfor f in cache.glob("*.pkl"):\n    f.unlink()\n'
    assert '("sessions","within")' in src
compile(src,"worker.py","exec")
(dest/"worker.py").write_text(src)
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-train",
    title="DAMA V2 Train",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape="NvidiaTeslaT4",
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs","anonymousus3r/dama-v2-support-data"],
    kernel_sources=[],competition_sources=[])))
if reuse:
    path=dest/"kernel-metadata.json"
    cfg=json.loads(path.read_text())
    cfg.update(id="anonymousus3r/dama-v2-sessions",title="DAMA V2 Sessions",
               dataset_sources=["anonymousus3r/dama-v2-support-data"],
               kernel_sources=["anonymousus3r/dama-v2-train"])
    path.write_text(json.dumps(cfg))
print(dest)

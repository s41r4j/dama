"""Build the private CPU job in a temporary directory outside the checkout."""
import base64
import io
import json
from pathlib import Path
import tempfile
import zipfile

here = Path(__file__).resolve().parent
code = here.parents[1]/"code"
run = json.loads((here.parent/"dama_fast_2026-12-13/out_reserve_23/reserve.json").read_text())
selected = {r["qid"]:[r["ids"], r["evidence_all"]] for r in run["rows"]
            if r["bench"]=="beam" and r["policy"]=="10ms"}
assert len(selected)==530
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for p in (code/"dama_model").glob("*.py"):
        z.write(p, "dama_model/"+p.name)
    for src in [code/"dmbm/beam.py", here/"pilot.py", here/"directives.py"]:
        z.write(src,src.name)
    z.writestr("selections.json",json.dumps(selected))
dest = Path(tempfile.mkdtemp(prefix="dama-v2-"))
(dest/"worker.py").write_text("""import io, os, base64, subprocess, sys, zipfile
from pathlib import Path
root = Path('/kaggle/temp/directives')
root.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,'-m','pip','install','-q','tiktoken'],check=True,timeout=180)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('%s'))) as z:
    z.extractall(root)
subprocess.run([sys.executable,'pilot.py'],cwd=root,check=True,timeout=420)
""" % base64.b64encode(buf.getvalue()).decode())
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-directives",
    title="DAMA V2 Directives", code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs"],kernel_sources=[],competition_sources=[])))
print(dest)

"""Stage in a private temporary directory. Never commit generated input manifests."""
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import zipfile
from paired import FAST,ROOT,inputs

stage=FAST/"k_stage2_gpu"
sys.path.insert(0,str(stage))
import pack
dest=Path(tempfile.mkdtemp(prefix="v2-reader-"))/"k_reserve_reader_23"
dest.mkdir()
needed=inputs()[-1]
(dest/"compact_keys.json").write_text(json.dumps([[q,a,h] for (q,h),a in needed.items()]))
sys.argv=["pack.py",str(dest),"--reserve"]
pack.main()
p=dest/"run_stage2.py"
s=p.read_text()
b64=s.split("PAYLOAD = '")[1].split("'")[0]
buf=BytesIO()
with zipfile.ZipFile(BytesIO(base64.b64decode(b64))) as old, zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for name in old.namelist():
        if name!="compact_reader.py":
            z.writestr(name,old.read(name))
    z.write(ROOT/"beam_jobs.py","compact_reader.py")
    for f in (ROOT.parents[1]/"code/dama_model").glob("*.py"):
        z.write(f,"code/dama_model/"+f.name)
    z.write(ROOT.parents[1]/"code/dmbm/beam.py","code/dmbm/beam.py")
p.write_text(s.replace(b64,base64.b64encode(buf.getvalue()).decode()))
meta=dest/"kernel-metadata.json"
m=json.loads(meta.read_text())
m.update(id="anonymousus3r/dama-v2-reader",title="DAMA V2 Reader",enable_tpu=False,
         kernel_sources=["anonymousus3r/dama-v2-packets"])
assert m["is_private"] and m["enable_gpu"] and m["machine_shape"]=="NvidiaTeslaT4"
meta.write_text(json.dumps(m))
print(dest)

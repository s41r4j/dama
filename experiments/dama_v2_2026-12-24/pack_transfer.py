import base64,io,json,tempfile,zipfile,sys
assert sys.argv[1:] in ([],['context'],['audit'])
context=sys.argv[1:]==["context"]
audit=sys.argv[1:]==["audit"]
from pathlib import Path
from stage_training import ROOT,FAST

here=Path(__file__).resolve().parent
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for f in (ROOT/"code/dama_model").glob("*.py"):
        z.write(f,f.relative_to(ROOT/"code"))
    for f in ("span_rank.py","train_span.py","transfer.py"):
        z.write(here/f,f)
    z.write(ROOT/"code/dmbm/beam.py","beam.py")
    for b in ("beam","lme"):
        z.write(FAST/"out_colab_stage1b"/f"{b}_qids.json",f"{b}_qids.json")
dest=Path(tempfile.mkdtemp(prefix="transfer-"))
(dest/"worker.py").write_text("""import base64,io,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
work=Path(tempfile.mkdtemp())
bundle,=Path('/kaggle/input').rglob('bundle.bin')
with zipfile.ZipFile(bundle) as z:
    z.extractall(work,[n for n in z.namelist() if n.startswith(('shared/','B/colbert/'))])
shutil.copytree(work/'shared',work/'B/colbert',dirs_exist_ok=True)
(work/'B/colbert/bert/model.safetensors').symlink_to(bundle.parent/'model.safetensors')
with zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))) as z:
    z.extractall(work)
subprocess.run([sys.executable,'transfer.py']+%r,cwd=work,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True,timeout=1500)
"""%(base64.b64encode(buf.getvalue()),["--audit"] if audit else ["--context"] if context else []))
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-sentence-audit" if audit else "anonymousus3r/dama-v2-context-dev" if context else "anonymousus3r/dama-v2-transfer",
    title="DAMA V2 Sentence Audit" if audit else "DAMA V2 Context Dev" if context else "DAMA V2 Transfer",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs"],
    kernel_sources=["anonymousus3r/dama-stage-2-reader","anonymousus3r/dama-v2-context" if context else "anonymousus3r/dama-v2-span"],competition_sources=[])))
print(dest)

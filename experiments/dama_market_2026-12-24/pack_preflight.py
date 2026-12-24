import base64,io,json,tempfile,zipfile,sys
trace = sys.argv[1:] == ["trace"]
bounded = sys.argv[1:] == ["bounded"]
amem_only = bounded or sys.argv[1:] == ["amem"]
long_probe = amem_only or sys.argv[1:] == ["long"]
writer = long_probe or trace or sys.argv[1:] == ["writer"]
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parents[1]/"code"
buf=io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
    for name in ("schema","timeparse_shim","systems/base","systems/thirdparty","systems/engram","systems/graph_light"):
        p=src/f"dmbm/{name}.py"
        z.write(p,p.relative_to(src))
    z.writestr("dmbm/__init__.py","")
    z.writestr("dmbm/systems/__init__.py","")
    z.write(here/"preflight.py","preflight.py")
    if writer:
        z.write(here/"bounded_amem.py","bounded_amem.py")
        z.write(here/"long_probe.py","long_probe.py")
        z.write(here/"writer_probe.py","writer_probe.py")
        z.write(here/"trace_synthetic.py","trace_synthetic.py")
dest=Path(tempfile.mkdtemp(prefix="market-"))
(dest/"worker.py").write_text("""import base64, io, tempfile, zipfile, subprocess, sys
work=tempfile.mkdtemp()
with zipfile.ZipFile(io.BytesIO(base64.b64decode('%s'))) as z:
    z.extractall(work)
if %r:
    deps=["mem0ai==2.2.1","graphiti-core[falkordb]==0.31.2","falkordblite==0.14.0","llmlingua==0.2.2",
          "chromadb==1.5.9","litellm==1.109.1","rank-bm25==0.2.2","nltk==3.9.1","faiss-cpu==1.16.1",
          "qdrant-client==1.21.0","tiktoken==0.14.0","openai==2.54.0"]
    subprocess.run([sys.executable,"-m","pip","install","-q",*deps],timeout=420,check=True)
    import nltk
    for resource in ("punkt","punkt_tab"):
        nltk.download(resource,quiet=True,raise_on_error=True)
    subprocess.run([sys.executable,"writer_probe.py"],cwd=work,timeout=3600,check=True)
else:
    subprocess.run([sys.executable,"preflight.py"],cwd=work,timeout=1100,check=True)
"""%(base64.b64encode(buf.getvalue()).decode(),writer))
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="s41r4j/dama-market-preflight",
    title="DAMA Market Preflight",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=[],kernel_sources=[],competition_sources=[])))
if writer:
    path=dest/"kernel-metadata.json"
    meta=json.loads(path.read_text())
    meta.update(id="s41r4j/dama-market-writer",title="DAMA Market Writer",enable_gpu=True,machine_shape="NvidiaTeslaT4")
    if long_probe:
        meta.update(id="s41r4j/dama-market-long",title="DAMA Market Long")
        script=dest/"worker.py"
        script.write_text("import os\nos.environ['DAMA_LONG_PROBE']='1'\n"+script.read_text())
    if amem_only:
        meta.update(id="s41r4j/dama-market-amem",title="DAMA Market Amem")
        script.write_text("import os\nos.environ['DAMA_AMEM_ONLY']='1'\n"+script.read_text())
    if bounded:
        meta.update(id="s41r4j/dama-market-bounded",title="DAMA Market Bounded")
        script.write_text("import os\nos.environ['DAMA_BOUNDED']='1'\n"+script.read_text())
    if trace:
        meta.update(id="s41r4j/dama-market-trace",title="DAMA Market Trace")
        script=dest/"worker.py"
        script.write_text("import os\nos.environ['DAMA_SYNTHETIC_TRACE']='1'\n"+script.read_text())
    path.write_text(json.dumps(meta))
compile((dest/"worker.py").read_text(),"worker.py","exec")
print(dest)

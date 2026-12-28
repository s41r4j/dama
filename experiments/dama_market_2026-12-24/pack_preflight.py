import base64,io,json,tempfile,zipfile,sys
graphiti_read = sys.argv[1:] == ["graphiti_read"]
retry_writer = sys.argv[1:] == ["memoryos_retry"]
memoryos = retry_writer or sys.argv[1:] == ["memoryos_read"]
compare = graphiti_read or memoryos or sys.argv[1:] == ["memory_read"]
read_pair = sys.argv[1:] == ["engram_read"]
multi = sys.argv[1:] == ["engram_multi"]
extended = read_pair or multi or sys.argv[1:] == ["engram1024"]
engram = extended or sys.argv[1:] == ["engram"]
dev = compare or engram or sys.argv[1:] == ["dev1"]
trace = sys.argv[1:] == ["trace"]
bounded = sys.argv[1:] == ["bounded"]
amem_only = bounded or sys.argv[1:] == ["amem"]
long_probe = amem_only or sys.argv[1:] == ["long"]
writer = dev or long_probe or trace or sys.argv[1:] == ["writer"]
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
    if dev:
        rows=json.loads((here.parent/"dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text())
        assert len(rows)==218 and all(r["split"]=="dev" for r in rows)
        r=min((r for r in rows if not r["abs"] and (not multi or r["type"]=="multi-session")),key=lambda r:r["qid"])
        assert r["qid"]==("0a995998" if multi else "01493427")
        data={k:r[k] for k in ("qid","split","question","date")}
        data["turns"]=[{k:t[k] for k in ("session","date","dia","speaker","text")} for t in r["turns"]]
        z.writestr("dev.json",json.dumps(data))
        if read_pair or compare:
            sys.path.insert(0, str(src))
            from dama_model.memory import DamaMemory, READER_MAX_NEW
            model = DamaMemory(None, None)
            pair = []
            for qid in ("01493427", "0a995998"):
                row, = [x for x in rows if x["qid"] == qid and not x["abs"]]
                item = {k:row[k] for k in ("qid","split","question","date")}
                item["turns"] = [{k:t[k] for k in ("session","date","dia","speaker","text")} for t in row["turns"]]
                item["messages"] = model.messages(row["question"], "assistant", row["date"], {"text":"__PACKET__"})
                item["max_new"] = READER_MAX_NEW["assistant"]
                pair.append(item)
            model.close()
            if compare:
                z.writestr("compare.json", json.dumps(pair[1]))
            else:
                z.writestr("pair.json", json.dumps(pair))
        z.write(here/"dev_history.py","dev_history.py")
        z.write(here/"engram_batch.py","engram_batch.py")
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
    if dev:
        meta.update(id="s41r4j/dama-market-dev1",title="DAMA Market Dev1")
        script=dest/"worker.py"
        script.write_text("import os\nos.environ['DAMA_DEV1']='1'\n"+script.read_text().replace("timeout=3600","timeout=7200"))
    if compare:
        meta.update(id="s41r4j/dama-market-memory-read",title="DAMA Market Memory Read")
    if memoryos:
        meta.update(id="s41r4j/dama-market-memoryos-read",title="DAMA Market MemoryOS Read")
        script.write_text("import os\nos.environ['DAMA_MEMORYOS']='1'\n"+script.read_text())
    if graphiti_read:
        meta.update(id="s41r4j/dama-market-graphiti-read",title="DAMA Market Graphiti Read")
        script.write_text("import os\nos.environ['DAMA_GRAPHITI']='1'\n"+script.read_text())
    if retry_writer:
        meta.update(id="s41r4j/dama-market-memoryos-retry",title="DAMA Market MemoryOS Retry")
        script.write_text("import os\nos.environ['DAMA_RETRY_WRITER']='1'\n"+script.read_text())
    if engram:
        meta.update(id="s41r4j/dama-market-engram",title="DAMA Market Engram")
        script.write_text("import os\nos.environ['DAMA_ENGRAM']='1'\n"+script.read_text())
    if extended:
        meta.update(id="s41r4j/dama-market-engram1024",title="DAMA Market Engram1024")
        script.write_text("import os\nos.environ['DAMA_EXTENDED']='1'\n"+script.read_text())
    if multi:
        meta.update(id="s41r4j/dama-market-engram-multi",title="DAMA Market Engram Multi")
    if read_pair:
        meta.update(id="s41r4j/dama-market-engram-read",title="DAMA Market Engram Read")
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

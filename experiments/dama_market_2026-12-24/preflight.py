"""CPU compatibility check, synthetic data only. Never starts an LLM."""
import importlib.metadata as md
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.update(MEM0_TELEMETRY="False",ANONYMIZED_TELEMETRY="False",OMP_NUM_THREADS="1")
out = Path("/kaggle/working/preflight.json")
root = Path(tempfile.mkdtemp())
result = {"checks":{}}
def save():
    out.write_text(json.dumps(result,indent=2))

def check(name, fn):
    try:
        result["checks"][name] = fn() or "ok"
    except Exception as e:
        result["checks"][name] = {"error":type(e).__name__,"description":str(e)[:400]}
    save()


def graph():
    from graphiti_core import Graphiti
    from graphiti_core.nodes import EpisodeType
    from graphiti_core.driver.falkordb_driver import FalkorDriver
    from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from redislite.falkordb_client import FalkorDB
    assert "structured_output_mode" in inspect.signature(OpenAIGenericClient).parameters
    server = FalkorDB(str(root/"isolation.db"),serverconfig={"port":"24781","bind":"127.0.0.1"})
    a,b = (server.select_graph(k) for k in ("history_a","history_b"))
    a.query("CREATE (:Probe {value:'first'})")
    b.query("CREATE (:Probe {value:'second'})")
    for g,v in ((a,"first"),(b,"second")):
        assert g.query("MATCH (n:Probe) RETURN n.value").result_set==[[v]]
    a.delete()
    b.delete()
    return "driver imports and two isolated FalkorDB graphs"


def vendor(pkg, module, attr):
    from dmbm.systems.thirdparty import vendor as fetch, PINS
    fetch(pkg,root)
    getattr(__import__(module,fromlist=[attr]),attr)
    return PINS[pkg][1]


def light():
    from dmbm.systems.graph_light import vendor_lightmem,LIGHTMEM
    vendor_lightmem(root)
    from lightmem.memory.lightmem import LightMemory
    return LIGHTMEM[1]


deps = ["mem0ai==2.2.1","graphiti-core[falkordb]==0.31.2","falkordblite","llmlingua",
        "chromadb","litellm","rank_bm25","nltk","faiss-cpu","qdrant-client","tiktoken"]
proc = subprocess.run([sys.executable,"-m","pip","install","-q",*deps],capture_output=True,text=True,timeout=600)
result["pip_exit"]=proc.returncode
if proc.returncode:
    result["pip_errors"]=proc.stderr[-700:]
result["packages"]={p.metadata["Name"]:p.version for p in md.distributions() if p.metadata["Name"]}
save()
check("mem0",lambda: bool(__import__("mem0").Memory.from_config))
check("engram",lambda: bool(__import__("dmbm.systems.engram",fromlist=["Engram"]).Engram))
check("graphiti_zep",graph)
check("a_mem",lambda:vendor("agentic_memory","agentic_memory.memory_system","AgenticMemorySystem"))
check("memoryos",lambda:vendor("memoryos","memoryos.memoryos","Memoryos"))
check("lightmem",light)

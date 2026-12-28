"""Isolated two-session synthetic writer test. Never evaluates answer accuracy."""
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

OUT = Path("/kaggle/working")
BASE = "http://127.0.0.1:8011"
METHODS = ("a_mem","engram","mem0","memoryos","lightmem","graphiti_zep")


COMPACT_ONLY = os.environ.get("DAMA_AMEM_ONLY")=="1"
LONG = os.environ.get("DAMA_LONG_PROBE")=="1"
DEV = os.environ.get("DAMA_DEV1")=="1"
TRACE = os.environ.get("DAMA_SYNTHETIC_TRACE")=="1"


def one(name):
    if DEV:
        from dev_history import run
        return run(name,BASE,OUT)
    if TRACE:
        from trace_synthetic import trace
        Path("calls.jsonl").unlink(missing_ok=True)
        trace()
    from dmbm.schema import Turn,Session
    from dmbm.systems import base, thirdparty, graph_light, engram
    cls = dict(zip(METHODS,(thirdparty.AMem,engram.Engram,thirdparty.Mem0,thirdparty.MemoryOS,
                           graph_light.LightMem,graph_light.Graphiti)))[name]
    sessions = [
        Session("s1","1 May 2023",[Turn("user","My dog is named Pepper and loves hiking.","1"),
                                  Turn("assistant","Does Pepper enjoy long hikes?","2")]),
        Session("s2","3 May 2023",[Turn("user","I take my dog on short walks in the park.","3"),
                                  Turn("assistant","Short walks are a good routine.","4")])]
    if LONG:
        from long_probe import sessions as make_sessions
        sessions = make_sessions(Session,Turn)
    start = time.monotonic()
    instance = cls(llm_url=BASE+"/v1",workdir=str(Path.cwd()/name))
    stats = None
    if os.environ.get("DAMA_BOUNDED")=="1":
        from bounded_amem import install
        assert name=="a_mem" and LONG and COMPACT_ONLY
        stats=install()
    try:
        instance.ingest("demo",sessions)
        packet = instance.context("demo","What is my dog's name?","4 May 2023")
        result = dict(done=instance.done, truncated=instance.truncated,usage=dict(base.USAGE),
                      found="pepper" in packet.casefold(),seconds=round(time.monotonic()-start,2))
        if stats is not None:
            result["bounded"]=stats
        if TRACE:
            result["synthetic_packet"]=packet
            calls=Path("calls.jsonl")
            if calls.exists():
                (OUT/(name+"_calls.jsonl")).write_bytes(calls.read_bytes())
                calls.unlink()
        (OUT/(name+".json")).write_text(json.dumps(result))
    finally:
        instance.close("demo")


def stop(proc):
    try:
        os.killpg(proc.pid,signal.SIGTERM)
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def main():
    names = subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).splitlines()
    assert len(names)==2 and all("T4" in n for n in names)
    os.environ.update(HF_HOME="/tmp/dama_market_hf",TOKENIZERS_PARALLELISM="false",MEM0_TELEMETRY="False",
                      ANONYMIZED_TELEMETRY="False",VLLM_WORKER_MULTIPROC_METHOD="spawn",OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m","pip","install","-q","uv"],check=True,timeout=150)
    subprocess.run(["uv","venv","--python","3.12","env"],check=True,timeout=180)
    subprocess.run(["uv","pip","install","-q","--python","env/bin/python","vllm==0.32.0"],check=True,timeout=720)
    config = json.dumps(dict(backend="xgrammar",disable_any_whitespace=True))
    cmd = ["env/bin/vllm","serve","Qwen/Qwen3.5-9B","--served-model-name","m","--host","127.0.0.1",
           "--port","8011","--dtype","half","--tensor-parallel-size","2","--max-model-len","16384",
           "--gpu-memory-utilization","0.90","--max-num-seqs","16","--seed","0",
           "--disable-custom-all-reduce","--structured-outputs-config",config]
    if DEV:
        if os.environ.get("DAMA_GRAPHITI") != "1":
            cmd=cmd[:-2]
        cmd[cmd.index("16384")]="40960"
    if TRACE or LONG:
        cmd=(cmd if COMPACT_ONLY else cmd[:-2])+["--enforce-eager"]
    server = subprocess.Popen(cmd,start_new_session=True,stdout=(OUT/"server.log").open("w"),stderr=subprocess.STDOUT)
    try:
        start=time.monotonic()
        while time.monotonic()-start<1200:
            if server.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(BASE+"/health",timeout=3) as r:
                    if r.status==200:
                        break
            except OSError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("startup")
        statuses={}
        targets=("mem0","lightmem","graphiti_zep") if TRACE else METHODS
        if LONG:
            targets=("memoryos","engram","lightmem","mem0","graphiti_zep","a_mem")
        if COMPACT_ONLY:
            targets=("a_mem",)
        if DEV:
            procs={}
            try:
                methods = ("engram",) if os.environ.get("DAMA_ENGRAM")=="1" else ("mem0","lightmem")
                if os.environ.get("DAMA_MEMORYOS") == "1":
                    methods = ("memoryos",)
                if os.environ.get("DAMA_GRAPHITI") == "1":
                    methods = ("graphiti_zep",)
                for name in methods:
                    procs[name]=subprocess.Popen([sys.executable,__file__,name],start_new_session=True,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                end=time.monotonic()+4200
                while any(p.poll() is None for p in procs.values()) and time.monotonic()<end:
                    time.sleep(5)
                statuses={k:p.poll() for k,p in procs.items()}
                (OUT/"status.json").write_text(json.dumps(statuses))
            finally:
                for p in procs.values():
                    stop(p)
            return
        for name in targets:
            if time.monotonic()-start>2250:
                break
            p=subprocess.Popen([sys.executable,__file__,name],start_new_session=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),stdout=(OUT/(name+".log")).open("w"),stderr=subprocess.STDOUT)
            try:
                statuses[name]=p.wait(timeout=480 if LONG else 300)
            except subprocess.TimeoutExpired:
                statuses[name]="timeout"
            finally:
                stop(p)
            (OUT/"status.json").write_text(json.dumps(statuses))
    finally:
        stop(server)


if __name__=="__main__":
    if len(sys.argv)>1:
        one(sys.argv[1])
    else:
        main()

"""First full dev-history adapter probe. No answers, citations or reader evaluation."""
import os
import json
from itertools import groupby
from pathlib import Path
import time


def run(name, base_url, out):
    from dmbm.schema import Session, Turn
    from dmbm.systems import base,thirdparty,graph_light
    data=json.loads(Path("dev.json").read_text())
    assert data["split"]=="dev"
    expected={"01493427":(47,487),"0a995998":(44,484)}[data["qid"]]
    sessions=[]
    for sid,group in groupby(data["turns"],lambda t:t["session"]):
        group=list(group)
        sessions.append(Session(sid,group[0]["date"],[Turn(t["speaker"],t["text"],t["dia"]) for t in group]))
    assert (len(sessions),sum(len(s.turns) for s in sessions))==expected
    from engram_batch import BatchedEngram, ExtendedEngram
    obj={"engram":ExtendedEngram if os.environ.get("DAMA_EXTENDED")=="1" else BatchedEngram,"mem0":thirdparty.Mem0,"lightmem":graph_light.LightMem}[name](
        llm_url=base_url+"/v1",workdir=str(Path.cwd()/name))
    started=time.monotonic()
    try:
        obj.ingest(data["qid"],sessions)
        elapsed=time.monotonic()-started
        if name == "engram":
            obj.measure_budget = 1500
        packet=obj.context(data["qid"],data["question"],data["date"])
        report=dict(done=obj.done,truncated=obj.truncated,seconds=elapsed,usage=dict(base.USAGE),
                    nonempty=bool(packet.strip() and packet!=base.NOT_FOUND),tokens=base.ntok(packet))
        if name=="engram":
            report.update(obj.stats)
        (out/(name+".json")).write_text(json.dumps(report))
    finally:
        obj.close(data["qid"])

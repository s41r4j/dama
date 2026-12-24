"""Report paired changes at the 14k selector cap. One resampling unit per history."""
from pathlib import Path
import json
import numpy as np

def report(rows):
    pinned = Path(__file__).resolve().parent.parent/"dama_fast_2026-12-13/out_colab_stage1b/beam_qids.json"
    assert len(rows)==530 and {r["qid"] for r in rows}==set(json.loads(pinned.read_text()))
    histories = sorted({r["hid"] for r in rows})
    assert len(histories)==53 and all(sum(r["hid"]==h for r in rows)==10 for h in histories)
    arms = ["base","line","message"]
    for r in rows:
        for arm in arms:
            x = r[arm]
            assert r["base"]["hits"]<=x["hits"]<=r["gold"]
            assert 0<x["tokens"]<=r["base"]["tokens"]<=14000
    draws=np.random.default_rng(0).integers(0,53,(10000,53))
    result={}
    for split in ("beam","beam100K","beam500K"):
        part=[r for r in rows if r["hid"].startswith(split) and r["gold"]]
        result[split]={"n":len(part)}
        for a in arms:
            result[split][a]=dict(complete=sum(r[a]["hits"]==r["gold"] for r in part),
                hits=sum(r[a]["hits"] for r in part),removed=sum(r[a]["removed"] for r in part),
                tokens=round(np.mean([r[a]["tokens"] for r in part]),1))
    assert result["beam"]["n"]==474
    vals=np.array([[sum(r["hid"]==h and r["gold"]>0 and r[a]["hits"]==r["gold"] for r in rows)
                    for a in arms] + [sum(r["hid"]==h and r["gold"]>0 for r in rows)] for h in histories])
    boot=vals[draws].sum(axis=1)
    for a,b in [(1,0),(2,0),(2,1)]:
        result[arms[a]+"_minus_"+arms[b]]=np.percentile(100*(boot[:,a]-boot[:,b])/boot[:,3],[2.5,97.5]).tolist()
    return result

if __name__=="__main__":
    print(json.dumps(report(json.loads(Path("out_message/message.json").read_text())),indent=2))

"""Paired packet analysis, with a bootstrap over histories."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=("base","swap","base_diverse","swap_diverse")


def report(rows):
    expected=json.loads((ROOT.parent/"dama_fast_2026-12-13/out_colab_stage1b/beam_qids.json").read_text())
    if len(rows)!=530 or {r["qid"] for r in rows}!=set(expected):
        raise ValueError("wrong dev IDs")
    histories=sorted({r["hid"] for r in rows})
    assert len(histories)==53 and all(sum(r["hid"]==h for r in rows)==10 for h in histories)
    clusters=np.zeros((53,5))
    result={a:dict(complete=0,hits=0,gain=0,loss=0,changed=0,over=0,peak_tokens=0) for a in ARMS}
    for r in rows:
        gold=set(r["gold"])
        arms=r["arms"]
        cluster=clusters[histories.index(r["hid"])]
        cluster[-1]+=bool(gold)
        for j,a in enumerate(ARMS):
            item=arms[a]
            ids=item["ids"]
            assert len(set(ids))==len(ids) and 0<item["used"]<=1500
            stat=result[a]
            stat["peak_tokens"]=max(stat["peak_tokens"],item["rendered"])
            stat["over"]+=int(item["rendered"]>1500)
            stat["changed"]+=int(item["sha"]!=arms["base"]["sha"])
            if not gold:
                continue
            found=gold & {i.rsplit(":",1)[0] for i in ids}
            if not j:
                before=found==gold
            complete=found==gold
            cluster[j]+=complete
            stat["complete"]+=complete
            stat["hits"]+=len(found)
            stat["gain"]+=int(complete and not before)
            stat["loss"]+=int(before and not complete)
    assert clusters[:,-1].sum()==474
    sample=clusters[np.random.default_rng(0).integers(0,53,(10000,53))].sum(axis=1)
    for j,a in enumerate(ARMS):
        result[a]["interval_pp"]=np.percentile(100*(sample[:,j]-sample[:,0])/sample[:,-1],[2.5,97.5]).round(3).tolist()
    return result

if __name__=="__main__":
    print(json.dumps(report(json.loads((ROOT/"out_packets/packets.json").read_text())),indent=2))

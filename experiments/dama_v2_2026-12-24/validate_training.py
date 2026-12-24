"""Verify provenance and exact dev membership. Report history-paired evidence coverage."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from stage_training import FAST,ROOT

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(FAST))


def expected():
    result={}
    for name in ("m1","m6"):
        path,=(ROOT/"research_notes/Fable_5.2_researcher/experiments").glob(f"dama_{name}_*/out_gen/paper/{name}/qa.jsonl")
        with path.open() as f:
            for row in map(json.loads,f):
                if zlib.crc32(row["hid"].encode())%20==0:
                    result[name,row["qid"]]=row["hid"]
    assert len(result)==1648
    for qid in json.loads((FAST/"out_colab_stage1b/lme_qids.json").read_text()):
        result["lme_dev",qid]=qid
    assert len(result)==1866
    return result


def check(folder,arm):
    import torch
    from fastlib import fastnet_sha
    from dama_model.fast import FastNet
    meta=json.loads((folder/"fastnet.json").read_text())
    report=json.loads((folder/"validation.json").read_text())
    assert all(report[k]==v for k,v in meta.items())
    assert meta["tag"]==arm and meta["colbert_sha"]=="ae4d8abf9434cba7"
    assert report["margin_weight"]==(0.2 if arm=="support" else 0)
    weights=torch.load(folder/"fastnet.pt",map_location="cpu",weights_only=True)
    assert all(torch.isfinite(v).all() for v in weights.values())
    assert fastnet_sha(weights)==meta["fastnet_sha"]
    FastNet(d=128,layers=2,dim=128).load_state_dict(weights,strict=True)
    records=report["held_out"]
    idx={(r["dataset"],r["qid"]):r for r in records}
    assert len(idx)==len(records)
    assert {k:v["hid"] for k,v in idx.items()}==expected()
    for group,key in [(True,"dev_cov"),(False,"val_cov")]:
        valid=[r["complete"] for r in records if (r["dataset"]=="lme_dev")==group and r["n"]]
        assert all(type(v) is bool for v in valid)
        assert [round(float(np.mean(valid)),4),len(valid)]==report["fast"][key]
    return idx


def summarize(pairs):
    values=defaultdict(list)
    for hid,a,b in pairs:
        values[hid].append((int(a),int(b)))
    totals=np.array([[len(g),*np.sum(g,axis=0)] for g in values.values()])
    draw=np.random.default_rng(0).integers(0,len(totals),(10000,len(totals)))
    sample=totals[draw].sum(1)
    count,a,b=totals.sum(0).tolist()
    return dict(n=count,control=a,support=b,delta_pp=round(100*(b-a)/count,3),
                interval=np.percentile(100*(sample[:,2]-sample[:,1])/sample[:,0],[2.5,97.5]).round(3).tolist())


def main():
    folder=HERE/"out_train"
    a,b=(check(next(folder.rglob("fastnet_"+arm)),arm) for arm in ("control","support"))
    groups=defaultdict(list)
    for k,r in a.items():
        assert r["n"]==b[k]["n"]
        if not r["n"]:
            continue
        dev=k[0]=="lme_dev"
        name="lme_dev" if dev else "generated"
        pair=((k[0],r["hid"].removesuffix("_abs") if dev else r["hid"]),r["complete"],b[k]["complete"])
        groups[name].append(pair)
        if r["n"]>1:
            groups[name+"_multi"].append(pair)
    print(json.dumps({k:summarize(v) for k,v in groups.items()},indent=2))


if __name__=="__main__":
    main()

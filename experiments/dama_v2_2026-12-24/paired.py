"""Pin the two BEAM dev arms and reuse identical reader inputs."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FAST=ROOT.parent/"dama_fast_2026-12-13"
ARMS=("base","swap_diverse")


def digest(row):
    return hashlib.sha256(row["packet"].encode()).hexdigest()


def label(row):
    assert row["answer"].strip()
    for key in ("qwen_label","llama_label"):
        assert 0<=row[key]<=1 and row[key+"_unparsed"]==0
    assert row["score"]==(row["qwen_label"]+row["llama_label"])/2
    return row["score"]


def inputs():
    saved=json.loads((ROOT/"out_packets/packets.json").read_text())
    ids=set(json.loads((FAST/"out_colab_stage1b/beam_qids.json").read_text()))
    assert len(saved)==len(ids)==530 and {r["qid"] for r in saved}==ids
    scores,ref,needed={},{},{}
    for mode in ("normal","deadline"):
        rows=json.loads((FAST/f"out_kaggle_stage2/{mode}_beam_complete.json").read_text())
        assert len(rows)==530 and {r["qid"] for r in rows}==ids
        for r in rows:
            q=r["qid"]
            assert ref.setdefault(q,(r["question"],r["rubric"]))==(r["question"],r["rubric"])
            assert scores.setdefault((q,digest(r)),label(r))==label(r)
    for r in saved:
        for a in ARMS:
            k=(r["qid"],r["arms"][a]["sha"])
            if k not in scores:
                needed[k]=a
    return saved,ref,scores,needed


def report():
    import numpy as np
    saved,ref,scores,needed=inputs()
    rows=json.loads((ROOT/"out_reader/v2_complete.json").read_text())
    for row in rows:
        q=row["qid"]
        assert ref[q]==(row["question"],row["rubric"])
        key=q,digest(row)
        needed.pop(key)
        scores[key]=label(row)
    assert not needed
    pairs=np.array([[scores[r["qid"],r["arms"][a]["sha"]] for a in ARMS]
                    for r in sorted(saved,key=lambda r:(r["hid"],r["qid"]))])
    histories={r["hid"] for r in saved}
    assert len(histories)==53 and all(sum(r["hid"]==h for r in saved)==10 for h in histories)
    delta=pairs[:,1]-pairs[:,0]
    means=delta.reshape(53,10).mean(1)
    sample=np.random.default_rng(0).choice(means,(10000,53)).mean(1)
    print("scores",pairs.mean(0)*100,"wins/losses",sum(delta>0),sum(delta<0))
    print("delta",100*delta.mean(),"CI",100*np.percentile(sample,[2.5,97.5]))

if __name__=="__main__":
    report()

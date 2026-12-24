"""Frozen within-cited-turn ranker evaluation. Never select benchmark answers for training."""
import json,sys
from pathlib import Path
import torch
from span_rank import Ranker,features,sentences
from train_span import anchor
from dama_model.fast import ColBERT
import beam

inputs=Path("/kaggle/input")
torch.set_num_threads(3)
labels=["context","augmented"] if "--context" in sys.argv else ["span"]
enc=ColBERT("cpu",Path("B/colbert"))
rankers={}
for label in labels:
    weights,=inputs.rglob(label+".pt")
    rankers[label]=Ranker(weights,enc)
out={label:[] for label in labels}
audit="--audit" in sys.argv


@torch.no_grad()
def measure(bench,hid,r,text,answer):
    q=r["question"]
    spans=sentences(text)
    if not 2<=len(spans)<=64:
        return
    target=anchor(q,answer,spans)
    if target is None:
        return
    y,strength=target
    x=next(iter(rankers.values())).features(q,spans,enc.queries([q])[0],enc.docs(spans))
    for label,ranker in rankers.items():
        learned=ranker.net((torch.from_numpy(x)-ranker.mu)/ranker.sd).flatten()
        out[label].append(dict(bench=bench,hid=hid,qid=r["qid"],strength=strength,n=len(spans),
                    first=y==0,lexical=int(x[:,7].argmax())==y,maxsim=int(x[:,0].argmax())==y,
                    learned=int(learned.argmax())==y))
        if audit:
            out[label][-1].update(target=y,category=r["type"],lengths=list(map(len,spans)),
                evidence_count=len(set(r["evidence"])),scores=learned.tolist(),similarity=x[:,0].tolist())


def rows(bench):
    path,=inputs.rglob(bench+"_complete.json")
    rs=json.loads(path.read_text())
    ids=json.loads(Path(bench+"_qids.json").read_text())
    assert len(rs)==len(ids)==len(set(ids)) and {r["qid"] for r in rs}==set(ids)
    return rs


for r in rows("lme"):
    assert r["split"]=="dev"
    if not r["abs"]:
        by={t["dia"]:t["text"] for t in r["turns"]}
        for tid in sorted(set(r["evidence"])):
            measure("lme",r["qid"].removesuffix("_abs"),r,by[tid],r["gold"])
questions=rows("beam")
found=set()
for split,start,stop in [("100K",2,20),("500K",0,35)]:
    path,=inputs.rglob(f"beam_{split}.parquet")
    assert beam.sha256(path)==beam.FILES[split][1]
    for raw in beam.load(path)[start:stop]:
        conv=beam.conversation(raw,split)
        by={str(m["id"]):m["text"] for m in conv["messages"]}
        for r in questions:
            if r["hid"]==conv["hid"]:
                found.add(r["qid"])
                if r["ideal"]:
                    for tid in sorted(set(map(str,r["evidence"]))):
                        if tid in by:
                            measure("beam",r["hid"],r,by[tid],r["ideal"])
assert len(found)==530
for label,rows_out in out.items():
    filename="audit" if audit else "transfer" if label=="span" else label
    (Path("/kaggle/working")/(filename+".json")).write_text(json.dumps(rows_out))

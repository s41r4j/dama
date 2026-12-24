"""Train with answer anchors only within cited generated turns."""
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
import torch
from span_rank import sentences,features,model,tokenize
from dama_model.fast import ColBERT, maxsim
from span_rank import context_features
from torch.nn.utils.rnn import pad_sequence


def anchor(question,answer,spans):
    def words(s):
        return re.findall(r"\w+",s.casefold())
    a=words(answer)
    q=set(tokenize(question))
    useful=set(tokenize(answer))-q
    if not useful:
        return None
    def match(s):
        w=words(s)
        if len(a)<=len(w) and any(w[i:i+len(a)]==a for i in range(len(w)-len(a)+1)):
            return 2
        bigrams=set(zip(w,w[1:]))
        return int(any(pair in bigrams and set(pair)&useful for pair in zip(a,a[1:])))
    marks=[match(s) for s in spans]
    top=max(marks)
    if not top or marks.count(top)!=1:
        return None
    return marks.index(top),top


def semantic_target(query,docs):
    active=np.linalg.norm(query,axis=1)>0
    if not active.any():
        return None
    scores=maxsim(query,docs)[:,active].mean(1)
    top,second=np.argsort(-scores)[:2]
    if scores[top]-scores[second]>=.06:
        return int(top),0


def generate(name,context=False):
    torch.set_num_threads(2)
    encoder=ColBERT("cuda",Path("B/colbert"))
    assert encoder.fingerprint()=="ae4d8abf9434cba7"
    root=Path(name)
    with (root/"histories.jsonl").open() as f:
        hist={h["hid"]:{t["dia"]:t["text"] for t in h["turns"]} for h in map(json.loads,f)}
    jobs=[]
    with (root/"qa.jsonl").open() as f:
        for row in map(json.loads,f):
            hid=row["hid"]
            for dia in dict.fromkeys(row["evidence"]):
                spans=sentences(hist[hid].get(dia,""))
                if not 2<=len(spans)<=64:
                    continue
                target=anchor(row["question"],row["answer"],spans)
                if target:
                    jobs.append((hid,row["qid"],row["question"],spans,*target,None))
                elif (context and zlib.crc32(hid.encode())%20!=0 and
                      len(set(tokenize(row["answer"]))-set(tokenize(row["question"])))>=2):
                    jobs.append((hid,row["qid"],row["question"],spans,None,None,row["answer"]))
    output=[]
    for start in range(0,len(jobs),64):
        batch=jobs[start:start+64]
        queries=encoder.queries([r[2] for r in batch])
        docs=encoder.docs([s for r in batch for s in r[3]])
        pos=0
        answers=[r[-1] for r in batch if r[-1] is not None]
        teachers=iter(encoder.queries(answers)) if answers else iter(())
        for (hid,qid,q,spans,y,strength,answer),query in zip(batch,queries,strict=True):
            subset=docs[pos:pos+len(spans)]
            pos+=len(spans)
            if answer is not None:
                target=semantic_target(next(teachers),subset)
                if target is None:
                    continue
                y,strength=target
            x=(context_features if context else features)(q,spans,query,subset)
            output.append((name,hid,qid,x,y,strength))
    torch.save(output,name+".pt")
    print(name,len(output),flush=True)


def train(label="span"):
    torch.manual_seed(13)
    torch.set_num_threads(2)
    rows=sum([torch.load(k+".pt",weights_only=False) for k in ("m1","m6")],[])
    tr,va=[],[]
    for row in rows:
        if row[5]==0:
            assert zlib.crc32(row[1].encode())%20!=0
            if label!="augmented":
                continue
        (va if zlib.crc32(row[1].encode())%20==0 else tr).append(row)
    assert tr and va
    X=[torch.from_numpy(r[3]) for r in tr]
    flat=torch.cat(X)
    mu,sd=flat.mean(0),flat.std(0).clamp_min(1e-5)
    net=model(flat.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(12):
        for batch in torch.randperm(len(tr)).split(64):
            idx=batch.tolist()
            x=pad_sequence([X[i] for i in idx],batch_first=True)
            scores=net((x-mu)/sd).squeeze(-1)
            valid=torch.arange(x.shape[1])[None,:]<torch.tensor([len(X[i]) for i in idx])[:,None]
            loss=torch.nn.functional.cross_entropy(scores.masked_fill(~valid,-1e5),torch.tensor([tr[i][4] for i in idx]),reduction="none")
            weights=torch.tensor([.3 if tr[i][5]==0 else 1. for i in idx])
            loss=(loss*weights).sum()/weights.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    out=Path("/kaggle/working")
    torch.save(dict(weights=net.state_dict(),mu=mu,sd=sd,encoder="ae4d8abf9434cba7"),out/(label+".pt"))
    scored=[]
    with torch.no_grad():
        for name,hid,qid,x,y,strength in va:
            pred=net((torch.from_numpy(x)-mu)/sd).flatten()
            scored.append(dict(name=name,hid=hid,qid=qid,n=len(x),strength=strength,
                               first=y==0,lexical=int(x[:,7].argmax())==y,
                               maxsim=int(x[:,0].argmax())==y,learned=int(pred.argmax())==y))
    (out/(label+".json")).write_text(json.dumps(dict(train=len(tr),pseudo=sum(r[5]==0 for r in tr),validation=scored)))


if __name__=="__main__":
    context="--context" in sys.argv
    if sys.argv[1]=="train":
        for label in (("context","augmented") if context else ("span",)):
            train(label)
    else:
        generate(sys.argv[1],context)

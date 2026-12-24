"""Train with answer anchors only within cited generated turns."""
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
import torch
from span_rank import sentences,features,model,tokenize
from dama_model.fast import ColBERT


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


def generate(name):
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
                    jobs.append((hid,row["qid"],row["question"],spans,*target))
    output=[]
    for start in range(0,len(jobs),64):
        batch=jobs[start:start+64]
        queries=encoder.queries([r[2] for r in batch])
        docs=encoder.docs([s for r in batch for s in r[3]])
        pos=0
        for (hid,qid,q,spans,y,strength),query in zip(batch,queries,strict=True):
            x=features(q,spans,query,docs[pos:pos+len(spans)])
            pos+=len(spans)
            output.append((name,hid,qid,x,y,strength))
    torch.save(output,name+".pt")
    print(name,len(output),flush=True)


def train():
    torch.manual_seed(13)
    torch.set_num_threads(2)
    rows=sum([torch.load(k+".pt",weights_only=False) for k in ("m1","m6")],[])
    tr,va=[],[]
    for row in rows:
        (va if zlib.crc32(row[1].encode())%20==0 else tr).append(row)
    assert tr and va
    X=[torch.from_numpy(r[3]) for r in tr]
    flat=torch.cat(X)
    mu,sd=flat.mean(0),flat.std(0).clamp_min(1e-5)
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(12):
        for batch in torch.randperm(len(tr)).split(64):
            idx=batch.tolist()
            x=nn_pad([X[i] for i in idx])
            scores=net((x-mu)/sd).squeeze(-1)
            valid=torch.arange(x.shape[1])[None,:]<torch.tensor([len(X[i]) for i in idx])[:,None]
            loss=torch.nn.functional.cross_entropy(scores.masked_fill(~valid,-1e5),torch.tensor([tr[i][4] for i in idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    out=Path("/kaggle/working")
    torch.save(dict(weights=net.state_dict(),mu=mu,sd=sd,encoder="ae4d8abf9434cba7"),out/"span.pt")
    scored=[]
    with torch.no_grad():
        for name,hid,qid,x,y,strength in va:
            pred=net((torch.from_numpy(x)-mu)/sd).flatten()
            scored.append(dict(name=name,hid=hid,qid=qid,n=len(x),strength=strength,
                               first=y==0,lexical=int(x[:,7].argmax())==y,
                               maxsim=int(x[:,0].argmax())==y,learned=int(pred.argmax())==y))
    (out/"span.json").write_text(json.dumps(dict(train=len(tr),validation=scored)))


if __name__=="__main__":
    from torch.nn.utils.rnn import pad_sequence
    def nn_pad(x):
        return pad_sequence(x,batch_first=True)
    if sys.argv[1]=="train":
        train()
    else:
        generate(sys.argv[1])

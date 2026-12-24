"""Experimental within-turn ranking. Inputs at serving time exclude answers and citations."""
import re
import numpy as np
import torch
from torch import nn

from dama_model.hybrid import tokenize
from dama_model.fast import maxsim


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+",text.strip()) if s.strip()]


def features(question, spans, query, docs):
    q=set(tokenize(question))
    active=np.linalg.norm(query,axis=1)>0
    sim=maxsim(query,docs)[:,active]
    mean=sim.mean(1)
    rows=[]
    for i,s in enumerate(spans):
        w=set(tokenize(s))
        overlap=len(w&q)
        rows.append([mean[i],mean[i]-mean.max(),sim[i].min(),sim[i].max(),sim[i].std(),
                     mean[i-1] if i else 0,mean[i+1] if i+1<len(spans) else 0,
                     overlap/max(1,len(q)),overlap/max(1,len(w)),np.log1p(len(s)),
                     i/max(1,len(spans)-1),i==0,i==len(spans)-1,bool(re.search(r"\d",s)),
                     s.endswith("?"),len(spans)])
    return np.array(rows,dtype=np.float32)


def model(width=16):
    return nn.Sequential(nn.Linear(width,32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))


class Ranker:
    def __init__(self, checkpoint, encoder):
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if state["encoder"]!=encoder.fingerprint():
            raise ValueError("wrong sentence encoder")
        self.encoder=encoder
        self.mu,self.sd=state["mu"],state["sd"]
        self.features={16:features,24:context_features}[len(self.mu)]
        self.net=model(len(self.mu))
        self.net.load_state_dict(state["weights"])
        self.net.eval()

    @torch.no_grad()
    def rank(self,question,text):
        spans=sentences(text)
        if len(spans)<2:
            return spans
        x=self.features(question,spans,self.encoder.queries([question])[0],self.encoder.docs(spans))
        scores=self.net((torch.from_numpy(x)-self.mu)/self.sd).flatten()
        return [spans[i] for i in torch.argsort(scores,descending=True,stable=True).tolist()]


def context_features(question, spans, query, docs):
    base=features(question,spans,query,docs)
    sim=maxsim(query,docs)[:,np.linalg.norm(query,axis=1)>0]
    extra=[]
    for i,s in enumerate(spans):
        window=sim[max(0,i-1):i+2]
        neighbors=np.delete(window,int(i>0),axis=0).max(0)
        gain=np.maximum(0,sim[i]-neighbors)
        q=set(tokenize(question))
        adjacent=set(tokenize(" ".join(spans[max(0,i-1):i]+spans[i+1:i+2])))
        extra.append([gain.mean(),gain.max(),(gain>0).mean(),window.max(0).mean(),
                      (neighbors-sim[i]).clip(min=0).mean(),
                      len((adjacent-set(tokenize(s)))&q)/max(1,len(q)),
                      bool(re.match(r"(?i)^(it|they|this|that|he|she|these|those)\b",s)),
                      bool(re.search(r"\d",s) and re.search(r"(?i)\b(when|how many|year|date)\b",question))])
    return np.column_stack((base,np.asarray(extra,dtype=np.float32)))

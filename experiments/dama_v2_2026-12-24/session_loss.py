"""Generated cross-session supervision only. No serving-time session labels."""
from collections import Counter
import numpy as np
import torch


def targets(row):
    ids=[str(d).split(":")[0] for d in row["dia"]]
    cited=Counter(k for k,y in zip(ids,row["labels"],strict=True) if y)
    if len(cited)<2:
        return None
    return [(1/(len(cited)*cited[k]) if y else 0,not y,not y and k in cited)
            for k,y in zip(ids,row["labels"],strict=True)]


def session_loss(logits,rows,local):
    arr=np.zeros((*logits.shape,3),np.float32)
    for i,r in enumerate(rows):
        if "_targets" not in r:
            r["_targets"]=targets(r)
        t=r["_targets"]
        if t:
            arr[i,:len(t)]=t
    data=torch.as_tensor(arr,device=logits.device)
    neg=data[:,:,2 if local else 1].bool()
    noise=logits.masked_fill(~neg,-1e4).logsumexp(1,keepdim=True)
    per_row=(torch.nn.functional.softplus(noise-logits)*data[:,:,0]).sum(1)
    return per_row.sum()/neg.any(1).sum().clamp_min(1)

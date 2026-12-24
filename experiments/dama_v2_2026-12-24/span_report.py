"""Report within-turn top-one accuracy, clustered by generated history."""
import json
from collections import defaultdict
from pathlib import Path
import zlib

import numpy as np
import torch
from span_rank import model

OUT=Path(__file__).resolve().parent/"out_span"


def report(rows,generated=True):
    groups=defaultdict(list)
    for r in rows:
        assert 2<=r["n"]<=64
        if generated:
            assert zlib.crc32(r["hid"].encode())%20==0
        groups[r["name"] if generated else r["bench"],r["hid"]].append([1,r["first"],r["lexical"],r["maxsim"],r["learned"]])
    sums=np.array([np.sum(g,axis=0) for g in groups.values()])
    sample=sums[np.random.default_rng(0).integers(0,len(groups),(10000,len(groups)))].sum(1)
    delta=100*(sample[:,4]-sample[:,3])/sample[:,0]
    return dict(histories=len(groups),totals=sums.sum(0).tolist(),
                percentages=(100*sums.sum(0)[1:]/len(rows)).round(2).tolist(),
                vs_maxsim_ci=np.percentile(delta,[2.5,97.5]).round(2).tolist())


if __name__=="__main__":
    state=torch.load(OUT/"span.pt",map_location="cpu",weights_only=True)
    assert state["encoder"]=="ae4d8abf9434cba7"
    net=model()
    net.load_state_dict(state["weights"])
    assert all(torch.isfinite(x).all() for x in [*net.parameters(),state["mu"],state["sd"]])
    assert (state["sd"]>0).all()
    data=json.loads((OUT/"span.json").read_text())
    rows=data["validation"]
    print(data["train"],"training instances. Counts: n, first, lexical, MaxSim, learned")
    for name,subset in [("pooled",rows),("exact",[r for r in rows if r["strength"]==2]),
                        ("M1",[r for r in rows if r["name"]=="m1"]),("M6",[r for r in rows if r["name"]=="m6"])]:
        if subset:
            print(name,report(subset))

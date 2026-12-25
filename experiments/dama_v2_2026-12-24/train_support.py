"""One GPU per generated corpus during preparation, then one per matched arm."""
import json
import os
from pathlib import Path
import sys


def prepare(name):
    import build_rows
    from dama_model.fast import ColBERT
    encoder=ColBERT("cuda",Path("B/colbert"))
    if encoder.fingerprint()!="ae4d8abf9434cba7":
        raise ValueError("wrong Stage 1B encoder")
    result=build_rows.build(name,"cuda",cb=encoder,extra_sets={name:name})
    assert len(result["rows"])=={"m1":12173,"m6":19359}[name]


def train(arm):
    import train_fast as t
    from support_loss import support_loss
    from dama_model.fast import FastNet
    import torch
    import zlib
    original=t.F.loss_fn
    if arm in ("sessions","within"):
        from session_loss import session_loss
        distill=t.F.distill_loss
        def objective(logits,rows,device):
            return distill(logits,rows,device)+.2*session_loss(logits,rows,arm=="within")
        t.F.distill_loss=objective
    if arm=="support":
        def objective(logits,labels,mask,**kw):
            return original(logits,labels,mask,**kw)+0.2*support_loss(logits,labels,mask)
        t.F.loss_fn=objective
    sys.argv=["train_fast","--tag",arm,"--device","cuda","--epochs","4","--sets","m6,m1",
              "--teacher","teacher_*of2.jsonl","--distill","1","--min-teacher-cov","0.85"]
    t.main()
    model=t.CACHE/f"fastnet_{arm}"
    report=json.loads((model/"fastnet.json").read_text())
    assert report["distill_coverage"]["overall"]["matched_questions"]==31532
    assert report["colbert_sha"]=="ae4d8abf9434cba7"
    net=FastNet(d=128,layers=2,dim=128)
    net.load_state_dict(torch.load(model/"fastnet.pt",map_location="cpu",weights_only=True))
    assert t.F.fastnet_sha(net.state_dict())==report["fastnet_sha"]
    net.to("cuda")
    results=[]
    for name in ("m6","m1","lme_dev"):
        data=t.load(name)
        rows=[r for r in data["rows"] if name=="lme_dev" or zlib.crc32(r["hid"].encode())%20==0]
        scores=t.predict(net,rows,data["line_means"],"cuda")
        assert len(scores)==len(rows)
        for r in rows:
            results.append(dict(kind=r["kind"],cross=len({str(d).split(":")[0] for d in r["evidence"]})>1,dataset=name,qid=r["qid"],hid=r["hid"],n=len(set(r["evidence"])),
                                complete=t.covered(r,scores[r["qid"]])))
    assert len(results)==1648+218
    report.update(session_weight=.2 if arm in ("sessions","within") else 0,seed=13,margin_weight=0.2 if arm=="support" else 0,held_out=results)
    (model/"validation.json").write_text(json.dumps(report))


if __name__=="__main__":
    import torch
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
    if sys.argv[1] in ("m1","m6"):
        prepare(sys.argv[1])
    else:
        train(sys.argv[1])

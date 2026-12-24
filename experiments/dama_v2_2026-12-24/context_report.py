"""Paired comparisons on exactly the original anchored rows."""
import json
from pathlib import Path
import torch
from span_rank import model
from span_report import report

ROOT=Path(__file__).resolve().parent


def compare(previous,current,generated):
    delta=[]
    for a,b in zip(previous,current,strict=True):
        assert {k:v for k,v in a.items() if k!="learned"}=={k:v for k,v in b.items() if k!="learned"}
        delta.append(dict(b,maxsim=a["learned"]))
    return report(delta,generated)["vs_maxsim_ci"]


if __name__=="__main__":
    old=json.loads((ROOT/"out_span/span.json").read_text())
    for label in ("context","augmented"):
        state=torch.load(ROOT/"out_context"/(label+".pt"),map_location="cpu",weights_only=True)
        assert state["encoder"]=="ae4d8abf9434cba7"
        net=model(24)
        net.load_state_dict(state["weights"])
        assert all(torch.isfinite(x).all() for x in [*net.parameters(),state["mu"],state["sd"]])
        assert (state["sd"]>0).all()
        data=json.loads((ROOT/"out_context"/(label+".json")).read_text())
        assert data["train"]-data["pseudo"]==old["train"]
        rows=data["validation"]
        print(label,data["train"],data["pseudo"],report(rows),"vs span",compare(old["validation"],rows,True))
        path=ROOT/"out_context_dev"/(label+".json")
        if path.exists():
            prior=json.loads((ROOT/"out_transfer/transfer.json").read_text())
            dev=json.loads(path.read_text())
            compare(prior,dev,False)
            for bench in ("lme","beam"):
                subset=[r for r in dev if r["bench"]==bench]
                print(bench,report(subset,False),"vs span",compare(
                    [r for r in prior if r["bench"]==bench],subset,False))

    if all((ROOT/"out_context_dev"/(k+".json")).exists() for k in ("context","augmented")):
        variants=[json.loads((ROOT/"out_context_dev"/(k+".json")).read_text())
                  for k in ("context","augmented")]
        for bench in ("lme","beam"):
            aligned=[(a["maxsim"],a["learned"],b["learned"],c["learned"])
                     for a,b,c in zip(prior,*variants,strict=True) if a["bench"]==bench]
            print(bench,"oracle original pair",sum(any(r[:2]) for r in aligned),
                  "all four",sum(any(r) for r in aligned),"all miss",sum(not any(r) for r in aligned))

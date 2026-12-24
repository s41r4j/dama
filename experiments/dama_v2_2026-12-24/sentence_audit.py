"""Reconcile all prior decisions before evaluating two-sentence packets."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from span_report import report


def choices(scores,similarity):
    if len(scores)!=len(similarity) or len(scores)<2:
        raise ValueError("need aligned sentence scores")
    order=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    best=order[0]
    adjacent=next(i for i in order if abs(i-best)==1)
    other=max((i for i in order if i!=best),key=similarity.__getitem__)
    return dict(single=[best],ranked=sorted(order[:2]),neighbor=sorted([best,adjacent]),
                cross=sorted([best,other]))


def load():
    root=Path(__file__).resolve().parent
    def read(name):
        return json.loads((root/name).read_text())
    rows=read("out_audit/audit.json")
    old=[read(p) for p in ("out_transfer/transfer.json","out_context_dev/context.json",
                          "out_context_dev/augmented.json")]
    for r,a,b,c in zip(rows,*old,strict=True):
        assert all(r[k]==v for k,v in a.items())
        for prior in (b,c):
            assert all(prior[k]==v for k,v in a.items() if k!="learned")
        assert r["n"]==len(r["lengths"])==len(r["scores"])==len(r["similarity"])
        assert 0<=r["target"]<r["n"] and np.isfinite(r["scores"]+r["similarity"]).all()
        assert (np.argmax(r["scores"])==r["target"])==a["learned"]
        assert (np.argmax(r["similarity"])==r["target"])==a["maxsim"]
        r["miss"]=not any([a["maxsim"],a["learned"],b["learned"],c["learned"]])
        r["picks"]=choices(r["scores"],r["similarity"])
    return rows


def summarize(rows):
    failures=[r for r in rows if r["miss"]]
    print("misses",len(failures),"questions",len({r["qid"] for r in failures}),
          "exact",sum(r["strength"]==2 for r in failures),
          "multi-citation",sum(r["evidence_count"]>1 for r in failures),
          "types",Counter(r["category"] for r in failures))
    for key in rows[0]["picks"]:
        def hit(r):
            return r["target"] in r["picks"][key]
        paired=[dict(r,learned=hit(r),maxsim=r["target"] in r["picks"]["ranked"]) for r in rows]
        chars=[sum(r["lengths"][i] for i in r["picks"][key])+len(r["picks"][key])-1 for r in rows]
        print(key,sum(map(hit,rows)),sum(map(hit,failures)),round(np.mean(chars),1),
              "vs ranked",report(paired,False)["vs_maxsim_ci"])


if __name__=="__main__":
    data=load()
    for bench,n,miss in [("lme",126,11),("beam",113,35)]:
        rows=[r for r in data if r["bench"]==bench]
        assert len(rows)==n and sum(r["miss"] for r in rows)==miss
        print(bench)
        summarize(rows)

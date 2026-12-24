"""Plan a single reader pass over changed, uncached dev prompts across CPU jobs."""
from collections import defaultdict
import json
from reserve_accuracy import ROOT, judgment_cache, validate, fingerprint
from contention_report import audit


def plan():
    concurrent=json.loads((ROOT/"out_contention/contention.json").read_text())
    audit(concurrent)
    reverse=json.loads((ROOT/"out_contention_reverse/reverse.json").read_text())
    audit(reverse,True)
    assert concurrent["host"]!=reverse["host"]
    branches={}
    for r in concurrent["rows"]+reverse["rows"]:
        k=r["bench"],r["qid"],r["degraded"]
        assert branches.setdefault(k,r["packet"])==r["packet"]
    _,key,scores,_,_,_=judgment_cache()
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            assert scores.setdefault(fingerprint(b,r),r["score"])==r["score"]
    pending={}
    result={}
    for i in (0,1,"concurrent","reverse"):
        run=reverse if i=="reverse" else concurrent if i=="concurrent" else json.loads((ROOT/f"out_expiry_{i}/expiry.json").read_text())
        if isinstance(i,int):
            assert run["replica"]==i
        pairs=defaultdict(dict)
        for r in run["rows"]:
            b=r["bench"]
            pairs[b,r["qid"]][r["policy"]]=key(b,r)
        assert len(pairs)==(820 if isinstance(i,str) else 1048)
        for p in (("expiry","yield") if isinstance(i,str) else ("expiry",)):
            lo=hi=changed=0
            missing=set()
            for (b,q),v in pairs.items():
                a,c=v["base"],v[p]
                if a==c:
                    continue
                changed+=1
                for arm in ("base",p):
                    h=v[arm]
                    if h not in scores:
                        missing.add(h)
                        pending.setdefault(h,[i,b,q,arm,h])
                lo+=scores.get(c,0)-scores.get(a,1)
                hi+=scores.get(c,1)-scores.get(a,0)
            result[f"{i}_{p}"]=dict(changed=changed,missing=len(missing),
                bounds_pp=[round(100*x/len(pairs),4) for x in (lo,hi)])
        if i==1:
            assert len(pending)==90
    return dict(comparisons=result,unique_missing=len(pending),manifest=list(pending.values()))


if __name__=="__main__":
    print(json.dumps(plan(),indent=2))

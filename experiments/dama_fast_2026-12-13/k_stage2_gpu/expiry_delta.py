"""Bound paired dev score changes using exact prior judgments, without inference."""
from expiry_report import ROOT, judgment_cache, validate, fingerprint, json, defaultdict

def bounds():
    _,key,scores,_,_,_=judgment_cache()
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            scores[fingerprint(b,r)]=r["score"]
    pending={}
    result=[]
    for i in (0,1):
        pairs=defaultdict(dict)
        for r in json.loads((ROOT/f"out_expiry_{i}/expiry.json").read_text())["rows"]:
            b=r["bench"]
            pairs[b,r["qid"]][r["policy"]]=key(b,r)
        assert len(pairs)==1048
        lo=hi=0
        for (b,q),v in pairs.items():
            a,c=v["base"],v["expiry"]
            if a==c:
                continue
            for p,h in v.items():
                if h not in scores:
                    pending.setdefault(h,(i,b,q,p,h))
            lo+=scores.get(c,0)-scores.get(a,1)
            hi+=scores.get(c,1)-scores.get(a,0)
        result.append([100*lo/len(pairs),100*hi/len(pairs)])
    return dict(delta_bounds_pp=result,unique_missing=len(pending),
                by_benchmark={b:sum(x[1]==b for x in pending.values()) for b in ("beam","lme","locomo")})

if __name__=="__main__":
    print(json.dumps(bounds(),indent=2))

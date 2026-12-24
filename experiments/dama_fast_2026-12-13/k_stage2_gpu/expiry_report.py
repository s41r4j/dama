"""Audit actual selector-worker wall time after return. Excludes independent query threads."""
from collections import defaultdict
import json
from reserve_report import ROOT, report, metrics
from reserve_accuracy import judgment_cache, validate, fingerprint


def worker_stats(rows):
    after=[]
    expired=0
    follow=[]
    prior=None
    for r in rows:
        t=r["trace"]
        assert t["returned"]>=t["begin"]
        assert ("start" in t)==("end" in t)
        if "end" in t:
            assert t["end"]>=t["start"]>=t["begin"]
            spill=max(0,t["end"]-max(t["start"],t["returned"]))*1000
            if spill:
                assert r["degraded"]
                after.append(spill)
        else:
            assert r["degraded"]
        if t.get("expired"):
            assert r["degraded"]
            expired+=1
        if prior and prior["hid"]==r["hid"] and prior["degraded"]:
            follow.append(r)
        prior=r
    return dict(early_exit=expired,after_return=len(after),after_return_ms=round(sum(after),3),
                longest_ms=round(max(after,default=0),3),after_fallback=metrics(follow) if len(follow)>1 else None)


def analyze(runs):
    assert len(runs)==2
    _,key,scores,_,_,_=judgment_cache()
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            scores[fingerprint(b,r)]=r["score"]
    branches={}
    order={}
    results=[]
    for i,run in enumerate(runs):
        assert run["replica"]==i
        result=report(run,("base","expiry"))
        pairs=defaultdict(dict)
        for r in run["rows"]:
            q=r["bench"],r["qid"]
            p=r["policy"]
            assert order.setdefault((q,p),r["position"]^i)==r["position"]^i
            data=tuple(r[f] for f in ("ids","packet","rendered_tokens","budget_tokens","evidence_all"))
            assert branches.setdefault((q,r["degraded"]),data)==data
            assert r["rendered_tokens"]<=1500
            pairs[q][p]=key(q[0],r)
        for p in ("base","expiry"):
            arm=[r for r in run["rows"] if r["policy"]==p]
            result[p]["worker"]=worker_stats(arm)
            result[p]["unjudged"]=sum(v[p] not in scores for v in pairs.values())
        result["unique_missing"]=len({h for v in pairs.values() for h in v.values()}-scores.keys())
        result["missing_for_paired_delta"]=len({h for v in pairs.values() if v["base"]!=v["expiry"]
                                                for h in v.values()}-scores.keys())
        results.append(result)
    return dict(distinct_hosts=len({r["host"] for r in runs}),branches=len(branches),replicas=results)


if __name__=="__main__":
    print(json.dumps(analyze([json.loads((ROOT/f"out_expiry_{i}/expiry.json").read_text())
                              for i in (0,1)]),indent=2))

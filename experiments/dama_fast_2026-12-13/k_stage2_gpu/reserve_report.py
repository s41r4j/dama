"""Audit paired dev reads and count exact reader inputs still requiring inference."""
import json
from collections import defaultdict
from compact_report import ROOT, judgment_cache, percentile


def metrics(rows):
    times = [r["ms"] for r in rows]
    remainder=[r["ms"]-sum(r["stages"].values()) for r in rows]
    return dict(max_ms=round(max(times),3),remainder_p95=percentile(remainder,95),
                remainder_p99=percentile(remainder,99),remainder_max=round(max(remainder),3),
                n=len(rows), p50=percentile(times,50), p95=percentile(times,95),
                p99=percentile(times,99), late=sum(t>100 for t in times),
                fallback=sum(r["degraded"] for r in rows),
                over=sum(r["rendered_tokens"]>1500 for r in rows),
                complete=sum(r["evidence_all"] is True for r in rows),
                annotated=sum(r["evidence_all"] is not None for r in rows))


def report(run, arms=("10ms","5ms")):
    old, key, scores, _, expected, _ = judgment_cache()
    assert set(expected)<=scores.keys()
    ref = {(b,q):r for (b,q,p),r in old.items() if p=="adaptive"}
    assert len(ref)==1048 and run["compact_ids"]
    assert run["model"]==json.loads((ROOT/"out_matched_22/matched.json").read_text())["model"]
    pairs = {a:{} for a in arms}
    pending = {a:set() for a in arms}
    for r in run["rows"]:
        a,b,q = r["policy"],r["bench"],r["qid"]
        k = (b,q)
        assert k not in pairs[a] and r["position"] in (0,1)
        assert all(ref[k][f]==r[f] for f in ("question","rules","hid"))
        assert 0<r["budget_tokens"]<=1500 and r["ms"]>=0
        digest = key(b,r)
        if digest not in scores:
            pending[a].add(digest)
        pairs[a][k] = r
    left,right = pairs.values()
    assert left.keys()==right.keys()==ref.keys()
    if arms==("10ms","5ms"):
        prep = run["preparation"]
        scopes = {(r["bench"],r["hid"]) for r in left.values()}
        assert len(prep)==2*len(scopes)
        for a in arms:
            assert {(r["bench"],r["hid"]) for r in prep if r["policy"]==a}==scopes
    changes = defaultdict(int)
    needed = set()
    for k,x in left.items():
        y = right[k]
        assert x["position"]+y["position"]==1
        if x["degraded"]==y["degraded"]:
            assert all(x[f]==y[f] for f in ("ids","packet","rendered_tokens","budget_tokens","evidence_all"))
        for field,u,v in (("fallback",x["degraded"],y["degraded"]),
                          ("late",x["ms"]>100,y["ms"]>100),
                          ("complete",x["evidence_all"],y["evidence_all"])):
            assert (u is None)==(v is None)
            if u!=v:
                changes[field+("_gained" if v else "_lost")]+=1
        if x["packet"]!=y["packet"]:
            changes["changed_inputs"]+=1
            for r in (x,y):
                digest=key(k[0],r)
                if digest not in scores:
                    needed.add(digest)
    result=dict(second_vs_first=dict(changes), unique_missing=len(set.union(*pending.values())),
                missing_for_paired_delta=len(needed))
    result.update(peak_mib=round(run["peak_kib"]/1024,1),affinity=run["affinity"],
                  preparation_seconds=round(sum(r["prep_ms"] for r in run["preparation"])/1000,2))
    for a,rows in pairs.items():
        groups=defaultdict(list)
        for r in rows.values():
            groups["all"].append(r)
            groups["position_"+str(r["position"])].append(r)
            bench=r["hid"].split(":")[0] if r["bench"]=="beam" else r["bench"]
            groups[bench].append(r)
            groups[bench+"_position_"+str(r["position"])].append(r)
        result[a]={g:metrics(v) for g,v in groups.items()}
        result[a]["unjudged"]=len(pending[a])
    return result


if __name__=="__main__":
    print(json.dumps(report(json.loads((ROOT/"out_reserve_23/reserve.json").read_text())),indent=2))

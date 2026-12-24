"""Check timing, packet parity and exact cached score bounds for one vs two GTE threads."""
from collections import defaultdict
from contention_report import measure
from compact_report import percentile
from factorial_pairs import ROOT,json,judgment_cache,validate,fingerprint


def cache():
    _,key,scores,_,_,_=judgment_cache()
    for prefix,name,count in (("reserve_reader_23","reserve",93),("factorial_reader","contention",449)):
        before=len(scores)
        for b in ("lme","locomo","beam"):
            for r in json.loads((ROOT/f"out_{prefix}/{name}_{b}_complete.json").read_text()):
                validate(b,r)
                assert r["answer"].strip() and not r.get("judge_unparsed")
                scores[fingerprint(b,r)]=r["score"]
        assert len(scores)==before+count
    return key,scores


def timing(rows):
    query=[1000*(t["qend"]-t["qstart"]) for t in (r["trace"] for r in rows) if "qend" in t]
    return dict(**measure(rows),query_p50=percentile(query,50),query_p95=percentile(query,95))


def report():
    key,scores=cache()
    prior=json.loads((ROOT/"out_contention/contention.json").read_text())
    ref={(r["bench"],r["qid"]):r for r in prior["rows"] if r["policy"]=="expiry"}
    assert len(ref)==820
    branches={}
    def check(r):
        k=r["bench"],r["qid"],r["degraded"]
        data=[r[f] for f in ("ids","packet","evidence_all","budget_tokens","rendered_tokens")]
        assert branches.setdefault(k,data)==data
    for r in prior["rows"]:
        check(r)
    results=[]
    hosts=set()
    missing={}
    for n in (0,1):
        data=json.loads((ROOT/f"out_threads_{n}/threads_{n}.json").read_text())
        assert data["replica"]==n and data["affinity"]==4 and data["model"]==prior["model"]
        hosts.add(data["host"])
        groups=defaultdict(list)
        pairs=defaultdict(dict)
        for r in data["rows"]:
            b,q,p=r["bench"],r["qid"],r["policy"]
            orig=ref[b,q]
            assert all(orig[f]==r[f] for f in ("question","hid","rules","lane"))
            block,rep=r["block"].rsplit("-",1)
            assert block==orig["block"] and rep in ("0","1")
            assert r["position"] in (0,1)
            assert p==("two","one")[(int(block.split("-")[-1])+int(rep)+n+r["position"])%2]
            assert 0<r["budget_tokens"]<=1500 and 0<r["rendered_tokens"]<=1500
            check(r)
            assert p not in pairs[b,q,rep]
            pairs[b,q,rep][p]=key(b,r)
            groups["all"].append(r)
            groups[block.split("-")[0]].append(r)
            groups["repeat"+rep].append(r)
        assert len(pairs)==1640 and len(data["rows"])==3280
        summary={g:{p:timing([r for r in items if r["policy"]==p]) for p in ("two","one")}
                 for g,items in groups.items()}
        lo=hi=changed=0
        unknown=set()
        for (b,q,rep),v in pairs.items():
            a,c=v["two"],v["one"]
            if a==c:
                continue
            changed+=1
            for p,h in v.items():
                if h not in scores:
                    unknown.add(h)
                    missing.setdefault(h,[n,b,q,p,rep,h])
            lo+=scores.get(c,0)-scores.get(a,1)
            hi+=scores.get(c,1)-scores.get(a,0)
        summary["paired"]=dict(changed=changed,uncached=len(unknown),
            delta_bounds_pp=[round(100*x/len(pairs),4) for x in (lo,hi)])
        results.append(summary)
    assert len(hosts)==2
    return dict(replicas=results,branches=len(branches),unique_missing=len(missing),manifest=list(missing.values()))


if __name__=="__main__":
    print(json.dumps(report(),indent=2))

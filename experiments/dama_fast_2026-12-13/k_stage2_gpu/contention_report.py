"""Check the paired histories, separate thread elapsed times, and count reader misses."""
from collections import defaultdict
import json
from itertools import permutations
from reserve_report import ROOT, metrics
from reserve_accuracy import judgment_cache, validate, fingerprint

ARMS=("base","expiry","yield")


def measure(rows):
    spans=defaultdict(list)
    after=dict(q=0.,s=0.)
    overlapping=0
    for r in rows:
        t=r["trace"]
        spans[r["block"],r["lane"]].append((t["begin"],t["returned"]))
        assert t["returned"]>=t["begin"]
        assert abs(1000*(t["returned"]-t["begin"])-r["ms"])<1e-6
        for k in after:
            if k+"queued" not in t:
                assert k+"start" not in t and k+"end" not in t
                if k=="s":
                    assert r["degraded"]
            elif not t.get(k+"cancelled"):
                a,z=t[k+"start"],t[k+"end"]
                assert t["begin"]<=t[k+"queued"]<=a<=z
                after[k]+=1000*max(0,z-max(t["returned"],a))
    duration=0
    for block in {b for b,_ in spans}:
        x,y=[spans[block,j] for j in (0,1)]
        assert x and y
        duration+=max(x[-1][1],y[-1][1])-min(x[0][0],y[0][0])
        for left,right in ((x,y),(y,x)):
            assert all(a[1]<=b[0] for a,b in zip(left,left[1:]))
            overlapping+=sum(any(a<d and b>c for c,d in right) for a,b in left)
    return dict(**metrics(rows),reads_per_s=round(len(rows)/duration,2),overlap=overlapping,
        query_after_ms=round(after["q"],2),selector_after_ms=round(after["s"],2),
        parallel_submissions=sum("qqueued" in r["trace"] for r in rows))


def audit(run, reverse=False):
    ref=json.loads((ROOT/"out_expiry_0/expiry.json").read_text())
    assert run["model"]==ref["model"]
    lookup={(r["bench"],r["qid"]):r for r in ref["rows"] if r["policy"]=="base"}
    # Pair by question count then history ID, dropping the final odd history.
    sizes=defaultdict(lambda:defaultdict(int))
    for (b,_),r in lookup.items():
        if b!="lme":
            sizes[r["hid"].split(":")[0] if b=="beam" else b][r["hid"]]+=1
    selected={}
    for group,counts in sizes.items():
        ids=sorted(counts,key=lambda h:(counts[h],h))
        for i,h in enumerate(ids[:2*(len(ids)//2)]):
            selected[h]=(f"{group}-{i//2}",i%2)
    expected={k for k,r in lookup.items() if k[0]!="lme" and r["hid"] in selected}
    assert len(expected)==820
    _,key,scores,_,_,_=judgment_cache()
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            h=fingerprint(b,r)
            assert scores.setdefault(h,r["score"])==r["score"]
    pairs=defaultdict(dict)
    branches={}
    for r in ref["rows"]+run["rows"]:
        k=(r["bench"],r["qid"])
        data=[r[f] for f in ("packet","ids","evidence_all","rendered_tokens","budget_tokens")]
        assert branches.setdefault((k,r["degraded"]),data)==data
    for r in run["rows"]:
        k=(r["bench"],r["qid"])
        p=r["policy"]
        assert p in ARMS and p not in pairs[k]
        assert all(r[f]==lookup[k][f] for f in ("question","hid","rules"))
        assert 0<r["budget_tokens"]<=1500 and 0<r["rendered_tokens"]<=1500
        assert selected[r["hid"]]==(r["block"],r["lane"])
        assert list(permutations(ARMS))[int(r["block"].split("-")[-1])%6][2-r["position"] if reverse else r["position"]]==p
        pairs[k][p]=key(k[0],r)
    assert pairs.keys()==expected and all(len(v)==3 for v in pairs.values())
    result=dict(affinity=run["affinity"],peak_mib=round(run["peak_kib"]/1024))
    for p in ARMS:
        arm=[r for r in run["rows"] if r["policy"]==p]
        result[p]=measure(arm)
        result[p]["groups"]={s:measure([r for r in arm if r["block"].startswith(s)])
                             for s in ("beam100K","beam500K","locomo")}
        result[p]["changed_vs_base"]=sum(v["base"]!=v[p] for v in pairs.values())
    result["paired_missing"]=len({h for v in pairs.values() if len(set(v.values()))>1
                                  for h in v.values()}-scores.keys())
    return result


if __name__=="__main__":
    import sys
    reverse="--reverse" in sys.argv
    path=ROOT/("out_contention_reverse/reverse.json" if reverse else "out_contention/contention.json")
    print(json.dumps(audit(json.loads(path.read_text()),reverse),indent=2))

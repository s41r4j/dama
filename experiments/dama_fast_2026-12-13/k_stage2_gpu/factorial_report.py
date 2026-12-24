"""Audit the four-policy LoCoMo crossover. Repeats are timing samples, not new questions."""
from collections import Counter,defaultdict
import json
from contention_report import ROOT,measure,metrics

ARMS=("base","expiry","quiet","yield")


def detail(rows):
    if len(rows)<2:
        return {"n":len(rows)}
    return dict(**metrics(rows),slot_misses=sum("qqueued" not in r["trace"] for r in rows),
                query_late=sum(t.get("qend",0)>t["returned"] for t in (r["trace"] for r in rows)))


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["block"],r["lane"]].append(r)
    overlap,tail,gap=[],[],[]
    for r in rows:
        other=groups[r["block"],1-r["lane"]]
        a,z=r["trace"]["begin"],r["trace"]["returned"]
        if a>=other[-1]["trace"]["returned"]:
            tail.append(r)
        elif any(t["begin"]<z and t["returned"]>a for t in (x["trace"] for x in other)):
            overlap.append(r)
        else:
            gap.append(r)
    out=measure(rows)
    assert len(overlap)==out["overlap"] and len(rows)==1200
    out.update(overlapping=detail(overlap),tail=detail(tail),gap=detail(gap),
               missed=detail([r for r in rows if "qqueued" not in r["trace"]]),
               by_position=[detail([r for r in rows if r["position"]==i]) for i in range(4)],
               by_repeat=[detail([r for r in rows if r["block"].endswith("-"+str(i))]) for i in range(4)])
    return out


def audit():
    prior=json.loads((ROOT/"out_contention/contention.json").read_text())
    reference={r["qid"]:r for r in prior["rows"] if r["bench"]=="locomo" and r["policy"]=="base"}
    assert len(reference)==300
    branches={}
    def branch(r):
        k=r["qid"],r["degraded"]
        value=[r[f] for f in ("packet","ids","rendered_tokens","budget_tokens","evidence_all")]
        assert branches.setdefault(k,value)==value
    for r in prior["rows"]:
        if r["bench"]=="locomo":
            branch(r)
    hosts=set()
    results=[]
    for n in (0,1):
        run=json.loads((ROOT/f"out_factorial_{n}/factorial_{n}.json").read_text())
        assert run["model"]==prior["model"] and run["replica"]==n and run["affinity"]==4
        hosts.add(run["host"])
        rows=run["rows"]
        assert len(rows)==4800
        seen=set()
        positions=Counter()
        for r in rows:
            q,p=r["qid"],r["policy"]
            ref=reference[q]
            assert all(r[f]==ref[f] for f in ("bench","question","hid","rules","lane"))
            block,repeat=r["block"].rsplit("-",1)
            assert block==ref["block"] and repeat in "0123" and len(repeat)==1
            assert (q,p,repeat) not in seen
            seen.add((q,p,repeat))
            pos=r["position"]
            assert 0<=pos<=3
            offset=(0,1,3,2)[3-pos if n else pos]
            assert p==ARMS[(int(repeat)+int(block[-1])+offset)%4]
            positions[q,p,pos]+=1
            assert 0<r["rendered_tokens"]<=1500 and 0<r["budget_tokens"]<=1500
            branch(r)
        assert len(positions)==4800
        results.append({p:summarize([r for r in rows if r["policy"]==p]) for p in ARMS})
    assert len(hosts)==2
    return dict(hosts=len(hosts),branches=len(branches),replicas=results)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

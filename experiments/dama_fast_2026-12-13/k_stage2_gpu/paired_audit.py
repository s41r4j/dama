"""Exploratory dev-only paired bootstrap and prompt-change breakdown."""
from collections import defaultdict
import contextlib
import io
import json
import random
from statistics import mean
from compare import HERE, BASELINES, FROZEN, scored_rows
import matched_report
import cross_report


def main():
    rows = {}
    with contextlib.redirect_stdout(io.StringIO()):
        assert not matched_report.report(HERE.parent/"out_matched_22/matched.json", paired_rows=rows)
        assert not cross_report.report(HERE.parent/"out_cross_22/matched.json", paired_rows=rows)
    assert len(rows)==2096
    strata = {}
    changes = defaultdict(list)
    for b, paths in BASELINES.items():
        ids=set(json.loads((FROZEN/f"{b}_qids.json").read_text()))
        fields=("jq_score","jl_score") if b=="beam" else ("qwen_label","llama_label")
        ref=scored_rows((json.loads(s) for p in paths for s in p.read_text().splitlines()),ids,fields)
        h=defaultdict(list)
        for q in sorted(ids):
            a,c=rows[b,q,"adaptive"],rows[b,q,"off"]
            assert a["hid"]==c["hid"] and a["question"]==c["question"]
            assert a["question"].split()==ref[q][0]["question"].split()
            delta=a["score"]-c["score"]
            h[a["hid"].removesuffix("_abs")].append((delta,a["score"]-ref[q][1]))
            key=("packet" if a["packet"]!=c["packet"] else "")+(" rules" if a["rules"]!=c["rules"] else "")
            if not key:
                assert delta==0
            if a["degraded"]!=c["degraded"]:
                key+=" fallback switched"
            changes[b+" "+(key.strip() or "same")].append(delta)
        strata[b]=[(len(v),sum(x for x,y in v),sum(y for x,y in v)) for v in h.values()]
    for key,v in sorted(changes.items()):
        print(key,len(v),"credit delta",round(sum(v),4))
    rng=random.Random(20261223)
    def summary(groups):
        n,x,y=map(sum,zip(*groups))
        return 100*x/n,100*y/n
    observed=summary([g for s in strata.values() for g in s])
    sims=[summary([g for s in strata.values() for g in rng.choices(s,k=len(s))]) for _ in range(10000)]
    for i,name in enumerate(("off","v1")):
        values=sorted(x[i] for x in sims)
        print("adaptive minus",name,"pp",round(observed[i],3),"95% interval",round(values[249],3),round(values[9749],3))

if __name__=="__main__":
    main()

"""Check both replications and measure exact counting savings, including prep."""
import json
from statistics import mean
from reserve_report import ROOT,report,metrics
from reserve_accuracy import judgment_cache, validate, fingerprint


def summarize(runs):
    assert len(runs)==2 and runs[0]["host"]!=runs[1]["host"]
    _,key_for,scores,_,_,_=judgment_cache()
    for bench in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{bench}_complete.json").read_text()):
            validate(bench,r)
            scores[fingerprint(bench,r)]=r["score"]
    canonical={}
    order={}
    results=[]
    for i,run in enumerate(runs):
        assert run["replica"]==i
        summary=report(run,("base","counted"))
        rows={"base":{},"counted":{}}
        prep={p:{} for p in rows}
        for item in run["preparation"]:
            group=prep[item["policy"]]
            key=item["bench"],item["hid"]
            assert key not in group
            group[key]=item
        assert prep["base"].keys()==prep["counted"].keys()
        for k,item in prep["base"].items():
            assert all(item[f]==prep["counted"][k][f] for f in ("lines","payload_bytes"))
        for r in run["rows"]:
            key=r["bench"],r["qid"]
            p=r["policy"]
            assert (r["bench"],r["hid"]) in prep[p]
            branch=key,r["degraded"]
            fields=tuple(r[f] for f in ("packet","rendered_tokens","ids","evidence_all","budget_tokens"))
            assert canonical.setdefault(branch,fields)==fields
            assert order.setdefault((key,p),r["position"]^i)==r["position"]^i
            assert r["rendered_tokens"]<=1500
            rows[p][key]=r
        missing=set()
        paired=set()
        for key,x in rows["base"].items():
            y=rows["counted"][key]
            a,b=key_for(key[0],x),key_for(key[0],y)
            for h in (a,b):
                if h not in scores:
                    missing.add(h)
                    if a!=b:
                        paired.add(h)
        summary.update(unique_missing=len(missing),missing_for_paired_delta=len(paired))
        def remainder(r):
            return r["ms"]-sum(r["stages"].values())
        same=[k for k,x in rows["base"].items() if x["degraded"]==rows["counted"][k]["degraded"]]
        for p,arm in rows.items():
            # The historical reserve report uses an older judgment cache.
            summary[p].pop("unjudged")
            summary[p]["matched"]=metrics([arm[k] for k in same])
            summary[p]["prep_s"]=sum(x["prep_ms"] for x in prep[p].values())/1000
        saving=mean(remainder(rows["base"][k])-remainder(rows["counted"][k]) for k in same)
        extra=summary["counted"]["prep_s"]-summary["base"]["prep_s"]
        summary.update(matched_mean_remainder_saved_ms=saving,extra_prep_s=extra,
                       estimated_reads_to_amortize=round(extra*1000/saving) if saving>0 else None)
        results.append(summary)
    return dict(unique_branches=len(canonical),replicas=results)


if __name__=="__main__":
    runs=[json.loads((ROOT/f"out_line_count_{i}/line_count.json").read_text()) for i in range(2)]
    print(json.dumps(summarize(runs),indent=2))

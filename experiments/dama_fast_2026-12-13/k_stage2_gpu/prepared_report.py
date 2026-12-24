"""Compare preparation and on-demand rendering at fixed selection policy and deadline."""
from collections import defaultdict
from statistics import median
import json
from compact_report import ROOT, percentile


def report():
    run=json.loads((ROOT/"out_prepared_23/prepared.json").read_text())
    original=json.loads((ROOT/"out_compact_live_23/compact_live.json").read_text())
    assert run["compact_ids"] and run["model"]==original["model"]
    ref={(r["bench"],r["qid"]):r for r in original["rows"]}
    assert len(ref)==1048
    by_policy={p:{} for p in ("live","prepared")}
    for r in run["rows"]:
        key=(r["bench"],r["qid"])
        rows=by_policy[r["policy"]]
        assert key not in rows and r["budget_tokens"]<=1500
        assert all(r[f]==ref[key][f] for f in ("question","hid","rules"))
        rows[key]=r
    live,cached=by_policy.values()
    assert live.keys()==cached.keys()==ref.keys()
    switches=0
    for k,a in live.items():
        b=cached[k]
        assert a["position"]+b["position"]==1
        if a["degraded"]!=b["degraded"]:
            switches+=1
        else:
            assert all(a[f]==b[f] for f in ("packet","ids","rendered_tokens","budget_tokens","evidence_all"))
    prep=run["preparation"]
    assert len(prep)==len({(r["bench"],r["hid"]) for r in prep})==len({(r["bench"],r["hid"]) for r in run["rows"]})
    result=dict(switches=switches,matched_decisions=1048-switches,preparation_seconds=round(sum(x["prep_ms"] for x in prep)/1000,2),
                lines=sum(x["lines"] for x in prep),total_payload_mib=round(sum(x["payload_bytes"] for x in prep)/2**20,2),
                largest_scope_mib=round(max(x["payload_bytes"] for x in prep)/2**20,2),
                peak_process_mib=round(run["peak_kib"]/1024,1))
    for policy,rows in by_policy.items():
        groups=defaultdict(list)
        for r in rows.values():
            groups["all"].append(r)
            groups["position_"+str(r["position"])].append(r)
            groups[r["hid"].split(":")[0] if r["bench"]=="beam" else r["bench"]].append(r)
        result[policy]={}
        for name,g in groups.items():
            times=[r["ms"] for r in g]
            remainder=[r["ms"]-sum(r["stages"].values()) for r in g]
            result[policy][name]=dict(n=len(g),p50=round(median(times),2),p95=percentile(times,95),
                remainder_p95=percentile(remainder,95),late=sum(t>100 for t in times),
                fallback=sum(r["degraded"] for r in g),over=sum(r["rendered_tokens"]>1500 for r in g),
                complete=sum(r["evidence_all"] is True for r in g),annotated=sum(r["evidence_all"] is not None for r in g))
    return result

if __name__=="__main__":
    print(json.dumps(report(),indent=2))

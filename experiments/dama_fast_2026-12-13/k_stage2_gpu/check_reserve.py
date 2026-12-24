"""Regression checks on saved dev outputs only."""
import json
from reserve_report import ROOT,report
from compact_report import judgment_cache

def check():
    saved=ROOT/"out_prepared_23"
    run=json.loads((saved/"prepared.json").read_text())
    prior=json.loads((saved/"report.json").read_text())
    result=report(run,("live","prepared"))
    for arm in ("live","prepared"):
        for group,values in prior[arm].items():
            for k,v in values.items():
                if k!="remainder_p95":
                    assert abs(result[arm][group][k]-v)<=(0.00501 if k=="p50" else 0)
    assert result["second_vs_first"]["changed_inputs"]==prior["switches"]
    _,key,scores,_,_,_=judgment_cache()
    rows=json.loads((ROOT/"out_compact_live_23/compact_live.json").read_text())["rows"]
    assert sum(key(r["bench"],r) not in scores for r in rows)==251
    known=next(r for r in rows if key(r["bench"],r) in scores)
    for f in ("rules","question","packet"):
        assert key(known["bench"],dict(known,**{f:known[f]+"!"})) not in scores
    print("Saved groups and 251 misses verified",result["unique_missing"],result["missing_for_paired_delta"])

if __name__=="__main__":
    check()

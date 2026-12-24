"""Score both timed dev arms with exact reuse and a history-clustered interval."""
import json
from statistics import mean
from compact_report import ROOT, judgment_cache, pooled
from matched_reader import fingerprint
from reserve_report import report


def validate(b,r):
    assert 0<r["rendered_tokens"]<=1500
    assert r["score"]==(r["qwen_label"]+r["llama_label"])/2
    for label in ("qwen_label","llama_label"):
        if b=="beam":
            assert 0<=r[label]<=1 and r[label+"_unparsed"]==0
        else:
            assert b in ("lme","locomo") and r[label] in (0,1)


def accuracy():
    run=json.loads((ROOT/"out_reserve_23/reserve.json").read_text())
    summary=report(run)
    old,key,scores,_,_,_=judgment_cache()
    needed={key(r["bench"],r) for r in run["rows"]}-scores.keys()
    assert len(needed)==summary["unique_missing"]==93
    for b in ("lme","beam","locomo"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            h=fingerprint(b,r)
            needed.remove(h)
            validate(b,r)
            scores[h]=r["score"]
    assert not needed
    rows={}
    for r in run["rows"]:
        b=r["bench"]
        rows.setdefault((b,r["qid"]),{})[r["policy"]]=scores[key(b,r)]
    result={}
    deltas=[]
    for (b,q),v in sorted(rows.items()):
        deltas.append((b,old[b,q,"adaptive"]["hid"].removesuffix("_abs"),v["5ms"]-v["10ms"]))
    for group in ("all","lme","locomo","beam"):
        both=[v for (b,q),v in rows.items() if group in ("all",b)]
        result[group]={p:round(100*mean(v[p] for v in both),4) for p in ("10ms","5ms")}
        result[group].update(n=len(both),better=sum(v["5ms"]>v["10ms"] for v in both),
                             worse=sum(v["5ms"]<v["10ms"] for v in both))
    result["5ms_minus_10ms"]=pooled(deltas)
    return result


if __name__=="__main__":
    print(json.dumps(accuracy(),indent=2))

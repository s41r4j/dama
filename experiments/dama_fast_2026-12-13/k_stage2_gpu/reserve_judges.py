"""Per-judge dev breakdown, with separate BEAM sizes and descriptive net credit."""
import json
from collections import defaultdict
from statistics import mean
from reserve_accuracy import ROOT, judgment_cache, fingerprint, validate, pooled


def breakdown():
    labels={}
    _,key,scores,_,_,_=judgment_cache(labels)
    assert scores.keys()==labels.keys()
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            h=fingerprint(b,r)
            assert h not in labels
            labels[h]=(r["qwen_label"],r["llama_label"])
    data=json.loads((ROOT/"out_reserve_23/reserve.json").read_text())
    pairs=defaultdict(dict)
    for r in data["rows"]:
        b=r["bench"]
        scope=r["hid"].removesuffix("_abs")
        group=scope.split(":")[0] if b=="beam" else b
        row=pairs[group,scope,r["qid"]]
        assert r["policy"] not in row
        row[r["policy"]]=labels[key(b,r)]
    assert len(pairs)==1048
    result={}
    for name in ("all","lme","locomo","beam100K","beam500K"):
        rows=[(b,h,v) for (b,h,q),v in sorted(pairs.items()) if name in ("all",b)]
        deltas=[(b,h,mean(v["5ms"])-mean(v["10ms"])) for b,h,v in rows]
        group=dict(n=len(rows),histories=len({(b,h) for b,h,_ in rows}),
                   net_credit=sum(d for _,_,d in deltas),**pooled(deltas))
        for i,judge in enumerate(("qwen","llama")):
            group[judge]={p:round(100*mean(v[p][i] for b,h,v in rows),4) for p in ("10ms","5ms")}
        result[name]=group
    return result


if __name__=="__main__":
    print(json.dumps(breakdown(),indent=2))

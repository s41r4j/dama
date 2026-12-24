"""Check packet stability and separate host variation from reserve changes on pinned dev."""
from collections import Counter
import json
from compact_report import ROOT, judgment_cache
from matched_reader import fingerprint
from reserve_accuracy import validate


def stability(with_reader=True):
    old,key,scores,_,_,_=judgment_cache()
    if with_reader:
        for b in ("lme","locomo","beam"):
            path=ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json"
            for r in json.loads(path.read_text()):
                digest=fingerprint(b,r)
                validate(b,r)
                assert digest not in scores
                scores[digest]=r["score"]
    runs={}
    observed={}
    for name,path in (("prior","out_prepared_23/prepared.json"),("current","out_reserve_23/reserve.json")):
        data=json.loads((ROOT/path).read_text())
        assert data["compact_ids"]
        for r in data["rows"]:
            b,q,p=r["bench"],r["qid"],r["policy"]
            assert all(old[b,q,"adaptive"][f]==r[f] for f in ("hid","rules","question"))
            k=b,q,r["degraded"]
            packet=(key(b,r),r["ids"],r["evidence_all"])
            assert observed.setdefault(k,packet)==packet
            rows=runs.setdefault((name,p),{})
            assert (b,q) not in rows
            rows[b,q]=r
    result={"distinct_question_branches":len(observed)}
    ref=runs["current","10ms"]
    for label,arm in (("previous_10ms",runs["prior","prepared"]),("current_5ms",runs["current","5ms"])):
        assert ref.keys()==arm.keys() and len(ref)==1048
        counts=Counter()
        for k,x in ref.items():
            y=arm[k]
            a,c=key(k[0],x),key(k[0],y)
            if a==c:
                continue
            counts["changed"]+=1
            counts["new_fallback" if y["degraded"] else "avoided_fallback"]+=1
            if a not in scores or c not in scores:
                counts["unknown"]+=1
                continue
            delta=scores[c]-scores[a]
            counts["better" if delta>0 else "worse" if delta<0 else "tie"]+=1
            if delta and x["evidence_all"] is not None and x["evidence_all"]==y["evidence_all"]:
                counts["score_changed_same_evidence_flag"]+=1
        result[label]=dict(counts)
    return result


if __name__=="__main__":
    print(json.dumps(stability(),indent=2))

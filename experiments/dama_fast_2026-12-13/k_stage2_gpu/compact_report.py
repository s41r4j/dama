"""Audit fresh timings and, when present, exact compact reader judgments on pinned dev only."""
from collections import defaultdict
from statistics import mean, quantiles
import json
import random
from compact_reader import compact_text
from cross_report import constant
from focused import focused_rules
from matched_reader import fingerprint
from fallback_audit import matched_rows, ROOT


def percentile(values, p):
    return round(quantiles(values, n=100, method="inclusive")[p-1], 3)


def summarize(rows):
    times = [r["ms"] for r in rows]
    return dict(n=len(rows),p50=percentile(times,50),p95=percentile(times,95),
                fallback=sum(r["degraded"] for r in rows),late=sum(t>100 for t in times),
                over=sum(r["rendered_tokens"]>1500 for r in rows),
                max_tokens=max(r["rendered_tokens"] for r in rows),
                complete=sum(r["evidence_all"] is True for r in rows),
                annotated=sum(r["evidence_all"] is not None for r in rows),
                identical=sum(r["identical"] for r in rows),
                fallback_switches=sum(r["switch"] for r in rows))


def pooled(deltas):
    # Stratify by benchmark, cluster by history, weight by question count.
    strata=defaultdict(lambda:defaultdict(list))
    for b,hid,d in deltas:
        strata[b][hid].append(d)
    clusters=[[(sum(v),len(v)) for v in s.values()] for s in strata.values()]
    rng=random.Random(20261223)
    samples=[]
    for _ in range(10000):
        values,counts=zip(*(h for s in clusters for h in rng.choices(s,k=len(s))))
        samples.append(100*sum(values)/sum(counts))
    samples.sort()
    return dict(delta_pp=round(100*mean(d for _,_,d in deltas),4),
                exploratory_ci=[round(samples[249],4),round(samples[9749],4)])


def judgment_cache(labels=None):
    def record(b,r):
        digest=fingerprint(b,r)
        assert scores.setdefault(digest,r["score"])==r["score"]
        if labels is not None:
            pair=(r["qwen_label"],r["llama_label"])
            assert labels.setdefault(digest,pair)==pair

    old=matched_rows()
    scores={}
    dates={}
    for b in ("lme","beam","locomo"):
        for row in json.loads((ROOT/f"out_kaggle_stage2/deadline_{b}_complete.json").read_text()):
            dates[b,row["qid"]]=row.get("date")
    def key(b,r):
        return fingerprint(b,dict(r,date=dates[b,r["qid"]]))
    # A different deadline can recreate older dev prompts outside the matched arms.
    defaults=constant("dama_model/memory.py","READER_RULES")
    expected_rules={"lme":defaults["assistant"], "locomo":defaults["two_people"],
                    "beam":constant("dmbm/beam.py","READER_SYSTEM")}
    for b,default in expected_rules.items():
        paths=[ROOT/f"out_kaggle_stage2/{prefix}{b}_complete.json" for prefix in ("normal_","deadline_")]
        if b=="lme":
            paths.extend(ROOT/"out_recovery"/f"recovery_{variant}_lme_complete.json" for variant in ("short","user"))
            paths.extend(ROOT/"out_focused"/f"{variant}_lme_complete.json" for variant in
                         ("adaptive_live","recovery_rank","recovery_focus","recovery_combined"))
        for path in paths:
            for r in json.loads(path.read_text()):
                assert r.get("date")==dates[b,r["qid"]]
                assert r["score"]==(r["qwen_label"]+r["llama_label"])/2
                if "rules" not in r:
                    r["rules"]=focused_rules(r["focus"]) if r.get("focus") else default
                record(b,r)
    if labels is not None:
        for b in ("lme","beam"):
            for r in json.loads((ROOT/f"out_matched_reader_22/matched_{b}_complete.json").read_text()):
                assert r["score"]==(r["qwen_label"]+r["llama_label"])/2
                record(b,r)
    targets={}
    for k,r in old.items():
        b,q,policy=k
        assert scores.setdefault(key(b,r),r["score"])==r["score"]
        if r["rendered_tokens"]>1500:
            targets[k]=key(b,dict(r,packet=compact_text(r)))
    expected=json.loads((ROOT/"k_compact_reader_23/compact_keys.json").read_text())
    assert sorted(targets.values())==expected and len(set(expected))==415
    result={"mapped":len(expected),"unique":len(set(expected))}
    reader=ROOT/"out_compact_reader_23"
    if reader.exists():
        missing=set(expected)
        for b in ("lme","beam","locomo"):
            for r in json.loads((reader/f"compact_{b}_complete.json").read_text()):
                digest=fingerprint(b,r)
                missing.remove(digest)
                assert 0<=r["score"]<=1 and r["score"]==(r["qwen_label"]+r["llama_label"])/2
                assert r["rendered_tokens"]<=1500
                record(b,r)
        assert not missing
    return old, key, scores, targets, expected, result


def audit():
    old, key, scores, targets, expected, result = judgment_cache()
    if (ROOT/"out_compact_reader_23").exists():
        for policy in ("off","adaptive"):
            paired=[]
            for k,r in sorted(old.items()):
                if k[2]!=policy:
                    continue
                value=scores[targets[k]] if k in targets else r["score"]
                paired.append((k[0],r["hid"].removesuffix("_abs"),value-r["score"]))
            result[policy+"_compact_minus_original"]=pooled(paired)
    live=json.loads((ROOT/"out_compact_live_23/compact_live.json").read_text())
    assert live["compact_ids"] and live["model"]==json.loads((ROOT/"out_matched_22/matched.json").read_text())["model"]
    seen=set()
    groups=defaultdict(list)
    pending=[]
    for r in live["rows"]:
        b,q=r["bench"],r["qid"]
        k=(b,q,"adaptive")
        assert k not in seen and r["policy"]=="adaptive" and r["budget_tokens"]<=1500
        seen.add(k)
        ref=old[k]
        assert all(r[x]==ref[x] for x in ("question","hid","rules"))
        r["switch"]=ref["degraded"]!=r["degraded"]
        digest=key(b,r)
        r["identical"]=digest==targets.get(k,key(b,ref))
        if not r["switch"]:
            assert r["identical"] and r["ids"]==ref["ids"] and r["evidence_all"]==ref["evidence_all"]
        if digest not in scores and digest not in expected:
            pending.append(digest)
        r["score"]=scores.get(digest)
        groups["all"].append(r)
        groups[r["hid"].split(":")[0] if b=="beam" else b].append(r)
    assert seen=={k for k in old if k[2]=="adaptive"}
    result.update(fresh={g:summarize(v) for g,v in groups.items()},
                  peak_mib=round(live["peak_kib"]/1024,1), affinity=live["affinity"],
                  additional_prompts=len(set(pending)))
    missing=sum(r["score"] is None for r in groups["all"])
    result["unjudged"]=missing
    if not missing:
        result["live_accuracy_pct"]={g:round(100*mean(r["score"] for r in v),4) for g,v in groups.items()}
    return result


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

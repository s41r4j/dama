"""Paired-only dev plan and exact dual-judge validation across six saved jobs."""
from collections import defaultdict
from statistics import mean
from contention_delta import plan, ROOT, json, judgment_cache, fingerprint, validate
from factorial_report import audit, ARMS


def runs():
    for i in (0,1):
        yield i,ROOT/f"out_expiry_{i}/expiry.json",("expiry",)
    yield "concurrent",ROOT/"out_contention/contention.json",("expiry","yield")
    yield "reverse",ROOT/"out_contention_reverse/reverse.json",("expiry","yield")
    for i in (0,1):
        yield f"factorial_{i}",ROOT/f"out_factorial_{i}/factorial_{i}.json",ARMS[1:]


def pairs(key):
    for source,path,policies in runs():
        groups=defaultdict(dict)
        for r in json.loads(path.read_text())["rows"]:
            b=r["bench"]
            repeat=r["block"].split("-")[-1] if str(source).startswith("factorial_") else ""
            k=b,r["hid"],r["qid"],repeat
            assert r["policy"] not in groups[k]
            groups[k][r["policy"]]=key(b,r)
        for p in policies:
            yield source,p,groups


def analyze(judged=False):
    audit()
    previous=plan()["manifest"]
    labels={}
    _,key,scores,_,_,_=judgment_cache(labels)
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_reserve_reader_23/reserve_{b}_complete.json").read_text()):
            validate(b,r)
            h=fingerprint(b,r)
            assert h not in scores
            labels[h]=r["qwen_label"],r["llama_label"]
            scores[h]=r["score"]
    assert scores.keys()==labels.keys()
    pending={}
    for source,p,groups in pairs(key):
        for (b,hid,q,rep),v in groups.items():
            if v["base"]==v[p]:
                continue
            for arm in ("base",p):
                h=v[arm]
                if h not in scores:
                    pending.setdefault(h,[source,b,q,arm+":"+rep if rep else arm,h])
    manifest=list(pending.values())
    assert manifest[:401]==previous and len(previous)==401
    if not judged:
        return manifest
    assert manifest==json.loads((ROOT/"k_factorial_reader/compact_keys.json").read_text())
    for b in ("lme","locomo","beam"):
        for r in json.loads((ROOT/f"out_factorial_reader/contention_{b}_complete.json").read_text()):
            h=fingerprint(b,r)
            assert r["answer"].strip() and not r.get("judge_unparsed")
            assert pending.pop(h)[1]==b and h not in labels
            validate(b,r)
            labels[h]=r["qwen_label"],r["llama_label"]
    assert not pending
    report={}
    for source,p,groups in pairs(key):
        deltas=defaultdict(list)
        for (b,hid,q,rep),v in groups.items():
            a,c=v["base"],v[p]
            d=(0,0) if a==c else tuple(y-x for x,y in zip(labels[a],labels[c]))
            for group in (("all",b,"history_"+hid) if b=="locomo" else ("all",b)):
                deltas[group].append(d)
        report[f"{source}_{p}"]={g:dict(n=len(ds),delta_pp=round(100*mean(map(mean,ds)),4),
            qwen_pp=round(100*mean(x for x,y in ds),4),llama_pp=round(100*mean(y for x,y in ds),4),
            wins=sum(x+y>0 for x,y in ds),losses=sum(x+y<0 for x,y in ds)) for g,ds in deltas.items()}
    return report


if __name__=="__main__":
    print(json.dumps(analyze(True),indent=2))

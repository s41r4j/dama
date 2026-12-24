"""Verify unchanged-reader prompt reuse on LoCoMo and BEAM dev, split by history size."""
import ast
import json
from pathlib import Path
from statistics import quantiles, mean
import sys
from compare import HERE, FROZEN, scored_rows

def constant(file, name):
    tree=ast.parse((HERE.parents[2]/"code"/file).read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and getattr(n.targets[0],"id",None)==name)

def report(path, totals=None, paired_rows=None):
    source=HERE.parent/"out_kaggle_stage2"
    data=json.loads(path.read_text())
    assert data["model"]==json.loads((source/"dev_index_manifest.json").read_text())["model"]
    print("peak MiB",round(data["peak_kib"]/1024),"affinity",data["affinity"])
    pending={}
    for bench,rule in [("locomo",constant("dama_model/memory.py","READER_RULES")["two_people"]),
                       ("beam",constant("dmbm/beam.py","READER_SYSTEM"))]:
        ids=set(json.loads((FROZEN/f"{bench}_qids.json").read_text()))
        cache={}
        for prefix in ("normal_","deadline_"):
            rows=scored_rows(json.loads((source/f"{prefix}{bench}_complete.json").read_text()),ids,("qwen_label","llama_label"))
            for q,(r,s) in rows.items():
                key=(q,r["question"],r["packet"])
                assert cache.setdefault(key,s)==s
        fresh=HERE.parent/"out_matched_reader_22"/f"matched_{bench}_complete.json"
        if fresh.exists() and "--cached-only" not in sys.argv:
            for r in json.loads(fresh.read_text()):
                assert r["rules"]==rule and r["score"]==(r["qwen_label"]+r["llama_label"])/2
                cache[r["qid"],r["question"],r["packet"]]=r["score"]
        for policy in ("off","adaptive"):
            arm=[r for r in data["rows"] if r["bench"]==bench and r["policy"]==policy]
            assert sorted(r["qid"] for r in arm)==sorted(ids)
            for r in arm:
                assert r["budget_tokens"]<=1500 and r["rules"]==rule
                assert r["question"]==rows[r["qid"]][0]["question"]
                key=(r["qid"],r["question"],r["packet"])
                r["score"]=cache.get(key)
                if r["score"] is None:
                    pending.setdefault((bench,key),(bench,r["qid"],policy))
            if paired_rows is not None:
                for r in arm:
                    paired_rows[bench, r["qid"], policy] = r
            if totals is not None:
                totals[policy].extend(r["score"] for r in arm)
            for size in (["beam100K","beam500K"] if bench=="beam" else ["locomo"]):
                g=[r for r in arm if bench=="locomo" or r["hid"].split(":")[0]==size]
                missing=sum(r["score"] is None for r in g)
                print(size,policy,len(g),"p95",round(quantiles([r["ms"] for r in g],n=100,method="inclusive")[94],2),
                      "fallback",sum(r["degraded"] for r in g),"late",sum(r["ms"]>100 for r in g),
                      "over",sum(r["rendered_tokens"]>1500 for r in g),
                      "complete evidence",sum(r["evidence_all"] is True for r in g),
                      "uncached",missing,"accuracy",None if missing else round(100*mean(r["score"] for r in g),2))
    print("unique uncached inputs",len(pending))
    return list(pending.values())
if __name__=="__main__":
    report(Path(sys.argv[1]))

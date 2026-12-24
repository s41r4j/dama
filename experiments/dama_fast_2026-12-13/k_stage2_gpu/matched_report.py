"""Score only exact cached LongMemEval dev prompts. No partial accuracy estimates."""
import ast
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean, quantiles
import sys
from compare import HERE, BASELINES, FROZEN, scored_rows
sys.path.insert(0, str(HERE.parents[2]/"code/dama_model"))
from adaptive import focus, focused_rules

def report(path, totals=None, paired_rows=None):
    tree = ast.parse((HERE.parents[2]/"code/dama_model/memory.py").read_text())
    default = next(ast.literal_eval(n.value)["assistant"] for n in tree.body
                   if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="READER_RULES")
    advice = focused_rules("advice")
    ids = set(json.loads((FROZEN/"lme_qids.json").read_text()))
    root = HERE.parent
    labels = ("qwen_label","llama_label")
    v1 = scored_rows(map(json.loads,BASELINES["lme"][0].read_text().splitlines()),ids,labels)
    cache = {}
    for folder, names in [("out_kaggle_stage2",["deadline","normal",""]),
                          ("out_recovery",["recovery_short","recovery_user"]),
                          ("out_focused",["adaptive_live","recovery_combined","recovery_rank","recovery_focus"])]:
        for name in names:
            filename = ((name+"_") if name else "")+"lme_complete.json"
            rows = scored_rows(json.loads((root/folder/filename).read_text()),ids,labels)
            if name=="deadline":
                baseline=rows
            for q,(r,score) in rows.items():
                if r.get("focus")=="events":
                    continue
                assert r["score"]==score
                rules=r.get("rules",advice if r.get("focus")=="advice" else default)
                key=(q,r["date"],r["question"],r["packet"],rules)
                if cache.setdefault(key,score)!=score:
                    raise ValueError("Inconsistent cached judgments for "+q)
    fresh=root/"out_matched_reader_22/matched_lme_complete.json"
    if fresh.exists() and "--cached-only" not in sys.argv:
        for r in json.loads(fresh.read_text()):
            assert r["score"]==(r["qwen_label"]+r["llama_label"])/2
            cache[r["qid"],r["date"],r["question"],r["packet"],r["rules"]]=r["score"]
    data=json.loads(path.read_text())
    assert data["model"]==json.loads((root/"out_kaggle_stage2/dev_index_manifest.json").read_text())["model"]
    print("peak MiB",round(data["peak_kib"]/1024),"affinity",data["affinity"])
    pending=[]
    scores={}
    arms={}
    for policy in ("off","adaptive"):
        group=[r for r in data["rows"] if r["policy"]==policy]
        assert sorted(r["qid"] for r in group)==sorted(ids)
        arms[policy]={r["qid"]:r for r in group}
        scores[policy]={}
        for r in group:
            q=r["qid"]
            base=baseline[q][0]
            assert r["question"]==base["question"] and r["budget_tokens"]<=1500
            assert r["hid"].removesuffix("_abs")==base["hid"]
            assert r["rules"]==(advice if policy=="adaptive" and focus(r["question"])=="advice" else default)
            key=(q,base["date"],r["question"],r["packet"],r["rules"])
            if key in cache:
                scores[policy][q]=cache[key]
            else:
                pending.append(("lme",q,policy))
        print(policy,"over",sum(r["rendered_tokens"]>1500 for r in group),
              "evidence",sum(r["evidence_all"] is True for r in group),"/",sum(r["evidence_all"] is not None for r in group),
              "uncached",len(ids)-len(scores[policy]))
        for pos in (None,0,1):
            g=[r for r in group if pos is None or r["position"]==pos]
            print("position",pos,len(g),"p95",round(quantiles([r["ms"] for r in g],n=100,method="inclusive")[94],2),
                  "fallback",sum(r["degraded"] for r in g),"late",sum(r["ms"]>100 for r in g))
    print("pending inputs",pending)
    pairs=[(arms["off"][q],arms["adaptive"][q]) for q in sorted(ids)]
    assert all(a["position"]+b["position"]==1 for a,b in pairs)
    print("different fallback",sum(a["degraded"]!=b["degraded"] for a,b in pairs),
          "packet",sum(a["packet"]!=b["packet"] for a,b in pairs),"rules",sum(a["rules"]!=b["rules"] for a,b in pairs))
    if any(set(s)!=ids for s in scores.values()):
        for policy, values in scores.items():
            missing = len(ids)-len(values)
            print(policy, "credit",sum(values.values()),"accuracy bounds %",
                  [round(100*(sum(values.values())+x)/len(ids),2) for x in (0,missing)])
        if not (ids-scores["adaptive"].keys()) and len(ids-scores["off"].keys())==1:
            q, = ids-scores["off"].keys()
            print("missing control",q)
            for endpoint in (0,1):
                paired(scores["adaptive"],dict(scores["off"], **{q:endpoint}),baseline,
                       f"off assuming missing score {endpoint}")
        print("Unjudged inputs remain. No accuracy verdict.")
        return pending
    if totals is not None:
        for policy, values in scores.items():
            totals[policy].extend(values.values())
    if paired_rows is not None:
        for policy, arm in arms.items():
            for q,r in arm.items():
                paired_rows["lme", q, policy] = dict(r, score=scores[policy][q])
    for name,s in scores.items():
        print(name,"accuracy",round(100*mean(s.values()),2),"tokens/credit",
              round(sum(r["rendered_tokens"] for r in arms[name].values())/sum(s.values())))
    for label,ref in [("off",scores["off"]),("v1",{q:v1[q][1] for q in ids})]:
        paired(scores["adaptive"],ref,baseline,label)

    return pending

def paired(candidate,ref,baseline,label):
    groups=defaultdict(list)
    for q in sorted(candidate):
        groups[baseline[q][0]["hid"]].append(candidate[q]-ref[q])
    g=[(sum(v),len(v)) for v in groups.values()]
    rng=random.Random(20261222)
    samples=[]
    for _ in range(10000):
        a,b=zip(*rng.choices(g,k=len(g)))
        samples.append(100*sum(a)/sum(b))
    samples.sort()
    print("adaptive minus",label,"pp",round(100*mean(candidate[q]-ref[q] for q in candidate),2),
          "exploratory interval",round(samples[249],2),round(samples[9749],2))
if __name__=="__main__":
    report(Path(sys.argv[1]))

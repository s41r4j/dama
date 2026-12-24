"""Pair exact dev inputs for the adaptive replay and fresh deadline run."""
from pathlib import Path
import json
from statistics import mean, quantiles
import sys
from compare import HERE, FROZEN, BASELINES
sys.path.insert(0, str(HERE.parents[2] / "code/dama_model"))
import adaptive
import ast
import random
from collections import defaultdict


def report(folder):
    memory = ast.parse((HERE.parents[2]/"code/dama_model/memory.py").read_text())
    rules = next(ast.literal_eval(node.value)["assistant"] for node in memory.body
                 if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "READER_RULES")
    ids = sorted(json.loads((FROZEN/"lme_qids.json").read_text()))
    def read(path):
        rows = json.loads(path.read_text())
        assert sorted(r["qid"] for r in rows) == ids
        return {r["qid"]:r for r in rows}
    baseline = read(HERE.parent/"out_kaggle_stage2/deadline_lme_complete.json")
    normal = read(HERE.parent/"out_kaggle_stage2/normal_lme_complete.json")
    short = read(HERE.parent/"out_recovery/recovery_short_lme_complete.json")
    combined = read(folder/"recovery_combined_lme_complete.json")
    candidates = read(folder/"adaptive.json")
    v1 = {r["qid"]:r["correct_mean"] for r in map(json.loads, BASELINES["lme"][0].read_text().splitlines())}
    for mode in ("replay", "live"):
        scores = {}
        missing = []
        observed = []
        fresh = folder/"adaptive_live_lme_complete.json"
        new = read(fresh) if mode == "live" and fresh.exists() else None
        for q in ids:
            old = baseline[q]
            t = candidates[q][mode]
            observed.append(t)
            assert candidates[q]["question"] == old["question"]
            route = adaptive.focus(old["question"])
            assert t["rules"] == (adaptive.focused_rules("advice") if route == "advice" else rules)
            source = combined if route == "advice" else short if route == "events" else baseline
            row = new[q] if new else source[q]
            if new:
                assert row["question"] == old["question"] and row["rules"] == t["rules"]
            elif route == "advice":
                assert row["focus"] == "advice"
            if row["packet"] != t["packet"]:
                missing.append(q)
                continue
            assert row["rendered_tokens"] == t["rendered_tokens"] and t["budget_tokens"] <= 1500
            assert row["score"] == (row["qwen_label"] + row["llama_label"])/2
            scores[q] = row["score"]
        if mode == "live":
            print("p95",quantiles([t["ms"] for t in observed],n=100,method="inclusive")[94],
                  "late",sum(t["ms"]>100 for t in observed),"degraded",sum(t["degraded"] for t in observed))
        print(mode, "missing",len(missing),"over",sum(t["rendered_tokens"]>1500 for t in observed))
        if missing:
            assert mode=="live" and not new
            continue
        print("accuracy",100*mean(scores.values()),"wins",sum(scores[q]>baseline[q]["score"] for q in ids),
              "losses",sum(scores[q]<baseline[q]["score"] for q in ids))
        controls = {"old deadline": {q:baseline[q]["score"] for q in ids}, "v1": v1}
        if mode == "live":
            same = {}
            for q in ids:
                if candidates[q]["live"]["degraded"]:
                    assert short[q]["degraded"], "No original fallback score on this question"
                    same[q] = baseline[q]["score"]
                else:
                    same[q] = normal[q]["score"]
            controls["matched fallback decisions"] = same
        for name, ctrl in controls.items():
            groups=defaultdict(list)
            for q in ids:
                groups[baseline[q]["hid"]].append(scores[q]-ctrl[q])
            g=[(sum(v),len(v)) for v in groups.values()]
            rng=random.Random(20261221)
            samples=[]
            for _ in range(10000):
                a,b=zip(*rng.choices(g,k=len(g)))
                samples.append(100*sum(a)/sum(b))
            samples.sort()
            print(name, 100*mean(ctrl[q] for q in ids), "delta, interval",100*mean(scores[q]-ctrl[q] for q in ids),samples[249], samples[9749])
        for category in sorted({r["type"] for r in baseline.values()}):
            subset=[q for q in ids if baseline[q]["type"]==category]
            print(category,100*mean(scores[q] for q in subset))

if __name__=="__main__":
    report(Path(sys.argv[1]))

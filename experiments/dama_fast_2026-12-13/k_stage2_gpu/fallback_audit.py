"""Separate observed deadline effects from no-fallback policy differences on pinned dev IDs."""
import contextlib
import io
import json
import random
from collections import defaultdict
from statistics import mean
from compare import HERE, FROZEN, scored_rows
import cross_report
import matched_report
from adaptive import focus, focused_rules
import focused

ROOT = HERE.parent


def matched_rows():
    rows = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for module, folder in ((matched_report,"out_matched_22"),(cross_report,"out_cross_22")):
            if module.report(ROOT/folder/"matched.json", paired_rows=rows):
                raise ValueError("Missing matched judgments")
    assert len(rows) == 2096
    return rows


def interval(pairs):
    """Resample whole histories, weighting the resulting sample by question count."""
    groups = defaultdict(list)
    for hid, d in pairs:
        groups[hid].append(d)
    clusters = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(20261223)
    samples = []
    for _ in range(10000):
        credits, counts = zip(*rng.choices(clusters, k=len(clusters)))
        samples.append(100 * sum(credits) / sum(counts))
    samples.sort()
    return [round(v, 4) for v in (samples[249], samples[9749])]


def check(b, rows):
    ids = set(json.loads((FROZEN/f"{b}_qids.json").read_text()))
    def load(path):
        data = json.loads(path.read_text())
        assert len(data)==len(ids)
        result = scored_rows(data,ids,("qwen_label","llama_label"))
        assert all(r["score"]==s for r,s in result.values())
        return result
    normal = load(ROOT/f"out_kaggle_stage2/normal_{b}_complete.json")
    pairs, advice, credits = [], [], defaultdict(list)
    for q in sorted(ids):
        a,c = rows[b,q,"adaptive"],rows[b,q,"off"]
        n,s = normal[q]
        assert a["question"] == c["question"] == n["question"]
        assert a["hid"] == c["hid"] and a["hid"].removesuffix("_abs")==n["hid"]
        if not c["degraded"]:
            assert c["packet"]==n["packet"] and c["score"]==s
        if focus(a["question"])=="advice":
            # Only this route can change an unrestricted packet or the LME reader.
            assert not a["degraded"] and not c["degraded"]
            unrestricted = a["score"]
            advice.append(q)
        else:
            assert a["rules"]==c["rules"]
            if not a["degraded"]:
                assert a["packet"]==n["packet"] and a["score"]==s
            unrestricted = s
        pairs.append((n["hid"],unrestricted-s))
        credits["normal_off"].append(s)
        credits["normal_adaptive"].append(unrestricted)
        credits["off"].append(c["score"])
        credits["adaptive"].append(a["score"])
        for key,row,ref in (("adaptive_effect",a,unrestricted),("off_effect",c,s)):
            if row["degraded"]:
                credits[key].append(row["score"]-ref)
    result = {"questions":len(ids),"advice":len(advice),
              "accuracy_pct":{k:round(100*mean(credits[k]),4) for k in ("normal_off","normal_adaptive","off","adaptive")},
              "no_fallback_delta_pp":round(100*mean(d for _,d in pairs),4),
              "no_fallback_ci_pp":interval(pairs),
              "fallback_credit_vs_normal":{k:[len(credits[k]),round(sum(credits[k]),5)] for k in ("off_effect","adaptive_effect")}}
    if b=="lme":
        assert focused.focused_rules("advice")==focused_rules("advice")
        variants = {name:load(ROOT/f"out_focused/recovery_{name}_lme_complete.json") for name in ("rank","focus")}
        for name,data in variants.items():
            deltas=[]
            for q in advice:
                r,score=data[q]
                n,s=normal[q]
                target=rows[b,q,"adaptive" if name=="rank" else "off"]
                assert r["question"]==n["question"] and r["date"]==n["date"]
                assert r["focus"]==("advice" if name=="focus" else "")
                if r["packet"]==target["packet"]:
                    deltas.append(score-s)
            result[name+"_only"]={"exact_matches":len(deltas),"missing":len(advice)-len(deltas),
                                 "matched_credit_delta":sum(deltas)}
    return result


if __name__=="__main__":
    rows=matched_rows()
    print(json.dumps({b:check(b,rows) for b in ("lme","beam")},indent=2))

"""Trace dev losses without printing conversation text or using holdout answers."""
from collections import Counter
import json
import re
from compare import HERE, BASELINES, FROZEN, scored_rows

def trace():
    root = HERE.parent/"out_kaggle_stage2"
    ids = set(json.loads((FROZEN/"lme_qids.json").read_text()))
    def index(rows):
        out = {r["qid"]:r for r in rows}
        assert set(out)==ids and len(out)==len(rows)
        return out
    def load(file):
        return index(json.loads(file.read_text()))
    v1 = scored_rows(map(json.loads,BASELINES["lme"][0].read_text().splitlines()),ids,("qwen_label","llama_label"))
    pool = index(json.loads((FROZEN/"B_lme.json").read_text())["rows"])
    fp, normal, old, live = [load(p) for p in [root/"lme_complete.json",root/"normal_lme_complete.json",
        root/"deadline_lme_complete.json",HERE.parent/"out_focused/adaptive_live_lme_complete.json"]]
    timed = index([r for r in json.loads((root/"cpu_packets.json").read_text())["rows"]
                   if r["bench"]=="lme" and r["deadline"]==100])
    def present(r):
        return {re.sub(r"~\d+(?=:[^:]+$)", "", x) for x in re.findall(r"^\[m:([^\]]+)\]",r["packet"],re.M)}
    counts = Counter()
    print("type, id, fallback, cause, missing speakers, v1/fp/int8/deadline/live")
    for q in sorted(ids):
        before = v1[q][1]
        rows = [x[q] for x in (fp,normal,old,live)]
        assert all(r["question"]==old[q]["question"] and r["score"]==(r["qwen_label"]+r["llama_label"])/2 for r in rows)
        gold = set(old[q]["evidence"])
        missing = [gold-present(r) for r in rows]
        assert (not missing[2] if gold else None)==timed[q]["evidence_all"]
        if old[q]["score"]>=before:
            continue
        cause = ("both incomplete" if not v1[q][0]["evidence_all"] else "retained" if not missing[2]
                 else "fallback" if not missing[1] else "int8" if not missing[0]
                 else "candidate" if pool[q]["candidate_hits"]<len(gold) else "selection")
        counts[cause]+=1
        speakers={t["dia"]:t["speaker"] for t in fp[q]["turns"]}
        print(old[q]["type"],q,timed[q]["degraded"],cause,Counter(speakers.get(x,"unknown") for x in missing[2]),
              [before]+[r["score"] for r in rows])
    print(counts)
    for typ in ("knowledge-update","multi-session","temporal-reasoning","single-session-preference"):
        diff = [q for q in ids if old[q]["type"]==typ and old[q]["score"]!=live[q]["score"]]
        print(typ,"changed",len(diff),"original fallback",sum(timed[q]["degraded"] for q in diff),
              "same packet as unrestricted",sum(live[q]["packet"]==normal[q]["packet"] for q in diff),
              "delta vs unrestricted",sum(live[q]["score"]-normal[q]["score"] for q in ids if old[q]["type"]==typ))
if __name__=="__main__":
    trace()

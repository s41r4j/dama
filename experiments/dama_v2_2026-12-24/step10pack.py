"""Compare deadline packets separately from retrieval pool coverage."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAST = HERE.parent / "dama_fast_2026-12-13"


def audit():
    with gzip.open(HERE/"out_step10pack_cpu/step10pack_cpu.json.gz", "rt") as f:
        data = json.load(f)
    assert data["mode"] == "step10pack"
    assert data["model"] == json.loads((HERE/"out_step9_cpu/step9_summary.json").read_text())["model"]
    arms = ("adapt_gate", "local")
    pairs = defaultdict(dict)
    for r in data["rows"]:
        pair = pairs[r["bench"], r["qid"]]
        assert r["arm"] in arms and r["arm"] not in pair
        assert 0 < r["budget_tokens"] <= 1500 and 0 < r["rendered_tokens"] <= 1500
        assert hashlib.sha256(r["packet"].encode()).hexdigest() == r["sha"]
        pair[r["arm"]] = r
    assert len(pairs) == 1048
    for a in arms:
        print(a, data["summary"][a]["all"])
    for b in ("lme", "locomo", "beam"):
        ids = json.loads((FAST/f"out_colab_stage1b/{b}_qids.json").read_text())
        group = []
        for q in ids:
            x, y = (pairs[b,q][a] for a in arms)
            for field in ("hid", "question", "rules", "evidence_total"):
                assert x[field] == y[field]
            group.append((x,y))
        clean = [(x,y) for x,y in group if not x["degraded"] and not y["degraded"]]
        slices = {"all": group, "both_scored": clean}
        if b == "beam":
            for cat in ("event_ordering", "summarization"):
                slices[cat] = [(x,y) for x,y in clean if x["qid"].split(":")[2] == cat]
        for label, rows in slices.items():
            print(b, label, len(rows), "changed", sum(x["sha"] != y["sha"] for x,y in rows),
                  "complete gains/losses", sum(y["evidence_all"] is True and x["evidence_all"] is False for x,y in rows),
                  sum(y["evidence_all"] is False and x["evidence_all"] is True for x,y in rows),
                  "net hits", sum(y["evidence_hits"] - x["evidence_hits"] for x,y in rows))


if __name__ == "__main__":
    audit()

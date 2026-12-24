"""Aggregate repeated hot-index trials without pooling latency percentiles."""
import json
from pathlib import Path
from collections import defaultdict

def report(data):
    by_key=defaultdict(list)
    for r in data["results"]:
        by_key[r["kind"],r["n"],r["deadline"],r["reserve"]].append(r)
        assert r["empty"]<=r["reads"] and r["lexical"]<=r["degraded"]
        assert 0<=r["covered"]<=r["annotated"]<=r["reads"]
    assert len(data["writes"])==4
    print("race invalid",sum(w["invalid"] for w in data["writes"]),
          "post invalid",sum(w["post_invalid"] for w in data["writes"]),
          "restored",[w["restored"] for w in data["writes"] if w["op"]=="delete"])
    for key,group in by_key.items():
        assert len(group)==(1 if key[2] is None else 2)
        print(*key,"p95 by block", [round(r["p95"],1) for r in group],
              " ".join(f"{field}={sum(r[field] for r in group)}" for field in
                       ("reads","empty","degraded","lexical","late","changed","covered","annotated","over")))

if __name__=="__main__":
    report(json.loads((Path(__file__).parent/"out_hot_lexical_23/hot.json").read_text()))

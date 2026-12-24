"""Screen packing on pinned LME dev using the saved deadline decisions, without retiming."""
import json
from pathlib import Path
import sys
from compare import HERE, FROZEN

def report(path):
    expected = sorted(json.loads((FROZEN / "lme_qids.json").read_text()))
    data = json.loads(path.read_text())
    assert sorted(r["qid"] for r in data) == expected
    timed = json.loads((HERE.parent / "out_kaggle_stage2/cpu_packets.json").read_text())["rows"]
    by = {(r["qid"], r["deadline"]): r for r in timed if r["bench"] == "lme"}
    assert len(by) == 2 * len(expected)
    rank = "normal_light" in data[0]["variants"]
    for limit in (None, 100):
        for suffix in sorted(k[6:] for k in data[0]["variants"] if k.startswith("normal")):
            wins = losses = covered = changed = over = evaluated = 0
            for row in data:
                ref = by[row["qid"], limit]
                key = "fallback" if ref["degraded"] else "normal"
                original = row["variants"][key]
                assert row["question"] == ref["question"]
                assert all(original[k] == ref[k] for k in original), (row["qid"], key)
                trial = original if rank and ref["degraded"] else row["variants"][key + suffix]
                assert trial["budget_tokens"] <= 1500
                changed += trial["packet"] != ref["packet"]
                over += trial["rendered_tokens"] > 1500
                if ref["evidence_all"] is None:
                    continue
                evaluated += 1
                covered += trial["evidence_all"]
                wins += trial["evidence_all"] and not ref["evidence_all"]
                losses += ref["evidence_all"] and not trial["evidence_all"]
            print(limit, suffix or "base", covered, "/", evaluated, "gained", wins, "lost", losses,
                  "changed", changed, "over", over)

if __name__ == "__main__":
    report(Path(sys.argv[1]))

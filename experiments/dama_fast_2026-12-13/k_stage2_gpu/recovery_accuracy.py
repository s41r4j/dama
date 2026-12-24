"""Verify the LME dev reader replay and report paired changes. No holdout access."""
import json
import sys
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from compare import HERE, FROZEN, BASELINES, scored_rows

def evaluate(directory, suffix, rank=None):
    ids = set(json.loads((FROZEN / "lme_qids.json").read_text()))
    labels = ("qwen_label", "llama_label")
    original = HERE.parent / "out_kaggle_stage2"
    def load(path):
        data = json.loads(path.read_text())
        assert len(data) == len(ids)
        return scored_rows(data, ids, labels)
    baseline = load(original/"deadline_lme_complete.json")
    reference = scored_rows(map(json.loads, BASELINES["lme"][0].read_text().splitlines()), ids, labels)
    trial = load(directory/f"recovery{suffix}_lme_complete.json")
    packets = json.loads((directory/"recovery.json").read_text())
    assert sorted(p["qid"] for p in packets) == sorted(ids)
    timings = {r["qid"]: r for r in json.loads((original/"cpu_packets.json").read_text())["rows"]
               if r["bench"] == "lme" and r["deadline"] == 100}
    assert len({r["recovery"] for r, _ in trial.values()}) == 1
    for p in packets:
        q = p["qid"]
        row, score = trial[q]
        old, before = baseline[q]
        key = "fallback" if timings[q]["degraded"] else "normal"
        assert row["recovery"] == suffix
        if rank:
            from focused import focus
            rule = "" if suffix == "_rank" else focus(old["question"])
            assert row["focus"] == rule and row["degraded"] == timings[q]["degraded"]
            if suffix != "_focus" and key == "normal":
                key += "_" + rank
        elif key == "fallback":
            key += suffix
        expected = p["variants"][key]
        assert all(row[k] == v for k,v in expected.items())
        assert row["question"] == old["question"] == p["question"]
        assert row["score"] == score
        if row["packet"] == old["packet"] and not row.get("focus"):
            assert score == before and row["answer"] == old["answer"]
    if rank:
        for route in ("advice", "events", ""):
            subset = [q for q in ids if focus(baseline[q][0]["question"]) == route]
            print(route or "other", len(subset), "before/after credit",
                  [sum(source[q][1] for q in subset) for source in (baseline, trial)])
        for degraded in (False, True):
            for evidence in (True, False, None):
                subset = [q for q in ids if timings[q]["degraded"] == degraded
                          and timings[q]["evidence_all"] is evidence]
                print("fallback", degraded, "baseline evidence", evidence, len(subset),
                      "before/after", [sum(source[q][1] for q in subset) for source in (baseline, trial)])
    groups = defaultdict(list)
    for q in sorted(ids):
        groups[baseline[q][0]["hid"]].append(trial[q][1] - baseline[q][1])
    totals = [(sum(g), len(g)) for g in groups.values()]
    rng = random.Random(20261221)
    boot = []
    for _ in range(10000):
        draws = rng.choices(totals, k=len(totals))
        sums, sizes = zip(*draws)
        boot.append(100 * sum(sums) / sum(sizes))
    boot.sort()
    print("history clusters", len(groups), "exploratory 95% interval (pp)", round(boot[249], 2), round(boot[9749], 2))
    for kind in ["all"] + sorted({r["type"] for r,_ in trial.values()}):
        subset = [q for q in ids if kind == "all" or trial[q][0]["type"] == kind]
        diffs = [trial[q][1]-baseline[q][1] for q in subset]
        print(kind, len(subset), "v1/base/trial", [round(100*mean(source[q][1] for q in subset), 2)
                for source in (reference, baseline, trial)], "wins", sum(d>0 for d in diffs),
                "losses", sum(d<0 for d in diffs))

if __name__ == "__main__":
    rank = sys.argv[2] if len(sys.argv) > 2 else None
    modes = ("_focus",) if rank == "none" else ("_focus", "_rank", "_combined")
    for suffix in modes if rank else ("_user", "_short"):
        print(suffix)
        evaluate(Path(sys.argv[1]), suffix, rank)

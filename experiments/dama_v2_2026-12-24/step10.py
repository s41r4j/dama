"""Frozen development pool comparison. No reader, packet or timing claims."""
import json
from pathlib import Path
from statistics import mean


def compare(memory, events, bench, qid, question, evidence):
    from dama_model.memory import base_id
    import numpy as np
    v = np.asarray(memory.encode_query([question])[0], dtype=np.float32)
    idx, feats, _ = memory._reader.pool(question, v)
    arms = {"base": list(map(int, idx))}
    for key in ("local", "spread"):
        arms[key] = events.expand(question, v, idx, feats[:, 2], spread=key == "spread")
    # Gold annotations enter only after ranking.
    gold = set(map(str, evidence))
    def key(i):
        tid = memory._turns[i]["dia"]
        return tid.rsplit(":", 1)[0] if bench == "beam" else base_id(tid)
    baseline = {key(i) for i in idx}
    row = dict(bench=bench, qid=qid, gold=len(gold), size=len(idx))
    for name, chosen in arms.items():
        assert len(set(chosen)) == len(chosen) == len(idx)
        keys = {key(i) for i in chosen}
        row[name] = dict(hits=len(keys & gold), added=len((keys-baseline) & gold),
                         lost=len((baseline-keys) & gold), replaced=len(set(chosen)-set(arms["base"])),
                         distinct=len(keys))
    return row


def report(rows):
    root = Path(__file__).resolve().parent.parent/"dama_fast_2026-12-13/out_colab_stage1b"
    assert len(rows) == 1048
    for b in ("lme", "locomo", "beam"):
        group = [r for r in rows if r["bench"] == b]
        assert sorted(r["qid"] for r in group) == sorted(json.loads((root/f"{b}_qids.json").read_text()))
        slices = {"all": group}
        if b == "beam":
            for category in ("event_ordering", "summarization"):
                slices[category] = [r for r in group if r["qid"].split(":")[2] == category]
        for label, sub in slices.items():
            ann = [r for r in sub if r["gold"]]
            for arm in ("base", "local", "spread"):
                assert all(r[arm]["hits"] == r["base"]["hits"] + r[arm]["added"] - r[arm]["lost"]
                           and r[arm]["distinct"] <= r["size"] for r in sub)
                print(b, label, arm, "changed", sum(r[arm]["replaced"] > 0 for r in sub),
                      "added/lost", sum(r[arm]["added"] for r in ann), sum(r[arm]["lost"] for r in ann),
                      "complete", sum(r[arm]["hits"] == r["gold"] for r in ann),
                      "macro recall", round(mean(r[arm]["hits"]/r["gold"] for r in ann), 4))


if __name__ == "__main__":
    report(json.loads(Path("out_step10_cpu/step10.json").read_text()))

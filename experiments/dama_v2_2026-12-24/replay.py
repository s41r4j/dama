"""Read-only dev replay. Run with PYTHONPATH=code. Emit aggregate counts only."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from dama_model.bridge import bridge_packet
from dama_model.memory import Turn, unique_turn_ids

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "dama_sealed_2026-12-03/out_lme_dev"
DIGEST = "09eda286061a582a904c60a28e1c7ab48f7e7684ec93e87c6055cbd613e31727"


def index(rows):
    out = {}
    for row in rows:
        if row["qid"] in out:
            raise ValueError("duplicate dev row")
        out[row["qid"]] = row
    if hashlib.sha256(" ".join(sorted(out)).encode()).hexdigest() != DIGEST:
        raise ValueError("unexpected dev IDs")
    return out


def base(ids):
    return {re.sub(r"~\d+(?=:[^:]+$)", "", i) for i in ids}


def main():
    histories = index(json.loads((ROOT / "dama_fast_2026-12-13/out_kaggle_stage2/lme_complete.json").read_text()))
    labels = index(map(json.loads, (DEV / "sealed_lme_dev_ua1500.jsonl").read_text().splitlines()))
    packets = list(map(json.loads, (DEV / "sealed_lme_packets.jsonl").read_text().splitlines()))
    arms = {a: index(p for p in packets if p["arm"] == a)
            for a in ("ua1500", "rrf1500", "rag1500", "dense1500", "ce0_1500")}
    counts = defaultdict(Counter)
    for q, row in histories.items():
        if row["split"] != "dev" or row["bench"] != "lme" or row["question"] != labels[q]["question"]:
            raise ValueError("dev identity mismatch")
        turns = [Turn(t["dia"], t["session"], t["date"], t["speaker"], t["text"], t.get("date_raw"))
                 for t in unique_turn_ids(row["turns"])]
        packet = arms["ua1500"][q]
        ids = packet["ids"]
        result = bridge_packet(row["question"], turns, ids)
        old, new = base(ids), base(result.ids) if result else base(ids)
        ev = set(row["evidence"])
        for arm in arms.values():
            if arm[q]["evidence_all"] != (ev <= base(arm[q]["ids"]) if ev else None):
                raise ValueError("evidence mismatch")
        for k in ("all", row["type"]):
            c = counts[k]
            c["n"] += 1
            c["changed"] += int(result is not None)
            c["missing"] += int(not ev <= old)
            c["changed_missing"] += int(result is not None and not ev <= old)
            c["recovered"] += int(not ev <= old and ev <= new)
            c["lost"] += int(ev <= old and not ev <= new)
            c["added_gold_lines"] += len(ev & (new - old))
            c["removed_gold_lines"] += len(ev & (old - new))
            c["other_arm_complete_when_missing"] += int(not ev <= old and any(a[q]["evidence_all"] for a in arms.values()))
            if ev:
                c["annotated"] += 1
                c["error_mass_complete" if ev <= old else "error_mass_missing"] += 1 - labels[q]["correct_mean"]
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

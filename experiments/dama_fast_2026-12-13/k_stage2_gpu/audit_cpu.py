"""Read-only Stage 2 dev audit. No model, network, holdout or accelerator needed."""
from collections import Counter
import json
from statistics import mean, quantiles

from compare import BASELINES, FROZEN, HERE, scored_rows

OUT = HERE.parent / "out_kaggle_stage2"


def audit():
    timed = json.loads((OUT / "cpu_packets.json").read_text())["rows"]
    packets = {(r["bench"], r["qid"], r["deadline"]): r for r in timed}
    if len(packets) != len(timed):
        raise ValueError("Duplicate timing")
    rows = []
    for bench, paths in BASELINES.items():
        ids = set(json.loads((FROZEN / f"{bench}_qids.json").read_text()))
        labels = ("qwen_label", "llama_label")
        reference = scored_rows((json.loads(line) for p in paths for line in p.read_text().splitlines()),
                                ids, ("jq_score", "jl_score") if bench == "beam" else labels)
        scores = {}
        for mode, limit in (("normal", None), ("deadline", 100)):
            data = json.loads((OUT / f"{mode}_{bench}_complete.json").read_text())
            if len(data) != len(ids):
                raise ValueError(f"Unexpected reader count for {bench}")
            scores[mode] = scored_rows(data, ids, labels)
            for q, (reader, _) in scores[mode].items():
                t = packets[bench, q, limit]
                # Timings use question IDs for LME. Reader clusters pair abstentions with their base history.
                hid = t["hid"].removesuffix("_abs") if bench == "lme" else t["hid"]
                if (hid != reader["hid"] or any(t[k] != reader[k] for k in ("packet", "rendered_tokens", "question"))
                        or t["budget_tokens"] > 1500
                        or " ".join(t["question"].split()) != " ".join(reference[q][0]["question"].split())):
                    raise ValueError(f"Packet, budget or pairing error for {bench}/{q}/{mode}")
        for q in sorted(ids):
            t = packets[bench, q, 100]
            rows.append(dict(t, category=scores["deadline"][q][0].get("type"), v1=reference[q][1], normal=scores["normal"][q][1],
                             score=scores["deadline"][q][1], normal_evidence=packets[bench, q, None]["evidence_all"]))
    if len(timed) != 2 * len(rows):
        raise ValueError("Unexpected timings")
    for group in ("all", "lme", "locomo", "beam100K", "beam500K"):
        part = [r for r in rows if group in ("all", r["bench"], r["hid"].split(":")[0])]
        print(group, len(part), "p95", round(quantiles([r["ms"] for r in part], n=100, method="inclusive")[94], 2),
              "late", sum(r["ms"] > 100 for r in part), "fallback", sum(r["degraded"] for r in part),
              "over", sum(r["rendered_tokens"] > 1500 for r in part), "max", max(r["rendered_tokens"] for r in part),
              "v1/normal/deadline %", [round(100 * mean(r[k] for r in part), 3) for k in ("v1", "normal", "score")],
              "rendered tokens per judge credit", round(sum(r["rendered_tokens"] for r in part)/sum(r["score"] for r in part)))
        if group == "lme":
            for category in sorted({r["category"] for r in part}):
                subset = [r for r in part if r["category"] == category]
                print(category, len(subset), "deadline minus v1 credit",
                      sum(r["score"] - r["v1"] for r in subset))
            for flag in (False, True):
                subset = [r for r in part if r["degraded"] == flag]
                print("fallback", flag, "v1/normal/deadline credit", [sum(r[k] for r in subset) for k in ("v1", "normal", "score")],
                      "evidence transitions", Counter((r["normal_evidence"], r["evidence_all"]) for r in subset))


if __name__ == "__main__":
    audit()

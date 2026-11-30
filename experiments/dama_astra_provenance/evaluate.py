"""Paired scores and source-selection diagnostics for the frozen provenance pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

ARMS = ("off", "reader", "provenance")
CONTROLS = ("other", "withdrawn", "missing")


def value(row, arm, judge=None):
    labels = row["arms"][arm]["labels"]
    if len(labels) != 2 or any(v not in (0, 1) for v in labels):
        raise ValueError(f"Incomplete judge labels for {row['qid']} / {arm}: {labels}")
    return np.mean(labels) if judge is None else labels[judge]


def compare(rows, candidate, baseline):
    grouped = {}
    for row in rows:
        d = value(row, candidate) - value(row, baseline)
        grouped.setdefault(row["family"], []).append(d)
    samples = np.random.default_rng(13).integers(len(grouped), size=(10_000, len(grouped)))
    sums = np.array([sum(g) for g in grouped.values()])
    counts = np.array([len(g) for g in grouped.values()])
    changes = sums[samples].sum(axis=1) / counts[samples].sum(axis=1) * 100
    return {
        "delta_pp": round(float(sums.sum() / counts.sum() * 100), 2),
        "ci95_pp": np.percentile(changes, [2.5, 97.5]).round(2).tolist(),
        "per_judge_pp": [round(float(np.mean([value(r, candidate, j) - value(r, baseline, j)
                                              for r in rows]) * 100), 2) for j in range(2)],
    }


def summarize(result):
    if result.get("stage") != "complete":
        raise ValueError(f"GPU run stopped before completion: {result.get('stage')}")
    rows = result["rows"]
    external = [r for r in rows if r["suite"] == "external"]
    natural = [r for r in rows if r["suite"] == "lme"]
    groups = {variant: [r for r in external if r["type"] == variant]
              for variant in ("supported", *CONTROLS)}
    assert len(natural) == 16 and all(len(g) == len({r["family"] for r in g}) == 40 for g in groups.values())
    assert len({r["qid"] for r in rows}) == len(rows) == 176
    groups["guardrails"] = [r for r in external if r["type"] in CONTROLS]
    groups["lme_routed"] = natural
    contextual = "provenance_context" in rows[0]["arms"]
    arms = (*ARMS, "provenance_context") if contextual else ARMS
    report = {k: result[k] for k in ("devices", "reader", "judges", "timings", "input_sha256")}
    if contextual:
        changes = []
        for row in rows:
            before, after = row["plan"], row["context_plan"]
            if (before["status"], before["source_id"]) != (after["status"], after["source_id"]):
                changes.append({
                    "qid": row["qid"],
                    "before": {"status": before["status"], "source_id": before["source_id"]},
                    "after": {"status": after["status"], "source_id": after["source_id"]},
                    "source_only_labels": row["arms"]["provenance"]["labels"],
                    "context_labels": row["arms"]["provenance_context"]["labels"],
                })
        report["source_acceptance_changes"] = changes
        groups["lme_same_accepted_source"] = [
            row for row in natural
            if row["plan"]["status"] == row["context_plan"]["status"] == "accepted"
            and row["plan"]["source_id"] == row["context_plan"]["source_id"]
        ]
    report["groups"] = {}
    for name, group in groups.items():
        report["groups"][name] = {
            "questions": len(group),
            "families": len({r["family"] for r in group}),
            "mean_score_pct": {a: round(float(np.mean([value(r, a) for r in group]) * 100), 2) for a in arms},
            "mean_reader_input_tokens": {a: round(float(np.mean([r["arms"][a]["tokens"] for r in group])), 1)
                                         for a in arms},
            "declines": {a: sum(r["arms"][a]["answer"].casefold().strip(" .") in {
                "i don't have a confirmed preference from you for this request", "not mentioned in the conversation"}
                for r in group) for a in arms},
            "selection_status": dict(Counter(r["plan"]["status"] for r in group)),
            "source_ids": dict(Counter(str(r["plan"]["source_id"]) for r in group)),
            "provenance_minus_reader": compare(group, "provenance", "reader"),
            "provenance_minus_off": compare(group, "provenance", "off"),
        }
        if contextual:
            summary = report["groups"][name]
            summary["context_minus_source_only"] = compare(group, "provenance_context", "provenance")
            summary["context_minus_reader"] = compare(group, "provenance_context", "reader")
            summary["context_selection_status"] = dict(Counter(r["context_plan"]["status"] for r in group))
    support = report["groups"]["supported"]["provenance_minus_reader"]["ci95_pp"][0]
    guardrail = report["groups"]["guardrails"]["provenance_minus_reader"]["ci95_pp"][0]
    missing = report["groups"]["missing"]["selection_status"].get("accepted", 0)
    report["release_gate"] = {"support_noninferiority": support > -5, "guardrail_gain": guardrail > 0,
                              "no_false_source_when_missing": missing == 0}
    return report


def verify_replay(result, baseline):
    if result["input_sha256"] != baseline["input_sha256"] or result["reader"] != baseline["reader"]:
        raise ValueError("Replay changed the input or reader")
    if result["judges"] != baseline["judges"] or baseline.get("stage") != "complete":
        raise ValueError("Replay needs a complete baseline with the same judges")
    original = {row["qid"]: row for row in baseline["rows"]}
    if len(original) != len(result["rows"]) or original.keys() != {row["qid"] for row in result["rows"]}:
        raise ValueError("Replay question IDs differ from baseline")
    for row in result["rows"]:
        archived = original[row["qid"]]
        if row["plan"] != archived["plan"] or any(row["arms"][arm] != archived["arms"][arm] for arm in ARMS):
            raise ValueError(f"Frozen comparison changed for {row['qid']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--verify-replay", type=Path, help="Verify the archived arms against the first run")
    args = p.parse_args()
    result = json.loads(args.result.read_text())
    if args.verify_replay:
        verify_replay(result, json.loads(args.verify_replay.read_text()))
    print(json.dumps(summarize(result), indent=2))


if __name__ == "__main__":
    main()

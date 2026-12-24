"""Compare completed Stage 2 reader rows to the frozen v1 dev outputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
FROZEN = HERE.parent / "out_colab_stage1b"
BASELINES = {
    "lme": [EXPERIMENTS / "dama_sealed_2026-12-03/out_lme_dev/sealed_lme_dev_ua1500.jsonl"],
    "locomo": [EXPERIMENTS / "dama_e2e_2026-11-22/out_anon/paper/methods/e2e_ua1500.jsonl"],
    "beam": [
        EXPERIMENTS / f"dama_beam_2026-11-14/out_c{size}/paper/methods/beam_c{size}_ua1500_nosum.jsonl"
        for size in ("100", "500")
    ],
}


def scored_rows(rows, expected, labels):
    result = {}
    for row in rows:
        qid = row["qid"]
        if qid not in expected:
            continue
        scores = [row.get(label) for label in labels]
        if qid in result or any(score is None or not 0 <= score <= 1 for score in scores):
            raise ValueError(f"Duplicate or invalid dual-judge row: {qid}")
        result[qid] = (row, mean(scores))
    if result.keys() != expected:
        raise ValueError(f"Missing {len(expected - result.keys())} pinned questions")
    return result


def summarize(pairs):
    actual, reference = (mean(pair[i] for pair in pairs) for i in (0, 1))
    return {"n": len(pairs), "arm_b": actual, "v1": reference, "delta_pp": 100 * (actual - reference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--cpu", choices=("normal", "deadline"))
    args = parser.parse_args()
    summary, strata = {}, {}
    for bench, paths in BASELINES.items():
        expected = set(json.loads((FROZEN / f"{bench}_qids.json").read_text()))
        prefix = f"{args.cpu}_" if args.cpu else ""
        actual_rows = json.loads((args.results / f"{prefix}{bench}_complete.json").read_text())
        if len(actual_rows) != len(expected):
            raise ValueError(f"{bench}: incorrect Stage 2 row count")
        actual = scored_rows(actual_rows, expected, ("qwen_label", "llama_label"))
        baseline_rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
        baseline_labels = ("jq_score", "jl_score") if bench == "beam" else ("qwen_label", "llama_label")
        reference = scored_rows(baseline_rows, expected, baseline_labels)
        histories = defaultdict(list)
        for qid in sorted(expected):
            row, candidate = actual[qid]
            baseline, control = reference[qid]
            if " ".join(row["question"].split()) != " ".join(baseline["question"].split()):
                raise ValueError(f"Question text mismatch: {qid}")
            histories[row["hid"]].append((candidate, control))
        strata[bench] = list(histories.values())
        summary[bench] = summarize([pair for history in histories.values() for pair in history])
    pooled = [pair for histories in strata.values() for history in histories for pair in history]
    summary["pooled"] = summarize(pooled)
    rng = random.Random(20261219)
    samples = []
    for _ in range(2000):
        pairs = [pair for histories in strata.values()
                 for history in rng.choices(histories, k=len(histories)) for pair in history]
        samples.append(100 * mean(candidate - control for candidate, control in pairs))
    samples.sort()
    summary["pooled"]["cluster_bootstrap_95_pp"] = [samples[50], samples[1949]]
    summary["pooled"]["within_two_points"] = summary["pooled"]["delta_pp"] >= -2.0
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

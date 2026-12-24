"""Compare Kaggle CPU tuning results and check packet parity."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())["histories"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--parallel", action="store_true", help="Compare concurrent encoders to serial INT8")
    parser.add_argument("--split", action="store_true", help="Compare asymmetric thread allocations")
    args = parser.parse_args()
    reference_mode = "parallel_2" if args.split else "serial_2" if args.parallel else "baseline"
    baseline = read(args.results / f"{reference_mode}.json")
    reader_root = args.results.parent if args.split else args.results
    reader = json.loads((reader_root / "beam_complete.json").read_text())
    full_precision = {r["qid"]: hashlib.sha256(r["packet"].encode()).hexdigest() for r in reader}
    results = {}
    modes = ("parallel_2", "parallel_3", "parallel_4") if args.parallel else ("limited_1", "limited_2", "limited_4")
    if args.split:
        modes = ("split_2", "split_3", "spin_2", "spin_3")
    for mode in modes:
        tuned = read(args.results / f"{mode}.json")
        if tuned.keys() != baseline.keys():
            raise ValueError(f"{mode}: profiling histories differ")
        results[mode] = {}
        for hid, history in tuned.items():
            reference = baseline[hid]["None"]["samples"]
            normal = history["None"]
            deadline = history["100"]
            qids = [r["qid"] for r in reference]
            for run in (normal, deadline):
                if not qids or [r["qid"] for r in run["samples"]] != qids:
                    raise ValueError(f"{mode}: question order differs in {hid}")
            matches = {qid: True for qid in qids}
            for row in normal["samples"]:
                matches[row["qid"]] &= row["sha"] == full_precision[row["qid"]]
            parity = sum(r["sha"] == b["sha"] for r, b in zip(normal["samples"], reference))
            stages = {name: median(r["scorer_ms"][name] for r in normal["samples"])
                      for name in ("colbert_query", "maxsim", "fastnet")}
            results[mode][hid] = {
                "baseline_p95_ms": baseline[hid]["None"]["p95_ms"],
                "p95_ms": normal["p95_ms"],
                "deadline_p95_ms": deadline["p95_ms"],
                "deadline_fallbacks": deadline["fallbacks"],
                "int8_baseline_matches": [parity, len(reference)],
                "full_precision_matches_unique": [sum(matches.values()), len(matches)],
                "deadline_late": sum(r["elapsed_ms"] > 100 for r in deadline["samples"]),
                "evidence_hits_and_annotated_reads": {
                    key: [sum(r["evidence_all"] is True for r in run["samples"]),
                          sum(r["evidence_all"] is not None for r in run["samples"])]
                    for key, run in history.items() if "evidence_all" in run["samples"][0]
                },
                "scorer_median_ms": stages,
                "passes_timing_and_int8_parity": (
                    normal["p95_ms"] <= 100 and deadline["p95_ms"] <= 100 and parity == len(reference)
                ),
            }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

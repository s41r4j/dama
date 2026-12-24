"""Validate complete CPU timing rows and optionally link them to the judged packets."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles

FROZEN = Path(__file__).resolve().parents[1] / "out_colab_stage1b"


def summarize(rows):
    times = [r["ms"] for r in rows]
    annotated = [r["evidence_all"] for r in rows if r["evidence_all"] is not None]
    return dict(n=len(rows), p50_ms=median(times), p95_ms=quantiles(times, n=100, method="inclusive")[94],
                late=sum(t > 100 for t in times), degraded=sum(r["degraded"] for r in rows),
                coverage=[sum(annotated), len(annotated)], max_rendered=max(r["rendered_tokens"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--judged", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.results / "cpu_packets.json").read_text())
    output = {"mode": report["mode"], "rss_kib": report["rss_kib"]}
    for bench in ("lme", "locomo", "beam"):
        frozen = json.loads((FROZEN / f"{bench}_qids.json").read_text())
        for name, deadline in (("normal", None), ("deadline", 100)):
            rows = [r for r in report["rows"] if r["bench"] == bench and r["deadline"] == deadline]
            if sorted(r["qid"] for r in rows) != sorted(frozen):
                raise ValueError(f"Incomplete CPU reads for {bench} {name}")
            if any(r["stages"]["index"] or (deadline is None and r["degraded"]) for r in rows):
                raise ValueError("Unexpected rebuild or fallback")
            summary = summarize(rows)
            if args.judged:
                answers = json.loads((args.results / f"{name}_{bench}_complete.json").read_text())
                by_id = {r["qid"]: r for r in answers}
                if len(answers) != len(rows) or any(by_id[r["qid"]]["packet"] != r["packet"] for r in rows):
                    raise ValueError("CPU packet differs from judged input")
                fallback = [by_id[r["qid"]]["score"] for r in rows if r["degraded"]]
                if fallback:
                    summary["fallback_mean"] = sum(fallback) / len(fallback)
            output[f"{name}_{bench}"] = summary
            if bench == "beam":
                for size in ("100K", "500K"):
                    output[f"{name}_beam{size}"] = summarize([r for r in rows if r["hid"].startswith(f"beam{size}:")])
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

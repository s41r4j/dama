"""Summarize both blinded judges, using paired bootstrap intervals for each declared group."""
import argparse
import json
from pathlib import Path
import numpy as np


def score(row, arm, judge=None):
    if not row["arms"]:
        # Reuse the exact same prompt on both sides. The stored mean is used only for the
        # blended all-dev absolute score. Per-judge comparisons below use differences only.
        return row["base_score"]
    labels = row["arms"][arm]["labels"]
    if len(labels) != 2 or any(x not in (0, 1) for x in labels):
        raise ValueError(f"Incomplete judge labels: {row['qid']} {arm} {labels}")
    return np.mean(labels) if judge is None else labels[judge]


def paired(rows, arm, ref):
    diffs = np.array([score(r, arm) - score(r, ref) for r in rows]) * 100
    groups = {}
    for row, delta in zip(rows, diffs):
        groups.setdefault(row["family"], []).append(delta)
    units = list(groups.values())
    sums = np.array([sum(g) for g in units])
    sizes = np.array([len(g) for g in units])
    draw = np.random.default_rng(13).integers(len(units), size=(10000, len(units)))
    samples = sums[draw].sum(1) / sizes[draw].sum(1)
    return {"questions": len(rows), "families": len(units),
            "score": round(float(np.mean([score(r, arm) for r in rows])) * 100, 2),
            "delta_pp": round(float(diffs.mean()), 2),
            "ci95": np.percentile(samples, [2.5, 97.5]).round(2).tolist(),
            "wins": int(sum(diffs > 0)), "losses": int(sum(diffs < 0)),
            "judge_deltas": [round(float(np.mean([score(r, arm, j) - score(r, ref, j) for r in rows])) * 100, 2)
                             for j in (0, 1)]}


def summarize(result):
    natural = [r for r in result["rows"] if r["suite"] == "lme"]
    external = [r for r in result["rows"] if r["suite"] == "external"]
    assert len({r["qid"] for r in natural}) == len(natural) == 218
    assert len(external) == len({r["qid"] for r in external}) == 120
    assert len({r["family"] for r in external}) == 40
    out = {"devices":result["devices"], "timings":result["timings"], "comparisons":{}}
    sets = {"lme": natural, "lme_preference": [r for r in natural if r["type"]=="single-session-preference"],
            "lme_factual": [r for r in natural if r["type"]!="single-session-preference" and not r["abs"]],
            "lme_abs": [r for r in natural if r["abs"]]}
    for name, subset in sets.items():
        out["comparisons"][name] = {f"{a}-{b}": paired(subset, a, b) for a,b in
                                     [("reader","off"),("lookup","off"),("both","off"),("both","reader")]}
    for variant in ("supported","other","missing"):
        subset = [r for r in external if r["type"] == variant]
        out["comparisons"]["fresh_" + variant] = paired(subset,"reader","off")
    out["routed"] = sum(r["route"] for r in natural)
    out["added"] = sum(bool(r["added"]) for r in natural)
    return out


def summarize_local(result):
    """Separate one-judge quantized replay from the two-judge GPU comparison."""
    out = {"reader": result["reader"], "engine": result["engine"], "judge": result["judge"],
           "suite": result["suite"], "comparisons": {}}
    by_type = {}
    for row in result["rows"]:
        by_type.setdefault(row["type"], []).append(row)
    for kind, rows in sorted(by_type.items()):
        assert len(rows) == (40 if result["suite"] == "external" else 16)
        assert len({r["family"] for r in rows}) == len(rows)
        results = {}
        off = np.array([r["arms"]["off"]["label"] for r in rows])
        for mode in rows[0]["arms"]:
            labels = np.array([r["arms"][mode]["label"] for r in rows])
            delta = labels - off
            samples = np.random.default_rng(13).integers(len(rows), size=(10000, len(rows)))
            decline = sum(r["arms"][mode]["answer"].strip().lower() == "not mentioned in the conversation."
                          for r in rows)
            results[mode] = {
                "passed": int(sum(labels)), "of": len(rows), "explicit_declines": decline,
                "wins_vs_off": int(sum(delta > 0)), "losses_vs_off": int(sum(delta < 0)),
                "delta_pp": round(float(delta.mean() * 100), 2),
                "ci95_pp": np.percentile(delta[samples].mean(axis=1) * 100, [2.5, 97.5]).round(2).tolist(),
                "median_input_tokens": float(np.median([r["arms"][mode]["input_tokens"] for r in rows])),
            }
        out["comparisons"][kind] = results
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--local", action="store_true", help="Summarize the quantized local reader and judge")
    a = p.parse_args()
    report = summarize_local if a.local else summarize
    print(json.dumps(report(json.loads(a.result.read_text())), indent=2))

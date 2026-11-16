"""Merges the BEAM kernels' rows and applies the rules of README.md. Light, runs anywhere (numpy only):

    python merge_beam.py OUT_DIR [OUT_DIR ...] [--report PATH] [--include-dev]

Each OUT_DIR holds .../methods/beam_<tag>_<arm>.jsonl. Rows of the pipeline-dev slice (BEAM-100K positions 0-1, tag
"dev") are left out unless --include-dev. Paired differences: cluster bootstrap over conversations, stratified by
split, 10,000 resamples, seed 0.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from dmbm import beam as BE

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--report")
ap.add_argument("--include-dev", action="store_true")
ap.add_argument("--comps", help='"arm:base:label;..." replaces the default comparisons (run ua: see README)')
a = ap.parse_args()

A = defaultdict(dict)                      # arm -> qid -> row
for d in a.dirs:
    for f in sorted(glob.glob(str(Path(d) / "**" / "beam_*_*.jsonl"), recursive=True)):
        if f.endswith("_packets.jsonl"):
            continue
        tag = Path(f).name.split("_")[1]
        if tag == "dev" and not a.include_dev:
            continue
        for r in map(json.loads, open(f)):
            if "score" in r:
                if r["qid"] in A[r["arm"]]:
                    raise ValueError(f"{r['arm']} {r['qid']} twice")
                A[r["arm"]][r["qid"]] = r
KEYS = ("score", "jq_score", "jl_score")
split_of = lambda q: q.split(":")[0]
conv_of = lambda q: ":".join(q.split(":")[:2])


def mean_score(rows, key):
    return 100 * float(np.mean([r[key] for r in rows])) if rows else None


def paired(base, arm, key, level=95.0, n_boot=10000):
    q = sorted(set(A[base]) & set(A[arm]))
    q = [k for k in q if key in A[base][k] and key in A[arm][k]]
    if not q:
        return None
    d = {k: A[arm][k][key] - A[base][k][key] for k in q}
    by = defaultdict(lambda: defaultdict(list))
    for k in q:
        by[split_of(k)][conv_of(k)].append(d[k])
    rng = np.random.default_rng(0)
    strata = [(list(c.values())) for c in by.values()]
    stats = []
    for _ in range(n_boot):
        xs = []
        for convs in strata:
            for i in rng.integers(0, len(convs), len(convs)):
                xs += convs[i]
        stats.append(np.mean(xs))
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    v = np.array(list(d.values()))
    return {"n": len(q), "conversations": sum(len(c) for c in by.values()), "diff_pts": round(100 * v.mean(), 2),
            "ci": [round(100 * np.percentile(stats, lo), 2), round(100 * np.percentile(stats, hi), 2)], "level": level,
            "wins": int((v > 0).sum()), "losses": int((v < 0).sum())}


fmt = lambda p: "—" if not p else f"{p['diff_pts']:+.1f} [{p['ci'][0]:+.1f}, {p['ci'][1]:+.1f}] n={p['n']} ({p['conversations']} conv, W{p['wins']}/L{p['losses']})"
out = ["# DAMA on BEAM: merged test results", "", f"Inputs: {', '.join(a.dirs)}. Dev slice {'included' if a.include_dev else 'left out'}. "
       "BEAM score x100 (`score` = mean of the two judges; `jq` Qwen2.5-7B, `jl` Llama-3.1-8B). `full_context_32k` = the most "
       "recent 32,000 tokens (1-4% of the evidence), not full context. Runs before 2026-11-16 carried reasoning text in "
       "place of session summaries in every DAMA arm (audit).", "",
       "| arm | split | n | score | jq | jl | " + " | ".join(BE.TYPES) + " |", "|---|---|---|---|---|---|" + "---|" * len(BE.TYPES)]
for arm in sorted(A):
    rows = list(A[arm].values())
    for sp in sorted({split_of(k) for k in A[arm]}) + ["all"]:
        rs = rows if sp == "all" else [r for r in rows if split_of(r["qid"]) == sp]
        per = BE.split_score(rs, "score")["per_type"]
        out.append(f"| {arm} | {sp} | {len(rs)} | {mean_score(rs, 'score'):.1f} | "
                   + " | ".join(f"{mean_score([r for r in rs if k in r], k):.1f}" if any(k in r for r in rs) else "—" for k in ("jq_score", "jl_score"))
                   + " | " + " | ".join(f"{100 * per[t]:.1f}" if t in per else "—" for t in BE.TYPES) + " |")
out += ["", "## Rules", ""]
base = "full_context_32k"
# base is the most recent 32,000 tokens, not full context: it holds 1-4% of the evidence (audit 2026-11-16)
comps = [("m_sel500_sum", base, "rule 1, primary; base = recent 32K"), ("m_sel1500_sum", base, "secondary; base = recent 32K"),
         ("m_sel1500_sum", "dense1500_sum", "rule 3, selector value"),
         ("m_sel500_sum", "dense1500_sum", "reference"), ("dense1500_sum", base, "reference")]
if a.comps:
    comps = [tuple(c.split(":")) for c in a.comps.split(";") if c]
out += ["| comparison | key | 95% | 97.5% |", "|---|---|---|---|"]
R = {}
for arm, b, why in comps:
    if A.get(arm) and A.get(b):
        for key in KEYS:
            p95, p975 = paired(b, arm, key), paired(b, arm, key, 97.5)
            R[f"{arm} vs {b} | {key}"] = {"95": p95, "97.5": p975}
            out.append(f"| {arm} vs {b} ({why}) | {key} | {fmt(p95)} | {fmt(p975)} |")
        for sp in sorted({split_of(k) for k in A[arm]}):
            keep = {k for k in A[arm] if split_of(k) == sp}
            sub = {"a": {k: v for k, v in A[arm].items() if k in keep}, "b": {k: v for k, v in A[b].items() if k in keep}}
            A["_a"], A["_b"] = sub["a"], sub["b"]
            out.append(f"| {arm} vs {b}, {sp} only | score | {fmt(paired('_b', '_a', 'score'))} | |")
            A.pop("_a"); A.pop("_b")
p1 = R.get(f"m_sel500_sum vs {base} | score", {}).get("95")
either = [R.get(f"{x} vs {base} | score", {}).get("97.5") for x in ("m_sel500_sum", "m_sel1500_sum")]
judges = [R.get(f"m_sel500_sum vs {base} | {k}", {}).get("95") for k in ("jq_score", "jl_score")]
if p1:
    out += ["", f"- Rule 1 (primary arm, 95%): {'MET' if p1['ci'][0] > 0 else 'not met'}; either arm at 97.5%: "
            f"{'MET' if any(e and e['ci'][0] > 0 for e in either) else 'not met'}",
            f"- Rule 2 (judge robustness, primary arm): point estimate above 0 under jq: {bool(judges[0] and judges[0]['diff_pts'] > 0)}, "
            f"under jl: {bool(judges[1] and judges[1]['diff_pts'] > 0)}"]
p3 = R.get("m_sel1500_sum vs dense1500_sum | score", {}).get("95")
if p3:
    out.append(f"- Rule 3 (selector value): {'better' if p3['ci'][0] > 0 else 'worse' if p3['ci'][1] < 0 else 'matches'}")
for arm in sorted(A):
    rows = list(A[arm].values())
    ev = [r["evidence_share"] for r in rows if r.get("evidence_share") is not None]
    out.append(f"- {arm}: mean reader prompt tokens {np.mean([r['reader_prompt_tokens'] for r in rows]):.0f}, empty {sum(r['empty'] for r in rows)}, "
               f"unparsed judge items {sum(r.get('jq_unparsed', 0) + r.get('jl_unparsed', 0) for r in rows)}"
               + (f", evidence messages in packet {100 * np.mean(ev):.1f}%" if ev else ""))
text = "\n".join(out) + "\n"
if a.report:
    Path(a.report).write_text(text)
    Path(a.report).with_suffix(".json").write_text(json.dumps(R, indent=1))
print(text)

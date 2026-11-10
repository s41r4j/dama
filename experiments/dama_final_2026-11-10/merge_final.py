"""Merges the final LoCoMo test rows (all ~1,229 test questions) and writes FINAL_RESULTS.md.
All rows come from this run (kernels dama, full0, full1, full2).
Light (runs anywhere): python merge_final.py"""
import glob
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
F = Path(__file__).resolve().parent


def rows(*pats):
    out = {}
    for p in pats:
        for f in sorted(glob.glob(str(E / p), recursive=True)):
            for r in map(json.loads, open(f)):
                out[r["qid"]] = r
    return list(out.values())


A = {"dama_v6": rows("dama_final_2026-11-10/out/dama/**/methods/final_dama_v6_P5.jsonl"),
     "full_context": rows("dama_final_2026-11-10/out/full*/**/methods/final_full*_full_context_P4.jsonl"),
     }
for n in ("dama_v5_add", "dama_A0", "summary_memory", "rag_hybrid_rerank"):
    A[n] = rows(f"dama_final_2026-11-10/out/dama/**/methods/final_{n}_P4.jsonl")
A = {k: [r for r in v if "qwen_correct" in r] for k, v in A.items()}

# LoCoMo audit (github.com/dial481/locomo-audit, CC BY-NC 4.0): wrong gold answers (WRONG_CITATION entries keep a correct answer).
norm = lambda q: " ".join(str(q).lower().split())
BAD = {(int(e["question_id"].split("_")[1]), norm(e["question"])) for e in json.load(open(E / "data_locomo_audit/errors.json"))
       if e["error_type"] != "WRONG_CITATION"}
bad = lambda r: (int(r["ci"]), norm(r["question"])) in BAD
c15, c14, c5 = (lambda r: True), (lambda r: r["cat"] != 5), (lambda r: r["cat"] == 5)
clean = lambda r: r["cat"] != 5 and not bad(r)


def acc(rs, f):
    xs = [bool(r["qwen_correct"]) for r in rs if f(r)]
    return f"{100 * np.mean(xs):.1f} ({len(xs)})" if xs else "—"


def paired(a, b, f):
    x = {r["qid"]: bool(r["qwen_correct"]) for r in a if f(r)}
    y = {r["qid"]: bool(r["qwen_correct"]) for r in b if f(r)}
    q = sorted(set(x) & set(y))
    if not q:
        return "—"
    d = np.array([y[k] - x[k] for k in q], float)
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}] n={len(q)} (W{int((d > 0).sum())}/L{int((d < 0).sum())})"


out = ["# LoCoMo final test (conversations 4-9, all questions)", "",
       "Reader Qwen3.5-9B (v6: P5, others: P4); judge Qwen2.5-7B. Accuracy % (n). Primary metric: 1-5.", "",
       "| arm | 1-5 | 1-4 | 1-4 clean | multi-hop | temporal | open-domain | single-hop | adversarial | reader tokens |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for n, rs in sorted(A.items(), key=lambda kv: -np.mean([r["qwen_correct"] for r in kv[1]] or [0])):
    if rs:
        out.append(f"| {n} | {acc(rs, c15)} | {acc(rs, c14)} | {acc(rs, clean)} | "
                   + " | ".join(acc(rs, lambda r, c=c: r["cat"] == c) for c in (1, 2, 3, 4))
                   + f" | {acc(rs, c5)} | {np.mean([r['input_tokens'] for r in rs]):.0f} |")
out += ["", "## Paired differences (row minus base; 95% bootstrap CI)", "",
        "| comparison | 1-5 | 1-4 | 1-4 clean | adversarial |", "|---|---|---|---|---|"]
for base in ("full_context", "dama_v5_add"):
    for n in A:
        if n != base and A[n] and A[base]:
            out.append(f"| {n} vs {base} | " + " | ".join(paired(A[base], A[n], f) for f in (c15, c14, clean, c5)) + " |")
(F / "FINAL_RESULTS.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

"""Merges the LoCoMo test rows of test1, test2a and test2b (same seeded 300 questions) and writes TEST_RESULTS.md:
accuracy by category and paired 95% bootstrap CIs. Light (runs anywhere): python merge_test.py"""
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
def rows(p):
    return [json.loads(l) for l in open(E / p)]
full = {r["qid"]: r for r in rows("dama_test1_2026-11-07/out/paper/methods/test1_full_context_P4.jsonl")}
full.update({r["qid"]: r for r in rows("dama_test2b_2026-11-08/out/paper/methods/test2b_full_context_P4.jsonl")})
A = {"dama_v5_add": rows("dama_test1_2026-11-07/out/paper/methods/test1_dama_v5_add_P4.jsonl"), "full_context": list(full.values())}
for n in ("dama_A0", "dama_v5_s25", "summary_memory", "rag_hybrid_rerank"):
    A[n] = rows(f"dama_test2a_2026-11-08/out/paper/methods/test2a_{n}_P4.jsonl")

def acc(rs, f):
    xs = [bool(r["qwen_correct"]) for r in rs if f(r)]
    return f"{100 * np.mean(xs):.1f} ({len(xs)})" if xs else "—"

def paired(a, b, f):
    x = {r["qid"]: bool(r["qwen_correct"]) for r in a if f(r)}
    y = {r["qid"]: bool(r["qwen_correct"]) for r in b if f(r)}
    q = sorted(set(x) & set(y))
    d = np.array([y[k] - x[k] for k in q], float)
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}] n={len(q)} (W{int((d > 0).sum())}/L{int((d < 0).sum())})"

c14, c5 = (lambda r: r["cat"] != 5), (lambda r: r["cat"] == 5)

# LoCoMo audit (github.com/dial481/locomo-audit, CC BY-NC 4.0): 99 score-corrupting wrong gold answers; WRONG_CITATION
# entries keep a correct answer, so they stay. Matched to our rows by (conversation, question text).
norm = lambda q: " ".join(str(q).lower().split())
BAD = {(int(e["question_id"].split("_")[1]), norm(e["question"])) for e in json.load(open(E / "data_locomo_audit/errors.json"))
       if e["error_type"] != "WRONG_CITATION"}
bad = lambda r: (int(r["ci"]), norm(r["question"])) in BAD
clean = lambda r: r["cat"] != 5 and not bad(r)
out = ["# LoCoMo test (conversations 4-9): test1 + test2a + test2b", "",
       "Reader Qwen3.5-9B, prompt P4 for every arm; judge Qwen2.5-7B. Accuracy % (n).", "",
       "| arm | 1-4 | multi-hop | temporal | open-domain | single-hop | adversarial | reader tokens |", "|---|---|---|---|---|---|---|---|"]
for n, rs in sorted(A.items(), key=lambda kv: -np.mean([r["qwen_correct"] for r in kv[1] if r["cat"] != 5])):
    out.append(f"| {n} | {acc(rs, c14)} | " + " | ".join(acc(rs, lambda r, c=c: r["cat"] == c) for c in (1, 2, 3, 4))
               + f" | {acc(rs, c5)} | {np.mean([r['input_tokens'] for r in rs]):.0f} |")
nb = sum(bad(r) for r in A["full_context"] if r["cat"] != 5)
out += ["", f"## Without the audit's wrong gold answers ({nb} of 250 test questions in 1-4 removed)", "",
        "| arm | 1-4 clean | vs full_context (paired) |", "|---|---|---|"]
for n, rs in A.items():
    out.append(f"| {n} | {acc(rs, clean)} | {paired(A['full_context'], rs, clean) if n != 'full_context' else ''} |")
out += ["", "## Paired differences (row minus base; 95% bootstrap CI)", "", "| comparison | 1-4 | adversarial |", "|---|---|---|"]
for base in ("full_context", "dama_A0"):
    for n in A:
        if n != base:
            out.append(f"| {n} vs {base} | {paired(A[base], A[n], c14)} | {paired(A[base], A[n], c5)} |")
(E / "dama_test2a_2026-11-08/TEST_RESULTS.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

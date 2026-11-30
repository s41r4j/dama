"""Merges M3's rows (DAMA-M on all LoCoMo test questions) with the final test's rows of the same questions and writes
M3_RESULTS.md. Light, runs anywhere:

    python merge_m3.py M3_OUT_DIR FINAL_OUT_DIR [REPORT_PATH]

M3_OUT_DIR holds .../methods/m3_<arm>_P4.jsonl; FINAL_OUT_DIR is experiments/dama_final_2026-11-10/out.
Rules: README.md next to this file (written before the run).
"""
import glob
import json
import sys
from pathlib import Path
import numpy as np

M3_DIR, FINAL_DIR = Path(sys.argv[1]), Path(sys.argv[2])
REPORT = Path(sys.argv[3]) if len(sys.argv) > 3 else M3_DIR / "M3_RESULTS.md"
AUDIT = Path(__file__).resolve().parents[1] / "data_locomo_audit/errors.json"
if not AUDIT.exists():
    AUDIT = FINAL_DIR.parents[1] / "data_locomo_audit/errors.json"


def rows(root, pat):
    out = {}
    for f in sorted(glob.glob(str(root / "**" / pat), recursive=True)):
        for r in map(json.loads, open(f)):
            if "qwen_correct" in r:
                out[r["qid"]] = r
    return list(out.values())


A = {"m_sel500_sum": rows(M3_DIR, "m3_m_sel500_sum_P4.jsonl"), "m_sel1500_sum": rows(M3_DIR, "m3_m_sel1500_sum_P4.jsonl"),
     "v5_add (this run)": rows(M3_DIR, "m3_v5_add_P4.jsonl"),
     "full_context (final test)": rows(FINAL_DIR, "final_full*_full_context_P4.jsonl"),
     "dama_v5_add (final test)": rows(FINAL_DIR, "final_dama_v5_add_P4.jsonl"),
     "dama_v6 (final test)": rows(FINAL_DIR, "final_dama_v6_P5.jsonl")}
norm = lambda q: " ".join(str(q).lower().split())
BAD = {(int(e["question_id"].split("_")[1]), norm(e["question"])) for e in json.load(open(AUDIT)) if e["error_type"] != "WRONG_CITATION"} if AUDIT.exists() else set()
bad = lambda r: (int(r["ci"]), norm(r["question"])) in BAD
c15, c14, c5 = (lambda r: True), (lambda r: r["cat"] != 5), (lambda r: r["cat"] == 5)
clean = lambda r: r["cat"] != 5 and not bad(r)


def acc(rs, f):
    xs = [bool(r["qwen_correct"]) for r in rs if f(r)]
    return f"{100 * np.mean(xs):.1f} ({len(xs)})" if xs else "—"


def paired(a, b, f, level=95.0):
    x = {r["qid"]: bool(r["qwen_correct"]) for r in a if f(r)}
    y = {r["qid"]: bool(r["qwen_correct"]) for r in b if f(r)}
    q = sorted(set(x) & set(y))
    if not q:
        return "—"
    d = np.array([y[k] - x[k] for k in q], float)
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, (100 - level) / 2), np.percentile(bs, 100 - (100 - level) / 2)
    return f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] n={len(q)} (W{int((d > 0).sum())}/L{int((d < 0).sum())})"


tok = lambda rs: np.mean([r["input_tokens"] for r in rs]) if rs else float("nan")
out = ["# DAMA-M on the LoCoMo test set (conversations 4-9, all questions)", "",
       "Reader Qwen3.5-9B, prompt P4 (dama_v6: P5), judge Qwen2.5-7B. Accuracy % (n). Primary metric: 1-5. Rows marked "
       "\"final test\" were read on 2026-11-10; the others in run M3. Second use of this test set.", "",
       "| arm | 1-5 | 1-4 | 1-4 clean | multi-hop | temporal | open-domain | single-hop | adversarial | reader tokens |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for n, rs in A.items():
    if rs:
        out.append(f"| {n} | {acc(rs, c15)} | {acc(rs, c14)} | {acc(rs, clean)} | "
                   + " | ".join(acc(rs, lambda r, c=c: r["cat"] == c) for c in (1, 2, 3, 4)) + f" | {acc(rs, c5)} | {tok(rs):.0f} |")
out += ["", "## Paired differences (row minus base; 95% bootstrap interval)", "",
        "| comparison | 1-5 | 1-4 | 1-4 clean | adversarial | tokens vs base |", "|---|---|---|---|---|---|"]
for base in ("full_context (final test)", "v5_add (this run)", "dama_v5_add (final test)", "dama_v6 (final test)"):
    for n in ("m_sel500_sum", "m_sel1500_sum", "v5_add (this run)"):
        if n != base and A[n] and A[base]:
            out.append(f"| {n} vs {base} | " + " | ".join(paired(A[base], A[n], f) for f in (c15, c14, clean, c5)) + f" | {100 * tok(A[n]) / tok(A[base]):.0f}% |")
out += ["", "## Goal 1 with two arms tested (97.5% interval, 1-5, against full context)", ""]
for n in ("m_sel500_sum", "m_sel1500_sum"):
    if A[n] and A["full_context (final test)"]:
        out.append(f"- {n}: {paired(A['full_context (final test)'], A[n], c15, level=97.5)}")
REPORT.write_text("\n".join(out) + "\n")
print("\n".join(out))

"""Builds the input dataset of run M4 from M3's and the final test's per-question rows. Light, runs anywhere:

    python prep_m4.py M3_METHODS_DIR FINAL_OUT_DIR OUT_DIR

M3_METHODS_DIR holds m3_<arm>_P4.jsonl; FINAL_OUT_DIR is experiments/dama_final_2026-11-10/out. Writes
judge_<arm>.jsonl (answers and protocol-judge labels, no contexts) and packets.jsonl (M3's reader context per arm).
"""
import glob
import json
import sys
from pathlib import Path

M3, FINAL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)


def rows(paths):
    out = {}
    for p in paths:
        for r in map(json.loads, open(p)):
            if r["qid"] in out:
                raise ValueError(f"{p}: {r['qid']} twice")
            out[r["qid"]] = r
    return out


SRC = {"m_sel500_sum": [M3 / "m3_m_sel500_sum_P4.jsonl"], "m_sel1500_sum": [M3 / "m3_m_sel1500_sum_P4.jsonl"],
       "v5_add_m3": [M3 / "m3_v5_add_P4.jsonl"],
       "full_context": sorted(glob.glob(str(FINAL / "full*/paper/methods/final_full*_full_context_P4.jsonl"))),
       "dama_v5_add": [FINAL / "dama/paper/methods/final_dama_v5_add_P4.jsonl"],
       "dama_v6": [FINAL / "dama/paper/methods/final_dama_v6_P5.jsonl"]}
A = {a: rows(p) for a, p in SRC.items()}
qids = set(A["m_sel500_sum"])
for a, rs in A.items():
    if set(rs) != qids:
        raise ValueError(f"{a}: {len(rs)} questions, not the {len(qids)} of m_sel500_sum")
    with open(OUT / f"judge_{a}.jsonl", "w") as f:
        for q in sorted(rs):
            r = rs[q]
            f.write(json.dumps({k: r[k] for k in ("qid", "ci", "cat", "question", "gold", "answer", "qwen_correct", "input_tokens")}) + "\n")
with open(OUT / "packets.jsonl", "w") as f:
    for q in sorted(qids):
        r = A["m_sel500_sum"][q]
        f.write(json.dumps({"qid": q, "ci": r["ci"], "cat": r["cat"], "question": r["question"], "gold": r["gold"],
                            "m_sel500_sum": r["context"], "m_sel1500_sum": A["m_sel1500_sum"][q]["context"],
                            "v5_add": A["v5_add_m3"][q]["context"]}) + "\n")
print({a: len(rs) for a, rs in A.items()}, "->", OUT)

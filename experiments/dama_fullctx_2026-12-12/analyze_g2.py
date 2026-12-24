"""G2 analysis exactly as G2_RULES.md: DAMA v1 (frozen sealed ua1500 rows) minus full context on the LME holdout,
paired by qid, bootstrap 10,000 resamples seed 0, PASS if the 95% lower end is above 0; tested only when all 272 are read.
usage: python analyze_g2.py [out_dir ...]   (default: every out_g2_*/ folder here)"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DAMA = HERE.parent / "dama_sealed_2026-12-03/out_sealed_lme/sealed_lme_holdout_ua1500.jsonl"


def boot(d, seed=0, n=10000):
    bt = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))


def checked_rows(paths):
    rows = {}
    for path in paths:
        with open(path) as source:
            for line in source:
                row = json.loads(line)
                qid = row["qid"]
                if qid in rows and rows[qid] != row:
                    raise ValueError(f"Conflicting G2 rows for {qid} in {path}")
                if not row.get("empty"):
                    labels = [row.get(key) for key in ("qwen_label", "llama_label")]
                    if None in labels or row.get("correct_mean") != sum(labels) / 2:
                        raise ValueError(f"Missing or inconsistent judge labels for {qid} in {path}")
                rows[qid] = row
    return rows


def main():
    dirs = sys.argv[1:] or sorted(glob.glob(str(HERE / "out_g2_*")))
    full = checked_rows(p for d in dirs for p in glob.glob(f"{d}/fullctx_holdout_*_full.jsonl"))
    dama = checked_rows([DAMA])
    extra = set(full) - set(dama)
    if len(dama) != 272 or extra:
        raise ValueError(f"Invalid holdout pairing: {len(dama)} v1 rows, {len(extra)} unknown full-context IDs")
    score = lambda r: 0.0 if r.get("empty") else float(r["correct_mean"])
    qs = sorted(full)
    d = np.array([dama[q]["correct_mean"] - score(full[q]) for q in qs])
    m, lo, hi = boot(d) if len(d) else (float("nan"),) * 3
    complete = len(qs) == 272
    verdict = ("PASS" if lo > 0 else "FAIL") if complete else "INCOMPLETE (no test)"
    out = ["# G2: DAMA v1 minus full context, LME holdout", "",
           f"- questions read (full): {len(qs)} of 272; empty answers: {sum(bool(full[q].get('empty')) for q in qs)}",
           f"- DAMA {100 * np.mean([dama[q]['correct_mean'] for q in qs]):.1f}, full {100 * np.mean([score(full[q]) for q in qs]):.1f} (same questions)",
           f"- DAMA - full: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (95%, paired bootstrap 10,000, seed 0)",
           f"- **G2: {verdict}**", "",
           f"- tokens read: DAMA median {np.median([dama[q]['input_tokens'] for q in qs]):.0f}, full median {np.median([full[q]['input_tokens'] for q in qs]):.0f}",
           f"- seconds per question (full): median {np.median([full[q].get('sec_per_q', np.nan) for q in qs]):.0f}", "",
           "| type | n | DAMA | full | DAMA - full [95%] |", "|---|---|---|---|---|"]
    for t in sorted({full[q]["type"] for q in qs}):
        tq = [q for q in qs if full[q]["type"] == t]
        dt = np.array([dama[q]["correct_mean"] - score(full[q]) for q in tq])
        tm, tl, th = boot(dt)
        out.append(f"| {t} | {len(tq)} | {100 * np.mean([dama[q]['correct_mean'] for q in tq]):.1f} | "
                   f"{100 * np.mean([score(full[q]) for q in tq]):.1f} | {100 * tm:+.1f} [{100 * tl:+.1f}, {100 * th:+.1f}] |")
    text = "\n".join(out) + "\n"
    print(text)
    if complete:
        (HERE / "G2_RESULT.md").write_text(text)


if __name__ == "__main__":
    main()

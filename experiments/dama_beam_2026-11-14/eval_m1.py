"""Run M, rule M1 (README "Run M"): msift1500 - ua1500_nosum on BEAM dev, paired cluster bootstrap by conversation.

Usage: python3 eval_m1.py OUT_DIR [OUT_DIR ...]     (the downloaded MemSifter runs, e.g. out_ms100 out_ms500a out_ms500b)

Control rows: run C's saved ua1500_nosum (out_c100, out_c500). Questions: the pre-declared half (index 0 of each type
in each conversation, 530 questions); the script reports, and refuses to call M1, if any of them is missing.
Scores x100. 10,000 resamples of conversations, seed 13.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_EXPECTED = 530


def rows(pattern):
    out = {}
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f):
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def boot(diffs_by_conv, n=10000, seed=13):
    convs = sorted(diffs_by_conv)
    sums = np.array([sum(diffs_by_conv[c]) for c in convs])
    cnts = np.array([len(diffs_by_conv[c]) for c in convs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(convs), size=(n, len(convs)))
    stats = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def compare(ms, ctl, qids, key):
    by = defaultdict(list)
    for q in qids:
        a, b = ms[q].get(key), ctl[q].get(key)
        if a is None or b is None:
            continue
        by[ms[q]["hid"]].append(100 * (a - b))
    return boot(by), sum(len(v) for v in by.values()), len(by)


def main(dirs):
    ctl = rows(HERE / "out_c100/paper/methods/beam_c100_ua1500_nosum.jsonl")
    ctl.update(rows(HERE / "out_c500/paper/methods/beam_c500_ua1500_nosum.jsonl"))
    ms = {}
    for d in dirs:
        ms.update(rows(Path(d) / "paper/methods/*_msift1500.jsonl"))
    want = sorted(q for q in ctl if q.endswith(":0"))
    have = [q for q in want if q in ms]
    print(f"control rows {len(ctl)}; index-0 half {len(want)} (expected {N_EXPECTED}); MemSifter rows on it {len(have)}")
    extra = sorted(set(ms) - set(want))
    if extra:
        print("MemSifter rows outside the half (ignored):", len(extra))
    complete = len(have) == len(want) == N_EXPECTED
    for label, sel in [("pooled", have),
                       ("100K", [q for q in have if q.startswith("beam100K")]),
                       ("500K", [q for q in have if q.startswith("beam500K")])]:
        if not sel:
            continue
        for key in ("score", "jq_score", "jl_score"):
            (m, lo, hi), n, c = compare(ms, ctl, sel, key)
            print(f"{label:6s} {key:9s} n={n:4d} convs={c:2d}  msift - ua = {m:+6.2f}  95% CI [{lo:+6.2f}, {hi:+6.2f}]")
    sc = lambda R, key: 100 * float(np.mean([R[q][key] for q in have if R[q].get(key) is not None]))
    print(f"means on the half: msift1500 {sc(ms, 'score'):.2f}, ua1500_nosum {sc(ctl, 'score'):.2f}")
    pe = [q for q in have if ms[q].get("evidence_share") is not None and ctl[q].get("evidence_share") is not None]
    if pe:
        print(f"evidence share, paired on {len(pe)} questions with gold lines: msift "
              f"{100 * np.mean([ms[q]['evidence_share'] for q in pe]):.1f}, ua {100 * np.mean([ctl[q]['evidence_share'] for q in pe]):.1f}")
    by_type = defaultdict(list)
    for q in have:
        by_type[ms[q]["type"]].append(100 * (ms[q]["score"] - ctl[q]["score"]))
    print("by type (mean diff):", {t: round(float(np.mean(v)), 1) for t, v in sorted(by_type.items())})
    (m, lo, hi), _, _ = compare(ms, ctl, have, "score")
    if not complete:
        print("M1 NOT CALLED: the half is not fully covered.")
    else:
        verdict = "DAMA beats MemSifter" if hi < 0 else ("MemSifter beats DAMA (reported as a loss)" if lo > 0 else "no claim (CI spans 0)")
        print("M1:", verdict)


if __name__ == "__main__":
    main(sys.argv[1:])

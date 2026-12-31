"""Paired McNemar + bootstrap + token-budget summary report for sealed Goal 2 LongMemEval-S arms.

Reads the sealed JSONL files without modifying any data; reports individual paired comparisons
(no averaging over surviving arms, per Goal 2 protocol) plus token usage and exact McNemar p-values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEALED = HERE.parent / "dama_sealed_2026-12-03/out_sealed_lme"


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b = DAMA wins, c = baseline wins)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def load_arm(path: Path) -> dict[str, dict]:
    return {r["qid"]: r for r in (json.loads(ln) for ln in path.open() if ln.strip())}


def main():
    base = load_arm(SEALED / "sealed_lme_holdout_ua1500.jsonl")
    ids = sorted(base)
    y_base = np.array([base[q]["correct_mean"] for q in ids], dtype=float)
    draws = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))

    arms = [
        ("DAMA v1 (ua1500)", SEALED / "sealed_lme_holdout_ua1500.jsonl"),
        ("RAG (Qwen3-Emb-0.6B)", SEALED / "sealed_lme_holdout_rag1500.jsonl"),
        ("Vector (BGE-small)", SEALED / "sealed_lme_holdout_dense1500.jsonl"),
        ("Mem0 (legacy 2026-bug)", HERE / "out/mem0.jsonl"),
        ("Mem0 (mem0_fixed)", HERE / "out/mem0_fixed.jsonl"),
        ("LightMem", HERE / "out/lightmem.jsonl"),
        ("ENGRAM", HERE / "out/engram.jsonl"),
    ]

    print(f"{'Arm':<26} {'Acc%':>6} {'Delta pp':>9} {'95% CI':>18} {'W/L':>8} {'McNemar p':>10} {'MeanTok':>8} {'MaxTok':>7}")
    print("-" * 100)
    for label, path in arms:
        if not path.exists():
            continue
        rows = load_arm(path)
        if set(rows) != set(ids):
            print(f"{label:<26} INCOMPLETE ({len(rows)}/{len(ids)})")
            continue
        y = np.array([rows[q]["correct_mean"] for q in ids], dtype=float)
        toks = [int(rows[q]["input_tokens"]) for q in ids]
        acc = float(y.mean() * 100)
        if label.startswith("DAMA"):
            print(f"{label:<26} {acc:6.2f} {'—':>9} {'—':>18} {'—':>8} {'—':>10} {np.mean(toks):8.1f} {max(toks):7d}")
            continue
        delta = 100.0 * (y_base - y)
        lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        wins = int(np.sum(y_base > y))
        losses = int(np.sum(y > y_base))
        p_val = exact_mcnemar_p(wins, losses)
        print(f"{label:<26} {acc:6.2f} {delta.mean():+9.2f} [{lo:+6.2f}, {hi:+6.2f}] {wins:3d}/{losses:<3d} {p_val:10.4g} {np.mean(toks):8.1f} {max(toks):7d}")


if __name__ == "__main__":
    main()

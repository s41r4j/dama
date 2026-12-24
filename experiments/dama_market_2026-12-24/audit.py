"""Check sealed rows and compute question-paired differences. No inference."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEALED = ROOT.parent / "dama_sealed_2026-12-03/out_sealed_lme"
METHODS = ("rag1500", "dense1500", "mem0", "memrouter", "a_mem", "memoryos",
           "lightmem", "engram", "graphiti_zep")
FIELDS = ("bench", "question", "gold", "type", "abs")


def index(rows, arm, ref=None):
    result = {}
    for row in rows:
        q = row["qid"]
        if q in result or row["method"] != arm or row["bench"] != "lme":
            raise ValueError(f"{arm} duplicate or wrong method/benchmark {q}")
        if ref is not None and (q not in ref or any(row[k] != ref[q][k] for k in FIELDS)):
            raise ValueError(f"{arm} mismatched item {q}")
        labels = [row[k] for k in ("qwen_label", "llama_label")]
        if (any(type(v) is not bool for v in labels)
                or row["correct_mean"] != sum(labels) / 2
                or type(row["input_tokens"]) is not int
                or not 0 <= row["input_tokens"] <= 1500
                or not (row["raw"] or "").strip()):
            raise ValueError(f"{arm} invalid result {q}")
        result[q] = row
    if ref is not None and result.keys() != ref.keys():
        raise ValueError(f"{arm} incomplete")
    return result


def compare(scores):
    base = scores["ua1500"]
    draws = np.random.default_rng(0).integers(0, len(base), (10000, len(base)))
    def paired(other):
        delta = 100 * (base - other)
        low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        return dict(accuracy=float(other.mean()*100), difference=float(delta.mean()),
                    interval=[float(low), float(high)])
    missing = [k for k in METHODS if k not in scores]
    return dict(dama=float(base.mean()*100), missing=missing,
                individual={k: paired(scores[k]) for k in METHODS if k in scores},
                market=None if missing else paired(np.mean([scores[k] for k in METHODS], axis=0)))


def audit():
    scores = {}
    ref = None
    for arm in ("ua1500", *METHODS):
        if arm in ("ua1500", "rag1500", "dense1500"):
            path = SEALED / f"sealed_lme_holdout_{arm}.jsonl"
        else:
            path = ROOT / "out" / f"{arm}.jsonl"
            if not path.exists():
                continue
        with path.open() as f:
            records = index((json.loads(line) for line in f), arm, ref)
        ids = sorted(records)
        if ref is None:
            ref = records
            if len(ids) != 272 or hashlib.sha256(" ".join(ids).encode()).hexdigest()[:16] != "c85adf4db1a7fb8e":
                raise ValueError("wrong holdout")
        scores[arm] = np.array([records[q]["correct_mean"] for q in ids], dtype=float)
    return compare(scores)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))

"""LME dev all-evidence coverage at 1,500 tokens for saved FastNet checkpoints.

Usage: python eval_fast.py cache/fastnet_TAG [...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_fast as T
import fastlib as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--allow-mismatch", action="store_true")
    a = ap.parse_args()
    dev = T.load("lme_dev")
    rows, means = dev["rows"], dev["line_means"]

    def check(error):
        if not a.allow_mismatch:
            raise error
        print(f"Warning: {error}")

    checkpoints = []
    for d in a.dirs:
        saved = json.loads((d / "fastnet.json").read_text())
        info = saved.get("args", {})
        try:
            T.validate_cache_meta(dev.get("meta") or {}, {**info, **saved}, f"lme_dev vs {d}")
        except ValueError as exc:
            check(exc)
        checkpoints.append((d, info))

    teacher = T.load_s0() if T.S0_PATH.exists() else {}
    qids = {r["qid"] for r in rows}
    missing, extra = qids - teacher.keys(), teacher.keys() - qids
    if missing or extra or len(qids) != len(rows) or not T.S0_PATH.exists():
        check(ValueError(f"S0 QID parity failed for {T.S0_PATH}: {len(missing)} missing, "
                         f"{len(extra)} extra, {len(rows) - len(qids)} duplicate dev QIDs"))
    v = [teacher[r["qid"]] for r in rows if teacher.get(r["qid"]) is not None]
    if v:
        print(f"shipped selector (S0, T4): {np.mean(v):.4f} n {len(v)}")
    else:
        print("shipped selector (S0, T4): no measured coverage for these QIDs")
    print("pool order (rrf):", T.coverage(rows, lambda r: np.asarray(r["feats"], dtype=np.float32)[:, 2]))
    print("ColBERT MaxSim:  ", T.coverage(rows, lambda r: np.asarray(r["ms"], dtype=np.float32).sum(1)))
    print("in pool at all:  ", round(float(np.mean([r["missing"] == 0 for r in rows if r["evidence"]])), 4))
    for d, info in checkpoints:
        net = F.FastNet(d=int(info.get("d", 128)), layers=int(info.get("layers", 2)), pos=bool(info.get("pos", 0)),
                        dim=int(info.get("dim", F.DIM)), win_head=bool(info.get("win_head", False)))
        net.load_state_dict(torch.load(d / "fastnet.pt", map_location="cpu"))
        p = T.predict(net, rows, means, "cpu")
        print(d.name, T.coverage(rows, lambda r: p[r["qid"]]))


if __name__ == "__main__":
    main()

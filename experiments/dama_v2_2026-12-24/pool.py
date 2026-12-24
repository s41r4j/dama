"""Separate candidate misses from packing misses in the saved Stage 1B Arm B dev run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"dama_fast_2026-12-13/out_colab_stage1b"
for bench in ("beam", "locomo", "lme"):
    rows = json.loads((ROOT/f"B_{bench}.json").read_text())["rows"]
    ids = json.loads((ROOT/f"{bench}_qids.json").read_text())
    assert len(rows) == len(ids) == len(set(ids))
    assert {r["qid"] for r in rows} == set(ids)
    assert all(0 <= r["packet_hits"] <= r["candidate_hits"] <= r["annotated"] for r in rows)
    print(bench, dict(annotated=sum(r["annotated"] > 0 for r in rows),
                      candidate_miss=sum(r["candidate_hits"] < r["annotated"] for r in rows),
                      packing_miss=sum(r["candidate_hits"] == r["annotated"] > r["packet_hits"] for r in rows)))

"""Validate private P4 reader artifacts without printing memories or answers."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))

from dama_model.memory import parse_answer
from dmbm.systems import base


def verify(folder):
    assert json.loads((folder / "status.json").read_text()) == {"engram": 0}
    assert getattr(base._TT, "name", None) == "o200k_base"
    for qid, sessions, turns in (("01493427", 47, 487), ("0a995998", 44, 484)):
        row = json.loads((folder / f"engram_{qid}.json").read_text())
        assert row["qid"] == qid and row["done"] == sessions and not row["truncated"]
        assert row["outcomes"]["route/stop/parsed"] == turns
        assert row["unique"] == sum(row["outcomes"].values())
        assert all(k.endswith("/stop/parsed") for k in row["outcomes"])
        assert not row["invalid_routes"] and not row["malformed"]
        assert 0 < row["matched_records"] <= row["native_records"] <= 25
        assert 0 < base.ntok(row["packet"]) == row["matched_tokens"] <= row["matched_limit"] == 1500
        assert parse_answer(row["raw"]).strip()
        print(qid, "native tokens", row["tokens"], "matched", row["matched_tokens"],
              "records", row["matched_records"], "reader response parsed, unjudged")


if __name__ == "__main__":
    verify(HERE / "out_engram_read")

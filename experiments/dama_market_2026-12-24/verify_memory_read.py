"""Check both private method responses without logging answers or histories."""
from verify_engram_read import HERE, base, json, parse_answer


def verify(folder):
    status = json.loads((folder/"status.json").read_text())
    print("Child status", status)
    assert base._TT.name == "o200k_base"
    for method in ("mem0", "lightmem"):
        assert status[method] == 0
        report = json.loads((folder/f"{method}_0a995998.json").read_text())
        assert report["qid"] == "0a995998" and report["done"] == 44
        assert report["nonempty"] and not report["truncated"]
        assert not report["usage"].get("length_stops") and report["usage"]["llm_calls"] > 0
        assert 0 < base.ntok(report["packet"]) == report["matched_tokens"] == report["tokens"] <= 1500
        assert parse_answer(report["raw"]).strip()
        print(method, report["tokens"], "tokens", report["usage"]["llm_calls"], "writer calls, unjudged")


if __name__ == "__main__":
    verify(HERE / "out_memory_read")

"""Compare compact replay with matched originals by benchmark and policy on dev."""
import json
from statistics import mean
from compact_reader import compact_text
from fallback_audit import matched_rows, ROOT
from matched_reader import fingerprint


def breakdown():
    rows = matched_rows()
    results = {}
    used = set()
    for bench in ("lme", "beam", "locomo"):
        source = ROOT / "out_compact_reader_23" / f"compact_{bench}_complete.json"
        scores = {}
        for r in json.loads(source.read_text()):
            key = fingerprint(bench, r)
            assert key not in scores and r["rendered_tokens"] <= 1500
            assert r["score"] == (r["qwen_label"] + r["llama_label"]) / 2
            scores[key] = r["score"]
        dates = {r["qid"]: r.get("date") for r in json.loads(
            (ROOT / f"out_kaggle_stage2/deadline_{bench}_complete.json").read_text())}
        for (b, q, policy), r in rows.items():
            if b != bench:
                continue
            old = new = r["score"]
            changed = r["rendered_tokens"] > 1500
            if changed:
                key = fingerprint(b, dict(r, date=dates[q], packet=compact_text(r)))
                new = scores[key]
                used.add(key)
            for group in (bench, "all"):
                results.setdefault((policy, group), []).append((old, new, changed))
        assert set(scores) <= used
    assert len(used) == 415
    for (policy, group), pairs in sorted(results.items()):
        old, new, changed = zip(*pairs)
        print(policy, group, len(pairs), "changed", sum(changed),
              "original %.4f compact %.4f" % (100 * mean(old), 100 * mean(new)),
              "higher", sum(a < b for a, b, _ in pairs),
              "lower", sum(a > b for a, b, _ in pairs))


if __name__ == "__main__":
    breakdown()

"""Assemble deduplicated uncached Step 1 + Step 2 dev prompts from private Kaggle CPU outputs."""
import gzip
import json
from pathlib import Path

from matched_reader import fingerprint


def compact_jobs():
    root = Path(__file__).resolve().parent
    inputs = Path("/kaggle/input")
    manifest = json.loads((root / "compact_keys.json").read_text())
    expected = {(src, b, q, a): h for src, b, q, a, h in manifest}
    assert len(expected) == len(manifest) == len(set(expected.values())) > 0

    bases = {}
    for bench in ("lme", "beam", "locomo"):
        source, = inputs.rglob(f"deadline_{bench}_complete.json")
        rows = json.loads(source.read_text())
        allowed = sorted(json.loads((root / f"{bench}_qids.json").read_text()))
        assert sorted(x["qid"] for x in rows) == allowed
        bases[bench] = {x["qid"]: x for x in rows}

    jobs = {"lme": [], "beam": [], "locomo": []}
    for src_name in sorted({key[0] for key in expected}):
        src_path, = inputs.rglob(src_name)
        with gzip.open(src_path, "rt", encoding="utf-8") as f:
            rows = json.load(f)["rows"]
        for r in rows:
            key = (src_name, r["bench"], r["qid"], r["arm"])
            if key not in expected:
                continue
            want_digest = expected.pop(key)
            bench = r["bench"]
            assert r["budget_tokens"] <= 1500 and r["rendered_tokens"] <= 1500 and r["rules"]
            base = bases[bench][r["qid"]]
            assert base["question"] == r["question"]
            row = dict(base, packet=r["packet"], rules=r["rules"], rendered_tokens=r["rendered_tokens"])
            for field in (
                "answer", "score", "qwen_label", "llama_label", "correct", "qwen_correct",
                "judge_raw", "judge_unparsed", "f1", "qwen_label_unparsed", "llama_label_unparsed",
            ):
                row.pop(field, None)
            got_digest = fingerprint(bench, row)
            assert got_digest == want_digest, f"Digest mismatch for {key}: {got_digest} != {want_digest}"
            jobs[bench].append(row)

    assert not expected, f"Missing {len(expected)} expected Step 3 dev inputs"
    print("v2_step3 uncached counts:", {b: len(v) for b, v in jobs.items()}, flush=True)
    return jobs, {f"v2step{STEP}_{b}": v for b, v in jobs.items() if v}

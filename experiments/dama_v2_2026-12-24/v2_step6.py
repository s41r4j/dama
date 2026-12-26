"""Stage a private reader or verify the exact Step 6 manifest and paired results."""
import gzip
import json
import sys
from pathlib import Path

from v2_step3_report import HERE, _validate, fingerprint, load_scores, report_file

PAIRS = {
    "calib": [("adapt", "adapt_gate"), ("adapt_gate", "exch_tail"), ("adapt", "exch_tail")],
    "step5": [("adapt", "det_ctrl")],
}


def inputs(mode):
    return HERE / f"out_{mode}_cpu/{mode}_cpu.json.gz"


def manifest():
    key, scores = load_scores()
    seen = set(scores)
    jobs = []
    for mode, pairs in PAIRS.items():
        arms = {a for pair in pairs for a in pair}
        with gzip.open(inputs(mode), "rt") as f:
            rows = json.load(f)["rows"]
        expected = {(b, q, a) for b in ("lme", "beam", "locomo")
                    for q in json.loads((HERE.parent / "dama_fast_2026-12-13" / "out_colab_stage1b" / f"{b}_qids.json").read_text())
                    for a in arms}
        for r in rows:
            if r["arm"] not in arms:
                continue
            expected.remove((r["bench"], r["qid"], r["arm"]))
            assert 0 < r["rendered_tokens"] <= 1500 and r["budget_tokens"] <= 1500
            h = key(r["bench"], r)
            if h not in seen:
                seen.add(h)
                jobs.append([inputs(mode).name, r["bench"], r["qid"], r["arm"], h])
        assert not expected
    return jobs


def verified_scores():
    expected = {j[-1] for j in manifest()}
    key, scores = load_scores()
    for b in ("lme", "beam", "locomo"):
        path = HERE / f"out_step6_reader/v2step6_{b}_complete.json"
        if path.exists():
            for r in json.loads(path.read_text()):
                _validate(b, r)
                h = fingerprint(b, r)
                expected.remove(h)
                scores[h] = r["score"]
    assert not expected, len(expected)
    return key, scores


def verify():
    key, scores = verified_scores()
    for mode, pairs in PAIRS.items():
        report_file(inputs(mode), pairs, key, scores)


if __name__ == "__main__":
    if sys.argv[1:] == ["stage"]:
        from pack_v2_step3_reader import main
        main(manifest(), step=6)
    else:
        verify()

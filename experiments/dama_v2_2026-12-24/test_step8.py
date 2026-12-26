import hashlib

import pytest

from v2_step8 import ARMS, audit


def test_audit_deduplicates_and_rejects_incomplete_pairs():
    def row(arm):
        return dict(bench="beam", qid="q", hid="h", arm=arm, packet="text", question="?",
                    rules="rules", budget_tokens=5, rendered_tokens=5, ids=["1"],
                    sha=hashlib.sha256(b"text").hexdigest(), ms=1, degraded=False,
                    evidence_total=1, evidence_all=True)
    left, right = map(row, ARMS)

    def check(rows, cached=()):
        return audit({"rows": rows}, {("beam", "q"): "?"}, lambda b, r: r["sha"], cached)
    assert len(check([left, right])) == 1
    assert check([left, right], [left["sha"]]) == []
    for bad in ([left], [left, dict(right, packet="altered")],
                [left, dict(right, rendered_tokens=1501)], [left, dict(right, rules="other")]):
        with pytest.raises(AssertionError):
            check(bad)
    with pytest.raises(KeyError):
        check([left, left, right])

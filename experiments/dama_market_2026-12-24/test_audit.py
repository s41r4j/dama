import numpy as np
import pytest

from audit import METHODS, compare, index


def test_missing_arm_blocks_mean_and_complete_is_question_paired():
    scores = {arm: np.array([0., 1.]) for arm in METHODS[:-1]}
    scores["ua1500"] = np.array([0., 1.])
    assert compare(scores)["market"] is None
    scores[METHODS[-1]] = np.array([0., 1.])
    assert compare(scores)["market"]["interval"] == [0, 0]
    scores[METHODS[-1]] = np.array([0., 0.])
    assert compare(scores)["market"]["difference"] == pytest.approx(50/9)


def test_reject_bad_rows():
    row = dict(qid="id", method="mem0", bench="lme", question="?", gold="g",
               type="t", abs=False, qwen_label=True, llama_label=False,
               correct_mean=.5, input_tokens=1500, raw="answer")
    ref = index([row], "mem0")
    for rows in ([], [row, row], *([dict(row, **change)] for change in
            [dict(gold="other"), dict(qwen_label=1), dict(correct_mean=1),
             dict(input_tokens=1501), dict(raw=" ")])):
        with pytest.raises(ValueError):
            index(rows, "mem0", ref)

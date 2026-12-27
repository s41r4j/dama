import pytest

from judge_worker import strict_client
from judge_batch import check


def test_only_explicit_verdicts():
    for value in ("yes", " NO. ", "Yes!"):
        assert strict_client(lambda _: ([value], [], []))([{}])[0] == [value]
    for value in ("", "yes and no", None, "perhaps"):
        with pytest.raises(ValueError):
            strict_client(lambda _: ([value], [], []))([{}])


def test_require_both_labels_and_matching_input():
    job = dict(method="m", qid="q", digest="a")
    label = dict(digest="a", qwen=1, llama=0)
    check([job], [label])
    for bad in (dict(label, digest="b"), dict(label, llama=None), dict(label, qwen=2)):
        with pytest.raises(AssertionError):
            check([job], [bad])

import pytest

from dev_history import prefix_packet
from dmbm.systems.base import lines, ntok


def test_complete_prefix_with_profile():
    head = "USER PROFILE: test\n"
    items = [("May", "First page\ncontinued"), ("June", "next page " * 100)]
    first = head + lines(items[:1])
    assert prefix_packet(head, items, ntok(first)) == (first, 1)
    assert prefix_packet(head, items) == (head + lines(items), 2)
    with pytest.raises(ValueError):
        prefix_packet(head, items, ntok(first)-1)


@pytest.mark.parametrize("reasons,limits,recovered", [
    (["stop"], [100], 0),
    (["length", "stop"], [100, 300], 1),
    (["length", "length"], [2000, 4096], 0),
])
def test_bounded_writer_retry(reasons, limits, recovered):
    from types import SimpleNamespace
    from dev_history import retry_writer
    calls = []
    stats = dict(attempts=0, recovered=0, limits=[])
    def create(**kwargs):
        calls.append(kwargs["max_tokens"])
        choice = SimpleNamespace(finish_reason=reasons[len(calls)-1],
                                 message=SimpleNamespace(content="ok"))
        return SimpleNamespace(choices=[choice])
    result = retry_writer(create, stats)(max_tokens=limits[0])
    assert calls == limits
    assert result.choices[0].finish_reason == reasons[-1]
    assert stats["attempts"] == len(limits)-1 and stats["recovered"] == recovered

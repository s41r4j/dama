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

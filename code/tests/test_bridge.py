import pytest

from dama_model.bridge import bridge_packet
from dama_model.memory import Turn, ntok


def history(session="2", speaker="user"):
    return [Turn("a", "1", "1 May 2023", "user", "My mentor is Elena."),
            Turn("d", "1", "1 May 2023", "assistant", "unrelated " * 200),
            Turn("b", session, "2 May 2023", speaker, "Elena teaches pottery.")]


def test_bridge_adds_missing_evidence_and_preserves_source():
    result = bridge_packet("Does my mentor teach pottery?", history(), ["a", "d"], 100)
    assert result.ids == ("a", "b")
    assert (result.anchor, result.entity, result.target) == ("a", "elena", "b")
    assert ntok(result.text) == result.tokens <= 100


def test_no_unjustified_or_overbudget_link():
    q = "Does my mentor teach pottery?"
    assert bridge_packet(q, history(), ["a"], 5) is None
    assert bridge_packet(q, history(session="1"), ["a"]) is None
    assert bridge_packet(q, history(speaker="assistant"), ["a"]) is None
    assert bridge_packet(q, history(), ["a", "b"]) is None
    assert bridge_packet("Who is my mentor?", history(), ["a"]) is None
    with pytest.raises(ValueError):
        bridge_packet(q, history() * 2, ["a"])

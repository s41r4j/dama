import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dama_agent.fake import FakeTier1
from dama_agent.hybrid import SparseIndex
from dama_model.advice import ADVICE_RULE, advice_request, recover_user_turn
from dama_model.memory import DamaMemory, ntok, pair_text, render


def turns():
    return [{"dia": f"s:{i}", "session": "s", "date": "7 May 2025", "date_raw": "7 May 2025",
             "speaker": speaker, "text": text, "i": i}
            for i, (speaker, text) in enumerate([
                ("user", "I enjoy kayaking on rivers."),
                ("assistant", "We can discuss different travel activities."),
                ("assistant", "You could play board games with your friends."),
                ("assistant", "Looking forward to hearing where you go next!"),
                ("assistant", "How has the weather been this week?"),
                ("user", "I prefer stand-up comedy shows with storytelling.")
            ])]


def test_lookup_respects_owner_and_budget():
    history = turns()
    index = SparseIndex()
    index.add([pair_text(t) for t in history])
    selected = [0, 1, 2, 3]
    costs = [10] * len(history)
    q = "Can you recommend comedy shows?"
    result, added = recover_user_turn(q, history, selected, costs, index, 40)
    assert added == "s:5" and result == [0, 2, 3, 5]
    assert recover_user_turn(q, history, result, costs, index, 40) == (result, None)
    # Insufficient space when the candidate exceeds the per-turn allowance.
    costs[5] = 11
    assert recover_user_turn(q, history, selected, costs, index, 40) == (selected, None)
    assert recover_user_turn("Any tips?", history, selected, costs, index, 40) == (selected, None)


def test_normal_entry_points_and_default_parity():
    fake = FakeTier1()
    history = turns()
    def select(items):
        return [np.asarray([0 if "comedy" in line else 1 for line in lines]) for _, lines in items], [0.9] * len(items)
    budget = max(sum(ntok(render(t)) + 1 for t in history[:4]), 4 * (ntok(render(history[-1])) + 1))
    enc = lambda x: fake.embed(list(x))
    mem = DamaMemory(enc, enc, select, budget=budget)
    mem.add(history)
    q = "Can you recommend comedy shows?"
    baseline = mem.packet(q, "assistant")
    system = mem.messages(q, "assistant", packet=baseline)[0]["content"]
    mem.advice_mode = "both"
    two_people = mem.packet(q)
    assert baseline["ids"] == two_people["ids"]
    captured = []
    def reply(messages, cap):
        captured.append((messages, cap))
        return "NOTES: previous request\nANSWER: A storytelling special."
    answer = mem.ask(q, reply, style="assistant")
    assert answer["packet"]["tokens"] <= budget
    assert "s:5" in answer["packet"]["ids"]
    assert captured[0][0][0]["content"] == system + ADVICE_RULE
    assert answer["packet"]["text"] in captured[0][0][1]["content"]
    assert mem.messages("Where did I go?", "assistant", packet=baseline)[0]["content"] == system
    with pytest.raises(ValueError, match="advice_mode"):
        DamaMemory(enc, enc, advice_mode="missing")
    assert not advice_request(q, "two_people")


def test_streaming_index_matches_full_rebuild_and_recovers_after_failure(monkeypatch):
    fake = FakeTier1()
    batches = []
    def encode(xs):
        batches.append(list(xs))
        return fake.embed(list(xs))
    qenc = lambda xs: fake.embed(list(xs), query=True)
    mem = DamaMemory(encode, qenc)
    assert mem.packet("anything?", "assistant")["ids"] == []
    data = turns()
    # Two interleaved sessions require links across append boundaries.
    for i,t in enumerate(data):
        t["session"] = str(i % 2)
    mem.add(data[:3])
    mem.packet("comedy?", "assistant")
    mem.add(data[3:5])
    mem.packet("comedy?", "assistant")
    assert list(map(len, batches)) == [3, 2]
    assert batches[1][0].startswith(data[1]["text"] + "\n")
    assert mem._reader.prev == [-1, -1, 0, 1, 2]
    before = len(mem.turns)
    with pytest.raises(KeyError):
        mem.add([data[-1], {}])
    assert len(mem.turns) == before
    mem.add(data[5:])
    def fail(*args, **kwargs):
        raise RuntimeError("simulated interrupted index append")
    monkeypatch.setattr(mem._reader.sparse, "add", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        mem.packet("comedy?", "assistant")
    one = DamaMemory(encode, qenc)
    one.add(data)
    assert mem.packet("comedy?", "assistant")["text"] == one.packet("comedy?", "assistant")["text"]
    assert mem._reader.prev == one._reader.prev
    assert mem._reader.next == one._reader.next


def test_turn_snapshot_and_duplicate_rejection_are_atomic():
    fake = FakeTier1()
    mem = DamaMemory(fake.embed, fake.embed, turns=turns()[:1])
    original = mem.packet("kayaking")["text"]
    incoming = turns()[1]
    mem.add([incoming])
    incoming["text"] = "external edit"
    with pytest.raises(TypeError):
        mem.turns[0]["text"] = "edit"
    with pytest.raises(ValueError, match="duplicate"):
        mem.add([turns()[2], turns()[1]])
    assert len(mem.turns) == 2
    assert "external edit" not in mem.packet("travel")["text"]
    assert "kayaking" in original


def test_provenance_rejects_wrong_role_and_invalid_quote():
    from dama_model.provenance import grounded_source
    history = turns()
    assert grounded_source('{"source_id":"s:1","quote":"travel activities"}', history) == (None, "invalid_source")
    assert grounded_source('{"source_id":"s:5","quote":"misquoted sentence"}', history) == (None, "invalid_source")
    assert grounded_source('{"source_id":"foreign","quote":"comedy"}', history) == (None, "invalid_source")
    assert grounded_source('["s:5", "comedy"]', history) == (None, "malformed")
    assert grounded_source('{"source_id":null,"quote":null}', history) == (None, "no_source")
    wrapped = '```json\n{"source_id":"s:5","quote":"stand-up comedy shows"}\n```'
    assert grounded_source(wrapped, history) == (history[-1], "accepted")
    assert grounded_source(wrapped + "prose", history) == (None, "malformed")


def test_provenance_reader_gets_only_checked_turn():
    from dama_model.provenance import NO_PREFERENCE, PLAN_TOKENS
    fake = FakeTier1()
    mem = DamaMemory(fake.embed, fake.embed, turns=turns(), advice_mode="provenance")
    q = "Can you recommend comedy shows?"
    calls = []

    def generate(messages, cap):
        calls.append((messages, cap))
        if cap == PLAN_TOKENS:
            return '{"source_id":"s:5","quote":"stand-up comedy shows"}'
        assert "kayaking" not in messages[-1]["content"]
        return "ANSWER: Try a storytelling stand-up special."

    result = mem.ask(q, generate, "assistant")
    assert len(calls) == 2
    assert result["source_id"] == "s:5"
    assert result["answer"] == "Try a storytelling stand-up special."
    result = mem.ask(q, lambda *_: '{"source_id":"s:1","quote":"travel"}', "assistant")
    assert result["answer"] == NO_PREFERENCE
    assert result["provenance"] == "invalid_source"


def test_contextual_provenance_preserves_packet_after_source_validation():
    from dama_model.provenance import PLAN_TOKENS
    fake = FakeTier1()
    mem = DamaMemory(fake.embed, fake.embed, turns=turns(), advice_mode="provenance_context")
    def generate(messages, cap):
        if cap == PLAN_TOKENS:
            return '{"source_id":"s:5","quote":"stand-up comedy shows"}'
        content = messages[-1]["content"]
        assert "Additional conversation context" in content and "I enjoy kayaking" in content
        assert '"dia": "s:5"' in content
        return "ANSWER: Try a storytelling special."

    answer = mem.ask("Can you recommend comedy shows?", generate, "assistant")
    assert answer["source_id"] == "s:5"
    assert answer["answer"] == "Try a storytelling special."

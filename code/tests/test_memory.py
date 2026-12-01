"""Unit tests for dama_model.memory (fake encoders and a fake selector). Run: python tests/test_memory.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from dama_agent.fake import FakeTier1
from dama_model.memory import PACKET_HEAD, DamaMemory, Turn, key_texts, ntok, parse_answer, render

FAKE = FakeTier1()
TEXTS = ["Hey Melanie! How are you doing today?", "Great, I painted a sunrise over the lake last year.",
         "I went to the LGBTQ support group yesterday.", "That sounds lovely, Caroline.",
         "My cat Miso is grey and very lazy.", "We went camping near the mountains with the kids in June."] * 5


def memory(selector=None, budget=60):
    m = DamaMemory(lambda xs: FAKE.embed(list(xs)), lambda xs: FAKE.embed(list(xs), query=True), selector, budget=budget)
    m.add([Turn(f"D{k // 6 + 1}:{k % 6 + 1}", f"s{k // 6}", f"{k // 6 + 1} May 2023", ["Caroline", "Melanie"][k % 2], t,
                date_raw=f"1:56 pm on {k // 6 + 1} May, 2023") for k, t in enumerate(TEXTS)])
    return m


def test_packet_is_in_date_order_and_within_budget():
    m = memory()
    pk = m.packet("When did Caroline go to the support group?")
    pos = {t["dia"]: t["i"] for t in m.turns}
    assert pk["ids"] == sorted(pk["ids"], key=pos.get)
    assert 0 < pk["tokens"] <= 60
    assert pk["text"].startswith(PACKET_HEAD) and pk["evidence_p"] is None


def test_selector_scores_decide_the_packet():
    seen = []

    def sel(items):                                   # keep only lines that mention the cat
        seen.extend(items)
        return [np.array([1.0 if "Miso" in l else 0.0 for l in lines]) for _, lines in items], [0.9] * len(items)
    m = memory(sel, budget=60)
    pk = m.packet("What colour is the cat?")
    assert pk["evidence_p"] == 0.9
    text = {t["dia"]: t["text"] for t in m.turns}
    assert sum("Miso" in text[d] for d in pk["ids"]) == 2 and len(pk["ids"]) == 2     # two 26-token lines fill 60
    q, lines = seen[0]
    assert not any(l.startswith("[m:") for l in lines)        # the selector reads lines without ids (contract)


def test_dense_key_carries_the_previous_turn_of_the_session():
    m = memory()
    k = key_texts(m.turns)
    assert k[0] == "Caroline: " + TEXTS[0]
    assert k[1].startswith(TEXTS[0][:200] + "\n") and k[6] == "Caroline: " + TEXTS[0]   # new session: no previous turn


def test_time_notes_only_in_the_packet_text():
    m = memory()
    t = m.turns[2]
    assert "yesterday" in render(t) and render(t, True) != render(t)
    assert ntok("abc <|endoftext|>") > 0


def test_parse_answer():
    assert parse_answer("NOTES: x\nANSWER: 7 May 2023\nmore") == "7 May 2023"
    assert parse_answer("<think>\n\n</think>\nNOTES: a\nb") == "b"


def test_messages_styles():
    m = memory()
    two = m.messages("Q?")
    asst = m.messages("Q?", style="assistant", current_date="2023/09/01")
    assert "two people" in two[0]["content"] and "CURRENT DATE" not in two[1]["content"]
    assert "AI assistant" in asst[0]["content"] and "CURRENT DATE: 2023/09/01" in asst[1]["content"]
    assert two[1]["content"].endswith("QUESTION: Q?\nNOTES:")


def test_cli_history_names_turns_and_builds_a_packet():
    from dama_model.__main__ import read_history
    h = read_history(str(Path(__file__).resolve().parents[1] / "dama_model" / "example_history.json"))
    assert [t["id"] for t in h[:3]] == ["s1:1", "s1:2", "s1:3"] and h[4]["id"] == "s2:1"
    m = DamaMemory(lambda xs: FAKE.embed(list(xs)), lambda xs: FAKE.embed(list(xs), query=True), budget=200)
    m.add(h)
    pk = m.packet("What is the cat called?")
    assert pk["ids"] and set(pk["ids"]) <= {t["id"] for t in h} and set(pk["ms"]) >= {"pool", "select", "pack"}
    m2 = DamaMemory(m.encode_docs, m.encode_query)
    m2.add([{k: v for k, v in t.items() if k != "id"} for t in h])        # the API names turns as the CLI does
    assert [t["dia"] for t in m2.turns] == [t["id"] for t in h]


def test_repeated_sessions_get_their_own_ids():
    """Rule R: a session that appears twice keeps both copies; the second is renamed "<session>~2:<n>"."""
    from dama_model import base_id, unique_turn_ids
    copy = [{"dia": f"s1:{n}", "session": "s1", "date": "2023/05/21", "speaker": "user", "text": f"t{n}"} for n in (0, 1)]
    h = copy + [{"dia": "s2:0", "session": "s2", "date": "2023/05/22", "speaker": "user", "text": "x"}] + \
        [{**t, "date": "2023/05/24"} for t in copy] + [{**copy[0], "date": "2023/06/01"}]
    with pytest.raises(ValueError, match="duplicate"):
        memory().add(h)
    u = unique_turn_ids(h)
    assert [t["dia"] for t in u] == ["s1:0", "s1:1", "s2:0", "s1~2:0", "s1~2:1", "s1~3:0"]
    assert [{k: v for k, v in t.items() if k != "dia"} for t in u] == [{k: v for k, v in t.items() if k != "dia"} for t in h]
    assert [base_id(t["dia"]) for t in u] == [t["dia"] for t in h]
    assert unique_turn_ids(copy) == copy and base_id("plain") == "plain" and base_id("a~2") == "a"
    m = memory(); n = len(m.turns); m.add(u)
    assert [t["dia"] for t in m.turns[n:]] == [t["dia"] for t in u]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)

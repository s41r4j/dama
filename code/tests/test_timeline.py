import numpy as np
import pytest

from dama_model.memory import TIMELINE_HEAD, DamaMemory
from dama_model.timeline import TimelineIndex, is_timeline, topic, trim


def history(sessions=4, per=6):
    turns = []
    for s in range(sessions):
        for k in range(per):
            for c in range(2):
                turns.append(dict(dia=f"{s*100+k}:{c}", mid=s*100+k, session=f"b{s}", date="May",
                                  speaker="assistant" if k % 2 else "user", text=f"hiking trail {s} {k}"))
    return turns, np.tile(np.array([1., 0.], dtype=np.float32), (len(turns), 1))


@pytest.mark.parametrize("question", [
    "Can you list the order in which I brought up different aspects of my garden throughout our conversations, in order?",
    "How did my discussions about running progress in order (mention 8 items)?"])
def test_routes_own_statements(question):
    assert is_timeline(question)


@pytest.mark.parametrize("question", [
    "What is the order of the three trips I took?", "Did I order her gift before the party?",
    "How many different topics did I mention in order to prepare?", "Summarize our conversations about hiking.",
    "What did you recommend first?", "Who did Caroline meet before May?"])
def test_ignores_other_questions(question):
    assert not is_timeline(question)


def test_topic_drops_request_wording():
    q = "Can you list the order in which I brought up different aspects of my garden throughout our conversations, in order? Mention ONLY and ONLY five items."
    assert topic(q) == "my garden"
    assert topic("in order") == "in order"


def test_ranks_one_user_chunk_per_message():
    turns, vecs = history()
    got = TimelineIndex(turns, vecs).rank("hiking", vecs[0])
    assert len(got) == 12 == len({turns[i]["mid"] for i in got})
    assert all(turns[i]["speaker"] == "user" for i in got)
    assert all(turns[i]["dia"].endswith(":0") for i in got)
    assert TimelineIndex([dict(t, speaker="assistant") for t in turns], vecs).rank("hiking", vecs[0]) == []


def test_ranks_by_best_chunk_but_returns_opening_chunk():
    turns = [
        dict(dia="0:0", mid=0, session="b0", date="May", speaker="user", text="unrelated opening"),
        dict(dia="0:1", mid=0, session="b0", date="May", speaker="user", text="unrelated body"),
        dict(dia="1:0", mid=1, session="b0", date="May", speaker="user", text="Here is my portfolio site"),
        dict(dia="1:1", mid=1, session="b0", date="May", speaker="user", text="<section>CSS grid</section>"),
    ]
    vecs = np.array([[0.5, 0.0], [0.5, 0.0], [0.1, 0.0], [1.0, 0.0]], dtype=np.float32)
    got = TimelineIndex(turns, vecs).rank("portfolio", np.array([1.0, 0.0], dtype=np.float32))
    assert [turns[i]["dia"] for i in got] == ["1:0", "0:0"]


def test_trim_keeps_whole_words():
    assert trim("short") == "short"
    assert trim("alpha beta gamma delta", 12) == "alpha beta…"


def test_packet_routes_only_when_enabled_and_follows_writes():
    enc = lambda xs: np.tile(np.array([[1., 0.]], dtype=np.float32), (len(xs), 1))
    turns = [dict(dia=f"s{s}:{k}", session=f"s{s}", date="1 May 2024", speaker="assistant" if k % 2 else "user",
                  text=f"garden note {s} {k} " + "soil " * 60) for s in range(30) for k in range(4)]
    q = "In what order did I bring up different garden topics across our conversations?"
    off, on = DamaMemory(enc, enc, budget=600), DamaMemory(enc, enc, budget=600, timeline=True)
    for m in (off, on):
        m.add([dict(t) for t in turns])
    assert is_timeline(q) and "route" not in off.packet(q, "assistant")
    pk = on.packet(q, "assistant")
    assert pk["route"] == "timeline" and max(pk["tokens"], pk["rendered_tokens"]) <= 600
    assert pk["text"].startswith(TIMELINE_HEAD) and "exact words" not in pk["text"]
    assert pk["ids"] == [t["dia"] for t in turns if t["dia"] in set(pk["ids"])]
    assert "assistant:" not in pk["text"] and pk["text"] in on.messages(q, "assistant", packet=pk)[1]["content"]
    plain = "What soil did I choose?"
    assert on.packet(plain, "assistant")["text"] == off.packet(plain, "assistant")["text"]
    assert on.packet(q, "two_people")["text"] == off.packet(q, "two_people")["text"]
    gone = pk["ids"][0]
    on.delete([gone])
    assert gone not in on.packet(q, "assistant")["ids"]
    on.add([dict(dia="new:0", session="new", date="2 May 2024", speaker="user", text="garden")])
    # All vectors tie here, so check the refreshed index rather than the new message's rank.
    on.packet(q, "assistant")
    assert len(on.prepare_timeline().chunks) == 60 and on._turns[-1]["dia"] == "new:0"
    assert on._timeline_cache[1] == len(on._turns) == 120

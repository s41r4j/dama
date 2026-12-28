import numpy as np
import pytest

from dama_model.timeline import TimelineIndex, is_timeline, topic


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


def test_one_user_chunk_per_message_within_budget():
    turns, vecs = history()
    cost = [10] * len(turns)
    got = TimelineIndex(turns, vecs, cost).select("hiking", vecs[0], 55)
    assert got == sorted(got) and len(got) == 5
    assert all(turns[i]["speaker"] == "user" for i in got)
    assert len({turns[i]["mid"] for i in got}) == len(got)


def test_empty_without_user_messages():
    turns, vecs = history()
    turns = [dict(t, speaker="assistant") for t in turns]
    assert TimelineIndex(turns, vecs, [1] * len(turns)).select("hiking", vecs[0], 50) == []

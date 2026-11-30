"""Unit tests for the BEAM adapter (no data download, no LLM). Run: python -m pytest tests/test_beam.py"""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmbm import beam as B


def row():
    long = ("First paragraph about Flask routes. " * 12).strip() + "\n\n" + "Second paragraph: code follows.\n" + "x = 1\n" * 80
    return {"conversation_id": "7", "chat": [
        [{"id": 0, "role": "user", "content": "Plan my project for March 15? ->-> 1,1", "time_anchor": "March-15-2024", "index": "1,1", "question_type": "main_question"},
         {"id": 1, "role": "assistant", "content": long, "time_anchor": None, "index": None, "question_type": None}],
        [{"id": 2, "role": "user", "content": "I never wrote Flask routes. ->-> 2,1", "time_anchor": "April-10-2024", "index": "2,1", "question_type": "main_question"},
         {"id": 3, "role": "assistant", "content": "Noted.", "time_anchor": None, "index": None, "question_type": None}]],
        "probing_questions": str({"contradiction_resolution": [{"question": "Did I write Flask routes?", "ideal_answer": "Contradiction.",
                                                               "rubric": ["states a contradiction", "asks which is right"],
                                                               "source_chat_ids": {"first_statement": [2], "second_statement": [1]}}],
                                  "event_ordering": [{"question": "Order the steps.", "answer": "a, b", "rubric": ["plan", "routes"],
                                                      "conversation_references": ["chat_id: 0", "chat_id: 3"]}]})}


def test_lines_keep_every_character_and_respect_the_limit():
    c = B.conversation(row(), "100K")
    assert c["hid"] == "beam100K:7" and [m["date"] for m in c["messages"]] == ["15 March 2024"] * 2 + ["10 April 2024"] * 2
    assert all(len(t["text"]) <= B.LINE_CHARS for t in c["turns"])
    for m in c["messages"]:
        lines = [t["text"] for t in c["turns"] if t["mid"] == m["id"]]
        assert "".join(lines).replace(" ", "").replace("\n", "") == m["text"].replace(" ", "").replace("\n", "")
    assert "->->" not in " ".join(t["text"] for t in c["turns"]) and c["messages"][0]["text"] == "Plan my project for March 15?"
    assert len({t["dia"] for t in c["turns"]}) == len(c["turns"]) and [t["i"] for t in c["turns"]] == list(range(len(c["turns"])))


def test_questions_parse_rubric_and_evidence_ids():
    qs = B.questions(row(), "beam100K:7")
    assert [q["type"] for q in qs] == ["contradiction_resolution", "event_ordering"]
    assert qs[0]["evidence"] == [1, 2] and qs[1]["evidence"] == [0, 3] and qs[0]["rubric"] == ["states a contradiction", "asks which is right"]
    assert qs[1]["ideal"] == "a, b" and qs[0]["qid"] == "beam100K:7:contradiction_resolution:0"


def test_summary_sessions_fit_the_limit_and_never_cross_a_batch():
    c = B.conversation(row(), "100K")
    ss = B.summary_sessions(c, limit=600)
    assert sum(len(s[2]) for s in ss) == len(c["messages"])
    assert {s[1] for s in ss[-1:]} == {"10 April 2024"} and all(len({c["messages"][0]["batch"]}) == 1 for s in ss)
    for _, _, ms in ss:
        assert len(ms) == 1 or sum(len(sp) + 2 + len(t) + 1 for sp, t in ms) <= 600


def test_window_keeps_the_most_recent_lines_in_order():
    lines = [f"line {i}" for i in range(10)]
    assert B.window(lines, 9, lambda x: 2) == ["line 7", "line 8", "line 9"]


def test_parse_score():
    assert B.parse_score('{"score": 1.0, "reason": "ok"}') == 1.0
    assert B.parse_score('```json\n{"score": 0.5}\n```') == 0.5
    assert B.parse_score('{"score": [0.0], "reason": "x"}') == 0.0
    assert B.parse_score("no json here") is None and B.parse_score(None) is None


def _authors_event_ordering(reference, system, same_text):
    """compute_metrics.event_ordering_score(align_type="llm") with scipy, transcribed; same_text(r, s) plays the LLM."""
    import pytest
    kendalltau = pytest.importorskip("scipy.stats").kendalltau
    used, out = set(), []
    for s in system:
        m = None
        for i, r in enumerate(reference):
            if i in used:
                continue
            if same_text(r, s):
                m = i; break
        if m is not None:
            out.append(reference[m]); used.add(m)
        else:
            out.append(s)
    union = list(dict.fromkeys(reference + out))
    tie = len(union) + 1
    rank = lambda seq: [{x: i + 1 for i, x in enumerate(seq)}.get(u, tie) for u in union]
    tau, _ = kendalltau(rank(reference), rank(out), variant="b", method="auto")
    return (tau + 1) / 2


def test_event_order_score_matches_the_authors_algorithm():
    import math
    rng = random.Random(0)
    checked = 0
    for _ in range(300):
        ref = [f"event {k}" for k in range(rng.randint(2, 8))]
        sys_ = [rng.choice(ref + [f"noise {k}" for k in range(4)]) for _ in range(rng.randint(1, 9))]
        sys_ = list(dict.fromkeys(sys_))                     # distinct lines, as in real responses
        same = lambda ri, si: ref[ri] == sys_[si]
        ours = B.event_order_score(ref, sys_, same)
        theirs = _authors_event_ordering(ref, sys_, lambda r, s: r == s)
        if math.isnan(theirs):
            assert ours["tau_norm"] == 0.0 and not ours["tau_defined"]
        else:
            assert abs(ours["tau_norm"] - theirs) < 1e-9; checked += 1
    assert checked > 200


def test_question_and_split_scores():
    assert B.question_score({"type": "abstention"}, [1.0, 0.5, None]) == 0.5
    assert B.question_score({"type": "event_ordering"}, [1.0], {"tau_norm": 0.75}) == 0.75
    s = B.split_score([{"type": "a", "score": 1.0}, {"type": "a", "score": 0.0}, {"type": "b", "score": 1.0}])
    assert s["overall"] == 0.75 and s["n"] == {"a": 2, "b": 1}


def test_reasoning_traces_are_caught_and_summaries_are_not():
    bad = ["Thinking Process:\n\n1.  **Analyze the Request:**\n    *   **Task:** Summarize", "Thinking Output:\n1.  **Analyze the Request:**",
           "<think>\nThe user wants a summary", "Okay, let me summarize this session.", "Here's a thinking process that leads to the summary"]
    good = ["On 3 March 2024 the user asked for help with a UK resume and said they prefer an ATS-specific style.",
            "The user, a producer, secured 5 interviews between April 25 and May 1, 2024.", ""]
    assert all(B.looks_like_reasoning(x) for x in bad)
    assert not any(B.looks_like_reasoning(x) for x in good)
    assert all(B.is_thinking_trace(x) for x in bad[:3] + bad[4:])
    assert not B.is_thinking_trace("Okay, let me summarize this session.")            # broad pattern only
    assert not B.is_thinking_trace("The user wants a UK resume and prefers an ATS-specific style; on 3 March 2024 ...")
    assert not any(B.is_thinking_trace(x) for x in good)

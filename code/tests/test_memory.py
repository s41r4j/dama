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


def test_parallel_query_reuses_vectors_and_respects_render_reserve():
    from types import SimpleNamespace
    from unittest.mock import Mock

    m = memory()
    question = "What colour is the cat?"
    queries = Mock(return_value=np.ones((1, 32, 4), dtype=np.float32))

    def score(rows, store, *, precomputed_cq=None):
        assert precomputed_cq is queries.return_value
        return [np.arange(len(row["idx"])) for row in rows]

    m.fast = SimpleNamespace(colbert=SimpleNamespace(queries=queries), score=score,
                             encode_lines=lambda lines: [np.ones((1, 4)) for _ in lines])
    m._build()
    m.parallel_queries = True
    packet = m.packet(question)
    queries.assert_called_once_with([question])
    assert packet["tokens"] == sum(ntok(render(m._turn_by_id[d])) + 1 for d in packet["ids"])
    m.deadline_ms = m.render_reserve_ms = 10
    assert m.packet(question)["degraded"]
    queries.assert_called_once()


def test_standalone_fast_skips_only_unused_text(monkeypatch):
    from types import SimpleNamespace
    import dama_model.memory as module

    m = memory()
    seen = []

    def score(rows, store):
        seen.append("items" in rows[0])
        return [np.arange(len(row["idx"])) for row in rows]

    m.fast = SimpleNamespace(score=score, encode_lines=lambda lines: [np.ones((1, 4)) for _ in lines])
    q = "What colour is the cat?"
    reference = m.packet(q)
    m.fast.needs_selector_items = False
    with monkeypatch.context() as patch:
        patch.setattr(module, "strip_id", lambda _: pytest.fail("unused text materialized"))
        result = m.packet(q)
    assert seen == [True, False]
    for key in ("text", "ids", "tokens", "degraded", "read"):
        assert result[key] == reference[key]
    # An explicit text selector takes precedence even with a fast store.
    m.selector = lambda items: ([np.ones(len(lines)) for _, lines in items], [0.5] * len(items))
    assert m.packet(q)["evidence_p"] == 0.5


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


def test_direct_bge_preserves_query_order_and_prefix():
    from types import SimpleNamespace
    import torch
    from dama_model.memory import BGE_PREFIX, _bge_query

    class Inputs(dict):
        def to(self, device):
            return self

    class Emb:
        max_seq_length = 512

        def tokenizer(self, texts, **kw):
            assert texts == [BGE_PREFIX + q for q in ("one", "another")]
            assert kw["truncation"] and kw["max_length"] == self.max_seq_length
            return Inputs(input_ids=torch.tensor([[0], [1]]))

        def __getitem__(self, i):
            assert i == 0
            return SimpleNamespace(auto_model=Encoder())

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.tensor([[3., 4.], [4., 3.]]))

        def forward(self, input_ids):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    np.testing.assert_allclose(_bge_query(Emb())(["one", "another"]), [[.6, .8], [.8, .6]])


def test_adaptive_policy_is_opt_in_and_scoped():
    from dama_model.adaptive import focus, adaptive_scores
    from dama_model.hub import DamaHub
    from dama_model.memory import READER_RULES
    question = "Can you recommend a hotel?"
    packet = {"text": "sample"}
    base = DamaMemory(None, None)
    adaptive = DamaMemory(None, None, advice_mode="adaptive")
    assert base.messages(question, "assistant", packet=packet)[0]["content"] == READER_RULES["assistant"]
    assert adaptive.messages(question, packet=packet) == base.messages(question, packet=packet)
    assert focus("How many items were in our previous conversation?") == ""
    assert focus("How many trips did I take?") == "events"
    assert focus(question) == "advice"
    with DamaHub(lambda xs: None, lambda xs: None, advice_mode="adaptive") as hub:
        for q in (question, "How many trips did I take?"):
            messages = adaptive.messages(q, "assistant", packet=packet)
            assert hub.messages("demo", q, "assistant", packet=packet) == messages
            assert (messages != base.messages(q, "assistant", packet=packet)) == (q == question)
    row = dict(idx=[0, 1], full=True, cost=[400, 40])
    turns = [{"speaker": "assistant"}, {"speaker": "user"}]
    scores = np.array([0.9, 0.8])
    assert adaptive_scores(question, scores, row, turns, False).argmax() == 1
    assert adaptive_scores(question, scores, row, turns, True) is scores
    assert adaptive_scores("How many trips?", scores, row, turns, True).argmax() == 1
    assert adaptive_scores("How many trips?", scores, row, turns, False) is scores


def test_standalone_prepared_annotations_preserve_text_and_id_reuse(monkeypatch):
    import dama_model.memory as module
    from unittest.mock import Mock
    m = memory(budget=1500)
    m.compact_ids = True
    q = "What did I paint?"
    def snapshot():
        pk = m.packet(q)
        return tuple(pk[k] for k in ("text", "ids", "tokens", "rendered_tokens"))
    original = snapshot()
    assert m.prepare_annotations() == len(m.turns)
    traced = Mock(wraps=module.render)
    monkeypatch.setattr(module, "render", traced)
    assert snapshot() == original
    assert m.prepare_annotations() == len(m.turns)
    traced.assert_not_called()
    assert m.delete([t["dia"] for t in m.turns]) == 30
    m.add([Turn("D1:1", "s1", "2 May 2023", "user", "I painted a new lighthouse.")])
    assert m.prepare_annotations() == 1
    assert "new lighthouse" in snapshot()[0]


def test_prepared_line_counts_match_full_tokenizer():
    from dama_model.memory import compact_packet_ids
    m = DamaMemory(None, None, compact_ids=True)
    texts = ["line.  ", "中文\n🚀", "a\r\n", "café…/", "<|endoftext|>", "日本語", "a\t ", "![m:x]"]
    m.add([Turn(f"D1:{i}", "s1", "2 May 2023", "user", t) for i, t in enumerate(texts)])
    m.prepare_annotations(count_tokens=True)
    ids = list(m._annotations)
    for i in range(len(ids)):
        order = ids[i:] + ids[:i]
        lines = [m._annotations[d] for d in order]
        raw = PACKET_HEAD + "\n".join(lines)
        for m.budget in (1, ntok(raw)-1, ntok(raw), 1500):
            assert m._prepared_packet(lines, order, raw) == compact_packet_ids(
                lines, order, m.budget, raw, ntok(raw))


def test_prepared_counts_append_delete_and_reuse():
    m = memory(budget=1500)
    m.compact_ids = True
    q = "What did I paint?"
    before = m.packet(q)
    m.prepare_annotations(count_tokens=True)
    after = m.packet(q)
    for k in ("text", "ids", "tokens", "rendered_tokens"):
        assert before[k] == after[k]
    m.add([Turn("new:1", "s7", "7 May 2023", "user", "I painted the sea.")])
    assert m.packet(q)["rendered_tokens"] == ntok(m.packet(q)["text"])
    m.prepare_annotations(count_tokens=True)
    assert len(m._annotation_counts) == 31
    m.delete(["new:1"])
    assert not m._annotation_counts
    m.add([Turn("new:1", "s7", "7 May 2023", "user", "The new picture is a lighthouse.")])
    m.prepare_annotations(count_tokens=True)
    assert "lighthouse" in m._annotations["new:1"]
    assert m.packet(q)["rendered_tokens"] == ntok(m.packet(q)["text"])


def test_expired_query_wait_skips_scoring_and_recovers():
    import time
    from concurrent.futures import Future, TimeoutError
    from types import SimpleNamespace
    from unittest.mock import Mock
    m = memory()
    m.stop_expired = True
    m.fast = SimpleNamespace(score=Mock(return_value=[np.ones(1)]))
    query = Future()
    row = {"_score_cutoff": time.perf_counter()+0.01, "_query_job": query}
    with pytest.raises(TimeoutError):
        m._score([row])
    m.fast.score.assert_not_called()
    query.set_result(np.zeros((1,32,4)))
    with pytest.raises(TimeoutError):
        m._score([row])
    m.fast.score.assert_not_called()
    del row["_score_cutoff"]
    m._score([row])
    m.fast.score.assert_called_once()


@pytest.mark.parametrize("elapsed", [(1,), (0, 1), (0, 0, 1)])
def test_fast_cutoff_skips_remaining_stages(monkeypatch, elapsed):
    import dama_model.fast as fast
    from concurrent.futures import TimeoutError
    from types import SimpleNamespace
    from unittest.mock import Mock
    clock = Mock(side_effect=elapsed)
    monkeypatch.setattr(fast, "time", SimpleNamespace(perf_counter=clock))
    tensorize = Mock(return_value=(None,)*7)
    monkeypatch.setattr(fast, "batch_tensors", tensorize)
    store = SimpleNamespace(maxsim=Mock(), means=None)
    net = Mock(has_win_head=False)
    selector = SimpleNamespace(net=net, device="cpu", colbert=SimpleNamespace(dim=4))
    row = dict(idx=[0], feats=[], cap=[0], cost=[1], _score_cutoff=0.5)
    with pytest.raises(TimeoutError):
        fast.FastSelector.score(selector,[row],store,precomputed_cq=np.ones((1,32,4)))
    assert store.maxsim.call_count == int(len(elapsed)>=2)
    assert tensorize.call_count == int(len(elapsed)==3)
    net.assert_not_called()


@pytest.mark.parametrize("threads", [None, 1, 2])
def test_colbert_onnx_threads(monkeypatch, tmp_path, threads):
    from unittest.mock import Mock
    from dama_model.fast import FastSelector

    fast = Mock(retrieval="unified")
    fast.colbert.kind = "gte"
    fast.colbert.fingerprint.return_value = "test"
    monkeypatch.setattr(FastSelector, "load", Mock(return_value=fast))
    m = DamaMemory.load(fast_dir=tmp_path, onnx_dir=tmp_path, colbert_threads=threads,
                        colbert_spin=True, onnx_quant="int8")
    assert m.fast is fast
    fast.colbert.use_onnx.assert_called_once_with(tmp_path / "colbert_gte_test_int8.onnx",
                                                 threads=threads, quantize="int8", spin=True)


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_colbert_threads(threads):
    with pytest.raises(ValueError, match="positive integer"):
        DamaMemory.load(fast_dir="unused", onnx_dir="unused", colbert_threads=threads)


def test_colbert_threads_require_onnx_fast():
    with pytest.raises(ValueError, match="requires fast_dir and onnx_dir"):
        DamaMemory.load(colbert_threads=1)

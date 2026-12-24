"""Offline unit tests for Carbon 4 fixes, DAMA-fast TPU/unified helpers, hub persistence, and v2 upgrades."""
import hashlib
import importlib
import json
import sys
from concurrent.futures import Future, TimeoutError as FutureTimeout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

import dama_model as dm
from dama_data.teacher import build_ua_v2_prompt, dedup_qa, filter_v2_leakage, parse_ua_v2_questions
from dama_data.wildchat import make_histories, single_user_histories
from dama_model.__main__ import main as cli_main
from dama_model.contract import strip_id
from dama_model.fast import ColBERT, FastNet, FastSelector, FastStore, colbert_scores, onnx_session, pool_tokens
from dama_model.hub import DamaHub
from dama_model.hybrid import HybridConfig, HybridReader
from dama_model.memory import DamaMemory, PACKET_HEAD, prune_turn_text, render, render_packet_lines
from dama_model.metrics import pack, pack_diverse
from dmbm.beam import judge_messages, parse_beam_answer, reader_messages


def _bow(texts, dim=16):
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for row_i, text in enumerate(texts):
        for tok in str(text).lower().split():
            vecs[row_i, sum(ord(ch) for ch in tok) % dim] += 1.0
        norm = np.linalg.norm(vecs[row_i])
        if norm > 0:
            vecs[row_i] /= norm
        else:
            vecs[row_i, 0] = 1.0
    return vecs


def _offline_tokenizer():
    vocab = {
        "[PAD]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "[MASK]": 3,
        "[UNK]": 4,
        "[Q] ": 5,
        "[D] ": 6,
        "[unused0]": 7,
        "[unused1]": 8,
        ".": 9,
        ",": 10,
        "alice": 11,
        "lives": 12,
        "in": 13,
        "denver": 14,
        "which": 15,
        "city": 16,
        "does": 17,
        "live": 18,
        "bob": 19,
        "likes": 20,
        "hiking": 21,
        "and": 22,
        "tea": 23,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        unk_token="[UNK]",
    )


def _save_offline_fast_dir(root, *, kind="gte", dim=16, win_head=True, pool_factor=1):
    tok = _offline_tokenizer()
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        pad_token_id=0,
    )
    torch.manual_seed(7)
    bert = BertModel(cfg, add_pooling_layer=False).eval()
    lin = torch.nn.Linear(dim, dim, bias=False).eval()

    cdir = root / "colbert"
    (cdir / "bert").mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(cdir / "bert")
    bert.save_pretrained(cdir / "bert")
    torch.save(lin.weight.data.cpu(), cdir / "linear.pt")
    (cdir / "colbert.json").write_text(json.dumps({"kind": kind, "dim": dim, "pool_factor": pool_factor}))

    net = FastNet(d=16, layers=1, heads=2, dim=dim, dropout=0.0, pos=False, win_head=win_head).eval()
    torch.save(net.state_dict(), root / "fastnet.pt")
    (root / "fastnet.json").write_text(json.dumps({
        "args": {
            "d": 16,
            "layers": 1,
            "heads": 2,
            "dim": dim,
            "pos": False,
            "win_head": win_head,
            "pool_factor": pool_factor,
            "kind": kind,
        }
    }))
    return root


class _StubFast:
    """Minimal DAMA-fast stand-in for testing memory, delete, hub, and persistence."""

    def __init__(self, dim=16, *, win_prob=0.82, has_win_head=True):
        self.dim = dim
        self.win_prob = win_prob
        self.encode_calls = []
        self.net = SimpleNamespace(has_win_head=has_win_head)
        self.colbert = SimpleNamespace(dim=dim, kind="gte")

    def encode_lines(self, texts):
        texts = list(texts)
        self.encode_calls.append(texts)
        vecs = _bow(texts, self.dim)
        return [np.repeat(v[None, :], 3, axis=0).astype(np.float16) for v in vecs]

    def score(self, rows, store, with_window=False):
        stores = list(store) if isinstance(store, (list, tuple)) else [store] * len(rows)
        probs = []
        wins = []
        for r, st in zip(rows, stores):
            qv = _bow([r["q"]], self.dim)
            qtok = np.repeat(qv, 4, axis=0)
            ms = st.maxsim(qtok, r["idx"]).mean(-1)
            p = 1.0 / (1.0 + np.exp(-5.0 * ms))
            probs.append(p.astype(np.float32))
            wins.append(self.win_prob if self.net.has_win_head else None)
        return (probs, wins) if with_window else probs


def test_colbert_scores_masks_punctuation_and_query_padding():
    class _EmbedBert(torch.nn.Module):
        def __init__(self, n_vocab, dim):
            super().__init__()
            self.emb = torch.nn.Embedding(n_vocab, dim)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    cb = ColBERT.__new__(ColBERT)
    cb.device = "cpu"
    cb.kind = "gte"
    cb.dim = 4
    cb.q_id = 4
    cb.d_id = 5
    cb.skip = {10, 11}
    cb._q_sess = None
    cb.pool_factor = 1
    cb.bert = _EmbedBert(32, 4)
    cb.lin = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        cb.lin.weight.copy_(torch.eye(4))
        cb.bert.emb.weight.zero_()
        # Orthogonal basis so skip token 10 matches query token 20 strongly if NOT masked.
        cb.bert.emb.weight[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # PAD (must be masked by q_valid)
        cb.bert.emb.weight[1] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # CLS
        cb.bert.emb.weight[2] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # SEP
        cb.bert.emb.weight[4] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # [Q]
        cb.bert.emb.weight[5] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # [D]
        cb.bert.emb.weight[20] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # query content token
        cb.bert.emb.weight[10] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # skip punctuation token
        cb.bert.emb.weight[30] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # unrelated doc token

    qi = torch.zeros((1, 16), dtype=torch.long)
    qa = torch.zeros((1, 16), dtype=torch.long)
    qi[0, :4] = torch.tensor([1, 4, 20, 2])
    qa[0, :4] = 1

    # Doc 0 has no skip tokens; Doc 1 has adversarial skip token 10 aligned with query token 20.
    di = torch.tensor([
        [1, 5, 30, 2, 0, 0],
        [1, 5, 30, 10, 2, 0],
    ], dtype=torch.long)
    da = torch.tensor([
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0],
    ], dtype=torch.long)
    owners = torch.tensor([0, 0], dtype=torch.long)

    scores_masked = colbert_scores(cb, qi, qa, di, da, owners)
    # Valid query positions: [CLS]=1, [Q]=1, 20=0, [SEP]=1 -> sum=3, denom=4 -> 0.75 for both.
    assert torch.allclose(scores_masked, torch.tensor([0.75, 0.75]), atol=1e-5)

    # Confirm denominator is 4 (qa.sum) rather than full 16 (gte query padding masked out).
    cb.kind = "small"
    scores_small = colbert_scores(cb, qi, qa, di, da, owners)
    assert scores_small[0].item() != pytest.approx(scores_masked[0].item(), abs=1e-3)

    # Without skip masking, adversarial token 10 inflates doc 1 score from 0.75 to 1.0.
    cb.kind = "gte"
    cb.skip = set()
    scores_unmasked = colbert_scores(cb, qi, qa, di, da, owners)
    assert scores_unmasked[1].item() == pytest.approx(1.0, abs=1e-5)
    scores_unmasked.sum().backward()
    assert cb.lin.weight.grad is not None and cb.lin.weight.grad.abs().sum().item() > 0

    # Verify static bucket padding via d_batch and adjacent token pooling via pool_tokens.
    class _MiniTok:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2
        mask_token_id = 3

        def __call__(self, texts, **_kw):
            return {"input_ids": [[11, 12] for _ in texts]}

    cb.tok = _MiniTok()
    empty_ids, empty_att, empty_lens = cb.d_batch([])
    assert empty_ids.shape == (0, 0) and empty_att.shape == (0, 0) and empty_lens == []
    b_ids, b_att, b_lens = cb.d_batch(["hi"], pad_to=(8, 16, 32))
    assert b_ids.shape == (1, 8) and b_att.shape == (1, 8) and b_lens == [5]

    raw = np.eye(6, 6, dtype=np.float32)
    pooled = pool_tokens(raw, factor=2, keep_prefix=2)
    assert pooled.shape == (4, 6)
    assert np.allclose(pooled[:2], raw[:2])
    assert np.allclose(np.linalg.norm(pooled[2:], axis=-1), 1.0, atol=1e-5)


def test_fastnet_win_head_and_unified_dense(tmp_path, monkeypatch):
    fast_dir = _save_offline_fast_dir(tmp_path / "fast_model", kind="gte", dim=16, win_head=True, pool_factor=2)

    class _BlockST:
        def __init__(self, *_a, **_kw):
            raise AssertionError("SentenceTransformer must not be loaded when unified_dense=True")

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _BlockST)

    mem = DamaMemory.load(fast_dir=fast_dir, device="cpu", unified_dense=True)
    assert mem.unified_dense is True
    assert mem.fast is not None
    assert mem.fast.net.has_win_head is True
    assert mem.fast.colbert.pool_factor == 2
    assert mem.fast.colbert.kind == "gte"

    mem.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "alice lives in denver"},
        {"session": "1", "date": "2026-01-01", "speaker": "assistant", "text": "bob likes hiking and tea"},
    ])
    pk = mem.packet("which city does alice live in")
    assert pk["evidence_p"] is not None and 0.0 <= pk["evidence_p"] <= 1.0
    assert pk["degraded"] is False
    assert mem._reader.vectors.shape == (2, 16)
    assert "1:1" in pk["ids"]

    # Direct constructor check: encode_docs must execute 0 times under unified_dense=True.
    docs_called = []
    mem2 = DamaMemory(
        encode_docs=lambda xs: docs_called.append(list(xs)) or _bow(xs, 16),
        encode_query=mem.fast.colbert.embed_queries,
        fast=mem.fast,
        unified_dense=True,
    )
    mem2.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "alice lives in denver"},
    ])
    mem2.packet("alice")
    assert docs_called == []

    # FastNet without win_head still honors score(..., with_window=True) cleanly.
    no_win_dir = _save_offline_fast_dir(tmp_path / "fast_nowin", kind="small", dim=16, win_head=False, pool_factor=1)
    sel_nowin = FastSelector.load(no_win_dir, device="cpu")
    st = FastStore()
    st.extend(sel_nowin.encode_lines(["alice lives in denver"]))
    probs, wins = sel_nowin.score(
        [{"q": "alice", "idx": np.array([0]), "feats": np.zeros((1, 13), np.float32), "cost": [5], "cap": np.array([True])}],
        st,
        with_window=True,
    )
    assert len(probs) == 1 and wins == [None]


def test_standalone_damamemory_deadline_fail_open():
    import time

    def slow_selector(items):
        time.sleep(0.25)
        n = len(items[0][1])
        return [np.ones(n, dtype=np.float32)], [0.95]

    mem = DamaMemory(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), None, deadline_ms=5.0)
    assert mem.packet("anything")["degraded"] is False

    mem_slow = DamaMemory(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), slow_selector, deadline_ms=5.0)
    mem_slow.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "blue tea mug on the desk"},
        {"session": "1", "date": "2026-01-02", "speaker": "user", "text": "completely unrelated weather chat"},
    ])
    t0 = time.perf_counter()
    pk_fast = mem_slow.packet("blue tea")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.18
    assert pk_fast["degraded"] is True
    assert pk_fast["evidence_p"] is None
    assert "1:1" in pk_fast["ids"]

    mem_ok = DamaMemory(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), slow_selector, deadline_ms=2000.0)
    mem_ok.add([{"session": "1", "date": "2026-01-01", "speaker": "user", "text": "blue tea"}])
    pk_ok = mem_ok.packet("blue tea")
    assert pk_ok["degraded"] is False
    assert pk_ok["evidence_p"] == pytest.approx(0.95, abs=1e-5)


def test_delete_is_exact_without_full_reembedding():
    encode_calls = []

    def enc_docs(xs):
        xs = list(xs)
        encode_calls.append(xs)
        return _bow(xs, 16)

    fast = _StubFast(dim=16)
    mem = DamaMemory(enc_docs, lambda qs: _bow(qs, 16), None, fast=fast, unified_dense=False)
    mem.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "first turn in session one"},
        {"session": "1", "date": "2026-01-01", "speaker": "assistant", "text": "secret temporary hotel booking"},
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "third turn following secret booking"},
        {"session": "2", "date": "2026-01-02", "speaker": "user", "text": "session two independent turn"},
    ])
    pk0 = mem.packet("hotel booking")
    assert "1:2" in pk0["ids"]
    encode_calls.clear()
    fast.encode_calls.clear()

    gone = mem.delete(["1:2"])
    assert gone == 1
    assert len(mem.turns) == 3
    assert mem._reader.n == 3
    assert len(mem._fast_store) == 3
    # Only turn 1:3 had its predecessor change (1:2 -> 1:1); 1:1 and 2:1 must not be re-encoded.
    assert len(encode_calls) == 1 and len(encode_calls[0]) == 1
    assert "third turn following secret booking" in encode_calls[0][0]
    # Zero ColBERT encode calls during delete().
    assert fast.encode_calls == []

    pk1 = mem.packet("secret temporary hotel booking")
    assert "1:2" not in pk1["ids"]
    assert "secret temporary hotel booking" not in pk1["text"]

    # Adding another turn after delete keeps predecessor links valid.
    mem.add([{"session": "1", "date": "2026-01-03", "speaker": "user", "text": "fourth turn on session one"}])
    pk2 = mem.packet("fourth turn")
    assert "1:4" in pk2["ids"]
    assert mem._reader.prev[3] == 1  # turn 1:3 is now at index 1

    # Unified-dense delete performs 0 encode_docs calls AND 0 ColBERT encode calls.
    fast_u = _StubFast(dim=16)
    enc_u_calls = []
    mem_u = DamaMemory(lambda xs: enc_u_calls.append(list(xs)) or _bow(xs, 16),
                       lambda qs: _bow(qs, 16), None, fast=fast_u, unified_dense=True)
    mem_u.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "turn a"},
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "turn b"},
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "turn c"},
    ])
    mem_u.packet("turn")
    fast_u.encode_calls.clear()
    assert mem_u.delete(["1:2"]) == 1
    assert enc_u_calls == []
    assert fast_u.encode_calls == []


def test_hub_style_advice_ask_and_disk_persistence(tmp_path):
    turns = [
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "I drink Taiwanese high mountain oolong every morning."},
        {"session": "1", "date": "2026-01-01", "speaker": "assistant", "text": "Matcha green tea latte with oat milk is popular."},
        {"session": "1", "date": "2026-01-01", "speaker": "assistant", "text": "Chamomile herbal tea bag before sleep works well."},
    ]
    q = "Can you recommend an oolong beverage for morning?"

    fast = _StubFast(dim=16)
    mem_ref = DamaMemory(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), None,
                         fast=fast, budget=28, advice_mode="both")
    mem_ref.add(turns)
    pk_ref = mem_ref.packet(q, style="assistant")

    hub = DamaHub(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), None,
                  fast=_StubFast(dim=16), budget=28, advice_mode="both")
    planner = hub.agent("planner", read=["u1"], write=["u1"])
    reader = hub.agent("reader", read=["u1"], write=[])
    with pytest.raises(PermissionError):
        reader.delete("u1", ["1:1"])
    with pytest.raises(PermissionError):
        reader.packet("other", q)

    planner.add("u1", turns)
    pk_hub = planner.packet("u1", q, style="assistant")
    assert pk_hub["ids"] == pk_ref["ids"]
    assert pk_hub.get("recovered_id") == pk_ref.get("recovered_id")

    msgs = planner.messages("u1", q, style="assistant", current_date="2026-12-17")
    assert "CURRENT DATE: 2026-12-17" in msgs[1]["content"]
    assert "For a recommendation" in msgs[0]["content"]

    seen_prompts = []

    def fake_gen(m, max_new):
        seen_prompts.append((m, max_new))
        return "NOTES: user drinks oolong\nANSWER: Try Alishan oolong."

    ans = planner.ask("u1", q, fake_gen, style="assistant", current_date="2026-12-17")
    assert ans["answer"] == "Try Alishan oolong."
    assert len(seen_prompts) == 1

    # Provenance mode end-to-end through DamaHub.ask().
    hub_prov = DamaHub(lambda xs: _bow(xs, 16), lambda qs: _bow(qs, 16), None, advice_mode="provenance")
    prov_agent = hub_prov.agent("prov", read=["u1"], write=["u1"])
    prov_agent.add("u1", turns)

    def prov_gen(m, _max_new):
        if len(m[0]["content"]) and "source_id" in m[0]["content"]:
            return json.dumps({"source_id": "1:1", "quote": "Taiwanese high mountain oolong"})
        return "ANSWER: Brew Alishan oolong."

    res_prov = prov_agent.ask("u1", q, prov_gen, style="assistant")
    assert res_prov["provenance"] == "accepted"
    assert res_prov["source_id"] == "1:1"
    assert res_prov["answer"] == "Brew Alishan oolong."

    # Save & load_state without re-encoding docs or ColBERT vectors.
    save_dir = tmp_path / "hub_saved"
    hub.save(save_dir)

    no_docs = []
    no_fast = _StubFast(dim=16)
    no_fast.encode_lines = lambda xs: no_docs.append(("fast", list(xs))) or []
    hub2 = DamaHub(
        lambda xs: no_docs.append(("docs", list(xs))) or _bow(xs, 16),
        lambda qs: _bow(qs, 16),
        None,
        fast=no_fast,
        budget=28,
        advice_mode="both",
    ).load_state(save_dir)
    assert no_docs == []
    pk_restored = hub2.packet("u1", q, style="assistant")
    assert pk_restored["ids"] == pk_hub["ids"]
    assert pk_restored["text"] == pk_hub["text"]

    # Delete on restored hub invalidates cache and bumps version.
    ver_before = hub2._version["u1"]
    assert hub2.delete("u1", ["1:1"]) == 1
    assert hub2._version["u1"] == ver_before + 1
    pk_after_del = hub2.packet("u1", q, style="assistant")
    assert "1:1" not in pk_after_del["ids"]


def test_v2_adaptive_dense_k_diverse_packing_and_pruning():
    # 1. adaptive_dense_k scales pool recall dynamically when n grows (here dense_k=2, n=25 -> dk=60).
    vecs = np.zeros((25, 4), dtype=np.float32)
    vecs[0] = [1.0, 0.0, 0.0, 0.0]
    vecs[1] = [0.95, 0.1, 0.0, 0.0]
    for i in range(2, 25):
        vecs[i] = [0.5, 0.5, 0.0, 0.0]
    vecs[10] = [0.80, 0.6, 0.0, 0.0]  # rank 2 (> dense_k=2) with zero sparse overlap
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    texts = [f"[m:1:{i + 1}] (2026-01-01) user: filler line {i}" for i in range(25)]

    qvec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    r_fixed = HybridReader(lambda _: qvec, config=HybridConfig(dense_k=2, bm25_k=2, entity_k=2, adaptive_dense_k=False))
    r_adapt = HybridReader(lambda _: qvec, config=HybridConfig(dense_k=2, bm25_k=2, entity_k=2, adaptive_dense_k=True))
    r_fixed.add(texts, vecs, ntok=[10] * 25)
    r_adapt.add(texts, vecs, ntok=[10] * 25)
    idx_fixed, _, _ = r_fixed.pool("xylophone", qvec[0])
    idx_adapt, _, _ = r_adapt.pool("xylophone", qvec[0])
    assert 10 not in set(idx_fixed.tolist())
    assert 10 in set(idx_adapt.tolist())

    # 2. pack_diverse caps per-date bursts and allows another date into the budget, while backfilling if needed.
    scores = [0.99, 0.98, 0.97, 0.96, 0.90]
    costs = [100, 100, 100, 100, 100]
    groups = ["2026-01-01", "2026-01-01", "2026-01-01", "2026-01-01", "2026-02-01"]
    assert pack(scores, costs, budget=350) == [0, 1, 2]
    assert pack_diverse(scores, costs, groups, budget=350, max_per_group=2) == [0, 1, 4]
    # Backfill pass: single date group still fills available budget.
    assert pack_diverse([0.9, 0.8, 0.7], [100, 100, 100], ["d1", "d1", "d1"], budget=300, max_per_group=1) == [0, 1, 2]

    # 3. Provence-style turn pruning keeps relevant sentence + pronoun antecedent; prune_turns=False matches v1 byte-for-byte.
    long_text = (
        "Yesterday we discussed office chair warranties for forty minutes at great length. "
        "Doctor Elena Patel just moved her clinic from Boston to Seattle last week. "
        "She brews espresso every morning using dark Italian roast beans. "
        "Later the committee reviewed building maintenance invoices and parking schedules. "
        "Next month the lobby wallpaper contractor begins painting the hallway."
    )
    turns = [{"dia": "1:1", "session": "1", "date": "2026-01-05", "date_raw": "2026-01-05", "speaker": "user", "text": long_text}]
    by_id = {"1:1": turns[0]}
    txt_v1, tok_v1 = render_packet_lines(by_id, ["1:1"], question="espresso", prune_turns=False)
    expected_v1 = PACKET_HEAD + render(turns[0], True)
    assert txt_v1 == expected_v1 and tok_v1 > 0

    pruned = prune_turn_text("espresso dark roast", long_text)
    assert len(pruned) < len(long_text)
    assert "She brews espresso" in pruned
    assert "Doctor Elena Patel" in pruned  # pronoun antecedent sentence kept automatically


def test_teacher_v2_cross_session_and_cue_preference():
    history = {
        "turns": [
            {"dia": "1:1", "episode": 1, "date": "2026-01-01", "speaker": "user",
             "text": "I avoid all dairy products and only eat 85% dark cacao."},
            {"dia": "1:2", "episode": 1, "date": "2026-01-01", "speaker": "assistant",
             "text": "Great, dark cacao bars without milk solids suit vegan diets."},
            {"dia": "2:1", "episode": 2, "date": "2026-03-10", "speaker": "user",
             "text": "I moved my office from Austin to Denver this week."},
            {"dia": "2:2", "episode": 2, "date": "2026-03-10", "speaker": "user",
             "text": "From now on, please keep every summary under three bullet points."},
        ]
    }
    prompt = build_ua_v2_prompt(history, [1, 2], n=6)
    assert "[1] (ep=1, 2026-01-01) user:" in prompt
    assert "cross_update" in prompt and "cue_preference" in prompt

    raw = json.dumps([
        {"kind": "cross_update", "q": "Where is my office located now?", "a": "Denver", "ev": [1, 3]},
        {"kind": "cross_update", "q": "Single episode update should fail for me?", "a": "No", "ev": [1, 2]},
        {"kind": "cue_preference", "q": "What birthday dessert gift should I pick for myself?", "a": "Dark chocolate", "ev": [1]},
        {"kind": "cue_preference", "q": "Assistant turn only should be rejected for me?", "a": "Nope", "ev": [2]},
        {"kind": "standing_instruction", "q": "How should you format my weekly recaps?", "a": "Three bullets max", "ev": [4]},
        {"kind": "counterfactual", "q": "Did my friend say something else to me?", "a": "Not mentioned", "ev": [3]},
    ])
    parsed = parse_ua_v2_questions(raw, history, [1, 2])
    kinds = [x["kind"] for x in parsed]
    assert kinds == ["cross_update", "cue_preference", "standing_instruction", "counterfactual"]
    assert parsed[0]["evidence"] == ["1:1", "2:1"]
    assert parsed[1]["evidence"] == ["1:1"]


def test_beam_question_aware_judge_and_notes():
    base_judge = judge_messages("Keep replies brief.", "Blue.", question=None)[0]["content"]
    assert "- QUESTION ASKED:" not in base_judge

    q_judge = judge_messages("Keep replies brief.", "Blue.", question="What colour is the bag?")[0]["content"]
    assert "- QUESTION ASKED: What colour is the bag?\n- RUBRIC CRITERION" in q_judge

    msg_plain = reader_messages("ctx", "q", notes=False)[1]["content"]
    msg_notes = reader_messages("ctx", "q", notes=True)[1]["content"]
    assert "Only provide the answer" in msg_plain
    assert "NOTES:" in msg_notes and "180 words" in msg_notes and "ANSWER:" in msg_notes

    raw = "<think>scratch\nANSWER: ignore me</think>\nNOTES: saw list\nANSWER: Alpha\nBeta"
    assert parse_beam_answer(raw) == "Alpha\nBeta"


def test_cli_fast_flags_and_lazy_exports(monkeypatch, tmp_path, capsys):
    for name in ("pack_diverse", "DamaHub", "FastSelector", "ColBERT", "FastNet", "FastStore"):
        assert name in dm.__all__
        assert getattr(dm, name) is not None

    hist_file = tmp_path / "hist.json"
    hist_file.write_text(json.dumps([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": "The cat is grey."}
    ]))

    load_calls = []

    class _FakeMem:
        turns = [{"dia": "1:1"}]

        def add(self, turns):
            self.turns = list(turns)

        def packet(self, _q, _style):
            return {
                "ids": ["1:1"],
                "text": "[m:1:1] (2026-01-01) user: The cat is grey.",
                "tokens": 10,
                "evidence_p": 0.5,
                "degraded": True,
                "ms": {"index": 1.0, "embed_query": 2.0, "pool": 3.0, "select": 4.0, "pack": 1.0},
            }

    def fake_load(selector_dir=None, **kw):
        load_calls.append((selector_dir, kw))
        return _FakeMem()

    monkeypatch.setattr(DamaMemory, "load", staticmethod(fake_load))
    cli_main([
        "ask", str(hist_file), "What colour is the cat?",
        "--fast", "fast_dir_x", "--onnx", "onnx_dir_y", "--unified-dense", "--deadline-ms", "50", "--show-packet",
    ])

    captured = capsys.readouterr()
    assert load_calls[0][0] is None
    assert load_calls[0][1]["fast_dir"] == "fast_dir_x"
    assert load_calls[0][1]["onnx_dir"] == "onnx_dir_y"
    assert load_calls[0][1]["unified_dense"] is True
    assert load_calls[0][1]["deadline_ms"] == pytest.approx(50.0)
    assert "degraded" in captured.out
    assert "; DAMA-fast" in captured.err


@pytest.fixture
def fast_experiment(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[2] / "experiments" / "dama_fast_2026-12-13"
    monkeypatch.syspath_prepend(str(scripts))
    for key in ("KAGGLE_KERNEL_RUN_TYPE", "DAMA_FT_CONFIG", "DAMA_LMEM_CONFIG", "DAMA_LMEM_EXPECT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DAMA_FAST_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("DAMA_FT_OUT", str(tmp_path / "ft"))
    monkeypatch.setenv("DAMA_LMEM_OUT", str(tmp_path / "reader"))
    return importlib.import_module


@pytest.fixture
def bundled_fast(tmp_path, fast_experiment):
    fastlib = fast_experiment("fastlib")
    tok = _offline_tokenizer()
    cfg = BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=64, pad_token_id=tok.pad_token_id)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        cb = ColBERT.__new__(ColBERT)
        cb.device, cb.kind, cb.dim, cb.pool_factor = "cpu", "gte", 16, 2
        cb.tok = tok
        cb.bert = BertModel(cfg, add_pooling_layer=False).eval()
        cb.lin = torch.nn.Linear(32, 16, bias=False).eval()
        net = FastNet(d=32, layers=1, dim=16, win_head=False).eval()
    root = tmp_path / "checkpoint"
    cb.save(root / "colbert")
    fastlib.save_net(net, root, {
        "args": {"d": 32, "layers": 1, "dim": 16, "win_head": False, "kind": "gte", "pool_factor": 2},
        "colbert_sha": cb.fingerprint(),
        "colbert_bundled": True,
    })
    return root, net


def test_saved_retrieval_and_fastnet_identity(bundled_fast, monkeypatch):
    root, _ = bundled_fast
    path = root / "fastnet.json"
    info = json.loads(path.read_text())
    assert FastSelector.load(root).retrieval == "bge"
    info["retrieval"] = "unified"
    path.write_text(json.dumps(info))
    assert DamaMemory.load(fast_dir=root).unified_dense
    with DamaHub.load(fast_dir=root) as hub:
        assert hub.memory_kw["unified_dense"]
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", Mock())
    assert not DamaMemory.load(fast_dir=root, unified_dense=False).unified_dense
    info["fastnet_sha"] = "mismatched"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="FastNet fingerprint"):
        FastSelector.load(root)


def test_stage1b_resume_matches_history_and_question(bundled_fast, fast_experiment, tmp_path):
    evaluator = fast_experiment("eval_stage1b")
    root, _ = bundled_fast
    path = tmp_path / "run.partial.json"
    turns = [dict(dia="1:0", session="1", date="2026-01-01", speaker="user", text="alice lives in denver")]
    groups = [(str(i), turns, [(f"q{i}", "which city", [1])]) for i in range(2)]
    first = evaluator.measure(groups[:1], root, "cpu", True, "beam", path)
    resumed = evaluator.measure(groups, root, "cpu", True, "beam", path)
    assert resumed["rows"][:1] == first["rows"]
    assert resumed["questions"] == 2 and resumed["packet_recall"] == 1
    assert resumed["rendered_history_fraction"] == 1
    turns[0]["text"] = "alice lives in london"
    with pytest.raises(ValueError, match="input mismatch"):
        evaluator.measure(groups, root, "cpu", True, "beam", path)


@pytest.mark.parametrize("problem", ["missing", "tampered"])
def test_strict_fast_selector_checks_bundled_colbert(bundled_fast, problem):
    root, _ = bundled_fast
    info = json.loads((root / "fastnet.json").read_text())
    loaded = FastSelector.load(root, device="cpu", strict_colbert=True)
    assert loaded.colbert.fingerprint() == info["colbert_sha"]

    colbert_dir = root / "colbert"
    if problem == "missing":
        colbert_dir.rename(root / "moved_colbert")
        with pytest.raises(FileNotFoundError, match="Missing bundled ColBERT"):
            FastSelector.load(root, device="cpu", strict_colbert=True)
    else:
        weights = colbert_dir / "linear.pt"
        torch.save(torch.load(weights, map_location="cpu") + 0.125, weights)
        with pytest.raises(ValueError, match="ColBERT fingerprint mismatch"):
            FastSelector.load(root, device="cpu", strict_colbert=True)


@pytest.mark.parametrize("retrieval", ["bge", "unified"])
def test_real_fastnet_training_serving_parity(bundled_fast, fast_experiment, tmp_path, monkeypatch, retrieval):
    import sentence_transformers

    class LocalBGE:
        def eval(self):
            return self

        def encode(self, texts, *, normalize_embeddings, convert_to_numpy, **_kwargs):
            assert normalize_embeddings and convert_to_numpy
            return _bow(texts)

    unified = retrieval == "unified"
    make_bge = Mock(return_value=LocalBGE())
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", make_bge)
    build_rows = fast_experiment("build_rows")
    train_fast = fast_experiment("train_fast")
    monkeypatch.setattr(build_rows, "CACHE", tmp_path / "rows")
    root, net = bundled_fast
    cb = ColBERT("cpu", root / "colbert")
    turns = [
        {"dia": "1:1", "session": "1", "date": "2026-01-01", "speaker": "user",
         "text": "alice lives in denver"},
        {"dia": "1:2", "session": "1", "date": "2026-01-01", "speaker": "assistant",
         "text": "bob likes hiking and tea"},
        {"dia": "2:1", "session": "2", "date": "2026-01-02", "speaker": "user",
         "text": "alice likes tea in denver"},
    ]
    question = "which city does alice live in"
    monkeypatch.setattr(build_rows, "groups", lambda *_: [("tiny", turns, [("city", question, ["1:1"], "single")])])
    offline = build_rows.build("tiny", "cpu", cb=cb, retrieval=retrieval, pool_factor=2)
    (row,) = offline["rows"]
    assert offline["meta"]["colbert_sha"] == cb.fingerprint()
    assert offline["meta"]["retrieval"] == retrieval
    assert offline["meta"]["pool_factor"] == 2

    mem = DamaMemory.load(fast_dir=root, device="cpu", unified_dense=unified)
    assert make_bge.call_count == (0 if unified else 2)
    mem.add(turns)
    (online,), _ = mem._prepare([question])
    store = mem._fast_store
    first_line = strip_id(mem._reader.texts[0])
    with monkeypatch.context() as patch:
        patch.setattr(cb, "pool_factor", 1)
        (unpooled,) = cb.docs([first_line])
    assert len(store.vecs[0]) < len(unpooled)
    np.testing.assert_allclose(store.vecs[0], pool_tokens(unpooled, factor=2), atol=5e-4)
    np.testing.assert_array_equal(row["idx"], online["idx"])
    assert row["feats"].shape == online["feats"].shape == (3, 13)
    np.testing.assert_array_equal(row["feats"], online["feats"])
    np.testing.assert_array_equal(row["cap"], online["cap"])
    assert row["cost"] == online["cost"]

    cq = online["_cq"] if unified else mem.fast.colbert.queries([question])[0]
    profiles = store.maxsim(cq, online["idx"])
    assert row["ms"].shape == profiles.shape == (3, 32)
    np.testing.assert_allclose(row["ms"], profiles, atol=5e-4)
    np.testing.assert_allclose(row["qmean"], cq.mean(0), atol=5e-4)
    raw_means = np.stack([v.mean(0) for v in store.vecs])
    np.testing.assert_allclose(store.means, raw_means, atol=1e-7)
    np.testing.assert_allclose(offline["line_means"]["tiny"], raw_means, atol=5e-4)
    dense_means = store.dense_means()
    assert not np.allclose(raw_means, dense_means)
    np.testing.assert_allclose(np.linalg.norm(dense_means, axis=1), 1, atol=1e-6)
    if unified:
        np.testing.assert_allclose(mem._reader.vectors, dense_means, atol=1e-6)

    scores = train_fast.predict(net, [row], offline["line_means"], "cpu")["city"]
    (served_scores,) = mem.fast.score([online], store, precomputed_cq=cq[None])
    np.testing.assert_allclose(scores, served_scores, atol=2e-3)

    # Exercise selection with a budget that can fit exactly one line.
    mem.budget = max(row["cost"])
    chosen = pack(np.round(scores, mem.score_decimals), row["cost"], budget=mem.budget)
    assert len(chosen) == 1
    spy = Mock(wraps=mem.fast.colbert.queries)
    monkeypatch.setattr(mem.fast.colbert, "queries", spy)
    packet = mem.packet(question)
    assert packet["ids"] == [row["dia"][i] for i in chosen]
    assert packet["read"] == len(row["idx"])
    assert packet["cap_read"] == int(row["cap"].sum())
    assert packet["evidence_p"] is None
    spy.assert_called_once_with([question])


def test_onnx_cache_reexports_when_fingerprint_or_precision_changes(tmp_path, monkeypatch):
    ort = SimpleNamespace(SessionOptions=lambda: SimpleNamespace(add_session_config_entry=Mock()),
                          GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1),
                          InferenceSession=Mock())
    quantize = Mock(side_effect=lambda src, dst, **_: Path(dst).write_bytes(Path(src).read_bytes() + b":int8"))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization",
                        SimpleNamespace(QuantType=SimpleNamespace(QInt8="qint8"), quantize_dynamic=quantize))
    exports = []

    def export(_net, _sample, target, **_kwargs):
        exports.append(target)
        Path(target).write_bytes(f"export {len(exports)}".encode())

    monkeypatch.setattr(torch.onnx, "export", export)
    model, path = torch.nn.Identity(), tmp_path / "query.onnx"
    sidecar = tmp_path / "query.onnx.meta.json"
    for sha, precision, counter, payload in [
        ("first", "fp32", 1, b"export 1"),
        ("first", "fp32", 1, b"export 1"),
        ("second", "fp32", 2, b"export 2"),
        ("second", "int8", 3, b"export 3:int8"),
        ("second", "int8", 3, b"export 3:int8"),
    ]:
        assert onnx_session(model, (torch.zeros(1),), path, quantize=precision,
                            meta={"colbert_sha": sha}) is ort.InferenceSession.return_value
        assert len(exports) == counter
        assert path.read_bytes() == payload
        assert json.loads(sidecar.read_text()) == {"colbert_sha": sha, "quantize": precision}
    assert quantize.call_count == 1


def _tea_turn(text):
    return {"session": "1", "date": "2026-01-01", "speaker": "user", "text": text}


def test_memory_zero_deadline_skips_selector_submission(monkeypatch):
    selector = Mock()
    mem = DamaMemory(_bow, _bow, selector, deadline_ms=0)
    executor = Mock()
    monkeypatch.setattr(mem, "_deadline_pool", executor)
    mem.add([_tea_turn("blue tea mug")])
    packet = mem.packet("blue tea")
    assert packet["degraded"] is True
    assert packet["ids"] == ["1:1"]
    selector.assert_not_called()
    executor.submit.assert_not_called()


def test_hub_timeout_cache_and_defensive_copies(monkeypatch):
    selector = Mock(return_value=([np.ones(1)], [0.9]))
    with DamaHub(_bow, _bow, selector, batch_wait_ms=0) as hub:
        hub.add("scope", [_tea_turn("blue tea mug")])
        # Simulate a timed-out wait and let the hub cancel the real pending future.
        pending = Future()
        with monkeypatch.context() as patch:
            patch.setattr(pending, "result", Mock(side_effect=FutureTimeout))
            patch.setattr(hub._batcher, "submit", Mock(return_value=pending))
            patch.setattr(hub, "deadline_ms", 10_000)
            degraded = hub.packet("scope", "blue tea")
            hub._batcher.submit.assert_called_once()
        assert pending.cancelled()
        assert degraded["degraded"] is True and degraded["cached"] is False
        assert not hub._cache
        selector.assert_not_called()

        fresh = hub.packet("scope", "blue tea")
        assert fresh["degraded"] is False and fresh["cached"] is False
        assert fresh["evidence_p"] == 0.9
        pack_ms = fresh["ms"]["pack"]
        fresh["ids"].append("x")
        fresh["ms"]["pack"] = -1
        cached = hub.packet("scope", "blue tea")
        assert cached["cached"] is True
        assert cached["ids"] == ["1:1"] and cached["ms"]["pack"] == pack_ms
        cached["ids"].append("x")
        cached["ms"]["pack"] = -1
        again = hub.packet("scope", "blue tea")
        assert again["ids"] == ["1:1"] and again["ms"]["pack"] == pack_ms
        selector.assert_called_once()
    assert hub._batcher._threads and all(not worker.is_alive() for worker in hub._batcher._threads)
    with pytest.raises(RuntimeError, match="Batcher is closed"):
        hub._batcher.submit([])


def test_hub_advice_provenance_uses_the_scored_snapshot():
    def select(items):
        assert hub.delete("scope", ["1:1"]) == 1
        return [np.ones(len(lines)) for _, lines in items], [0.9]

    def generate(messages, _max_new):
        if "source_id" in messages[0]["content"]:
            return json.dumps({"source_id": "1:1", "quote": "Taiwanese high mountain oolong"})
        return "ANSWER: Brew Alishan oolong."

    with DamaHub(_bow, _bow, select, batch_wait_ms=0, advice_mode="provenance") as hub:
        hub.add("scope", [_tea_turn("I drink Taiwanese high mountain oolong every morning.")])
        question = "Can you recommend an oolong beverage for morning?"
        answer = hub.ask("scope", question, generate, style="assistant")
        assert answer["provenance"] == "accepted"
        assert answer["source_id"] == "1:1"
        assert answer["packet"]["ids"] == ["1:1"]
        assert not hub._cache
        assert hub.packet("scope", question, style="assistant")["ids"] == []


@pytest.mark.parametrize("index_problem", [None, "fingerprint", "offset"])
def test_hub_manifest_persists_ids_and_restores_compatible_indexes(tmp_path, index_problem):
    fast = _StubFast()
    fast.fingerprint = lambda: {"colbert_sha": "local-colbert", "fastnet_sha": "local-net"}
    with DamaHub(_bow, _bow, fast=fast) as hub:
        hub.add("scope", [_tea_turn("blue tea"), _tea_turn("red tea")])
        assert hub.delete("scope", ["1:2"]) == 1
        hub.save(tmp_path)
        manifest = json.loads((tmp_path / "hub.json").read_text())
        (scope,) = manifest["scopes"]
        assert manifest["schema_version"] == 2
        assert manifest["fast_fingerprint"] == fast.fingerprint()
        assert manifest["embed_id"]
        assert scope["turn_ids_sha"] == hashlib.sha256(json.dumps(["1:1"]).encode()).hexdigest()
        assert scope["session_counts"] == {"1": 2}
        assert scope["turn_count"] == 1 and scope["has_dense"] and scope["has_fast"]

        if index_problem == "fingerprint":
            fast.fingerprint = lambda: {"colbert_sha": "other-colbert", "fastnet_sha": "local-net"}
        elif index_problem == "offset":
            fast_file = tmp_path / scope["dir"] / "fast.npz"
            with np.load(fast_file) as saved:
                arrays = dict(saved)
            arrays["st"][0] = len(arrays["buf"])
            np.savez(fast_file, **arrays)

        hub.packet("scope", "tea")
        assert hub._cache
        gen = hub._gen
        hub.load_state(tmp_path)
        assert hub._gen == gen + 1 and not hub._cache
        mem = hub._scopes["scope"]
        assert (mem._reader is None) == (index_problem is not None)
        assert (mem._fast_store is None) == (index_problem is not None)
        fast.encode_calls.clear()
        rebuilt = hub.packet("scope", "tea")
        assert rebuilt["ids"] == ["1:1"] and rebuilt["cached"] is False
        assert len(fast.encode_calls) == int(index_problem is not None)
        hub.add("scope", [_tea_turn("green tea")])
        assert [turn["dia"] for turn in mem.turns] == ["1:1", "1:3"]
    assert hub._qbatch._threads and all(not worker.is_alive() for worker in hub._qbatch._threads)
    assert hub._fast._threads and all(not worker.is_alive() for worker in hub._fast._threads)


def test_memory_delete_and_build_recover_from_fast_store_errors(monkeypatch):
    mem = DamaMemory(_bow, _bow, fast=_StubFast())
    mem.add([_tea_turn("blue tea"), _tea_turn("red tea")])
    before = mem.packet("tea")["ids"]
    reader, store = mem._reader, mem._fast_store

    with monkeypatch.context() as patch:
        patch.setattr(FastStore, "slice_keep", Mock(side_effect=RuntimeError("slice failed")))
        with pytest.raises(RuntimeError, match="slice failed"):
            mem.delete(["1:2"])
    assert mem._reader is reader and mem._fast_store is store
    assert set(mem._turn_by_id) == {"1:1", "1:2"}
    assert mem._last_indexed == {"1": 1}
    assert mem.packet("tea")["ids"] == before
    assert mem.delete(["1:2"]) == 1

    mem.add([_tea_turn("green tea")])
    extend = FastStore.extend

    def fail_after_extend(store, vecs):
        extend(store, vecs)
        raise RuntimeError("extend failed")

    with monkeypatch.context() as patch:
        patch.setattr(FastStore, "extend", fail_after_extend)
        with pytest.raises(RuntimeError, match="extend failed"):
            mem.packet("tea")
    assert mem._reader is None and mem._fast_store is None
    assert mem._last_indexed == {}
    assert [turn["dia"] for turn in mem.turns] == ["1:1", "1:3"]
    assert mem.packet("tea")["ids"] == ["1:1", "1:3"]
    assert mem._reader.n == len(mem._fast_store) == 2
    assert list(mem._reader.prev) == [-1, 0]


@pytest.mark.parametrize(("array", "value", "message"), [
    ("st", 2, "offsets or lengths"),
    ("st", -1, "offsets or lengths"),
    ("ln", 3, "offsets or lengths"),
    ("buf", np.nan, "must be finite"),
    ("means", np.inf, "must be finite"),
])
def test_fast_store_rejects_invalid_serialized_arrays(array, value, message):
    store = FastStore()
    store.extend([np.ones((2, 4), dtype=np.float32)])
    arrays = store.to_arrays()
    arrays[array].flat[0] = value
    with pytest.raises(ValueError, match=message):
        FastStore.from_arrays(**arrays)


@pytest.mark.parametrize(("flags", "message"), [
    (["--unified-dense"], "--unified-dense requires --fast"),
    (["--selector", "selector", "--fast", "fast"], "cannot combine --selector and --fast"),
    (["--onnx-quant", "int8"], "--onnx-quant requires --onnx"),
])
def test_cli_rejects_incompatible_flags(flags, message, monkeypatch, capsys):
    load = Mock()
    monkeypatch.setattr(DamaMemory, "load", load)
    with pytest.raises(SystemExit) as exc:
        cli_main(["ask", "unused.json", "Where is my tea?", *flags])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    load.assert_not_called()


def test_beam_answer_prefers_line_start_header():
    inline = "A note about NO ANSWER: and the answer: in regular prose."
    assert parse_beam_answer(inline) == inline
    assert parse_beam_answer(f"{inline}\nANSWER: First\n  ANSWER: Final\n{inline}") == f"Final\n{inline}"


def test_wildchat_single_user_histories_avoid_topup():
    convs = [
        {"ip": ip, "hash": f"chat-{i}", "ts": f"2026-01-{i + 1:02}",
         "msgs": [("user", f"My topic is number {i}"), ("assistant", "I can help.")]}
        for i, ip in enumerate(["one", "one", "one", "two", "three"])
    ]
    (single,) = make_histories(convs, n=1, sessions=(3, 5), allow_topup=False)
    (mixed,) = make_histories(convs, n=1, sessions=(5, 5))
    assert (single["users"], single["single_user"], single["episodes"]) == (1, True, 3)
    assert single["episode_ips"] == ["one", "one", "one"]
    assert (mixed["users"], mixed["single_user"], mixed["episodes"]) == (3, False, 5)
    assert single_user_histories([mixed, single, {**mixed, "single_user": True}]) == [single]


def test_teacher_ua_v2_rejects_mixed_and_named_histories():
    history = {"users": 2, "speakers": ["user", "assistant"], "turns": []}
    with pytest.raises(ValueError, match="mixed-user history"):
        build_ua_v2_prompt(history, [1, 2])
    assert "cross_update" in build_ua_v2_prompt(history, [1, 2], allow_mixed=True)
    with pytest.raises(ValueError, match="requires user-assistant"):
        build_ua_v2_prompt({**history, "users": 1, "speakers": ["Alice", "Bob"]}, [1, 2])


def test_teacher_ua_v2_filters_invalid_questions_and_leakage():
    history = {"turns": [
        {"dia": "1:1", "episode": 1, "date": "2026-01-01", "speaker": "user",
         "text": "I prefer jasmine green tea with honey in winter."},
        {"dia": "2:1", "episode": 2, "date": "2026-01-01", "speaker": "user", "text": "I switched to oolong."},
        {"dia": "3:1", "episode": 3, "date": "2026-02-01", "speaker": "user", "text": "I switched to oolong."},
    ]}
    items = [
        {"kind": "temporal_delta", "q": "When did I switch to oolong?", "a": "Same day", "ev": [1, 2]},
        {"kind": "temporal_delta", "q": "When did I start drinking oolong?", "a": "February", "ev": [1, 3]},
        {"kind": "standing_instruction", "q": "How should you format my summaries?", "a": "word " * 31, "ev": [1]},
        {"kind": "cue_preference", "q": "Do I prefer jasmine green tea with honey in winter?", "a": "Yes", "ev": [1]},
        {"kind": "cue_preference", "q": "Which warm beverage should I serve at my party?", "a": "Jasmine tea", "ev": [1]},
    ]
    temporal, preference = parse_ua_v2_questions(json.dumps(items), history, [1, 2, 3])
    assert temporal == {"kind": "temporal_delta", "question": items[1]["q"], "answer": "February",
                        "evidence": ["1:1", "3:1"]}
    assert preference == {"kind": "cue_preference", "question": items[4]["q"], "answer": "Jasmine tea",
                          "evidence": ["1:1"]}
    duplicate = {**temporal, "question": "  " + temporal["question"].upper().replace(" ", "  "), "answer": "March"}
    assert dedup_qa([temporal, preference, duplicate]) == [temporal, preference]

    leaked_question = "Which warm beverage should I serve at my party?"
    leaked_across_answer = {"question": "Where did I stash the brass key", "answer": "under the flowerpot"}
    kept, dropped = filter_v2_leakage(
        [temporal, preference, leaked_across_answer],
        [leaked_question, "Someone left the brass key under the flowerpot yesterday."],
    )
    assert kept == [temporal] and dropped == 2


def test_train_predict_restores_training_on_success_and_failure(fast_experiment, monkeypatch):
    train_fast = fast_experiment("train_fast")
    net = FastNet(d=32, layers=1, dim=16).train()
    row = {"qid": "q", "hid": "h", "idx": np.array([0]), "feats": np.zeros((1, 13), np.float32),
           "ms": np.zeros((1, 32), np.float32), "qmean": np.zeros(16, np.float32), "cost": [5], "cap": [True]}
    means = {"h": np.zeros((1, 16), np.float32)}
    modes = []
    with net.register_forward_pre_hook(lambda module, _args: modes.append(module.training)):
        result = train_fast.predict(net, [row], means, "cpu")
    assert modes == [False]
    assert result["q"].shape == (1,) and np.isfinite(result["q"]).all()
    assert net.training is True

    def fail(*_args):
        assert net.training is False
        raise RuntimeError("forward failed")

    monkeypatch.setattr(net, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        train_fast.predict(net, [row], means, "cpu")
    assert net.training is True


def test_train_cli_defaults_to_no_win_head(fast_experiment, monkeypatch):
    train_fast = fast_experiment("train_fast")
    meta = {**dict.fromkeys(train_fast.CACHE_KEYS, "bge"), "adaptive_dense_k": False,
            "dim": 16, "kind": "gte", "pool_factor": 2}
    monkeypatch.setattr(train_fast, "load", lambda _: {"meta": meta, "rows": [], "line_means": {}})
    factory = Mock(side_effect=RuntimeError("reached FastNet constructor"))
    monkeypatch.setattr(train_fast.F, "FastNet", factory)
    monkeypatch.setattr(sys, "argv", ["train_fast.py", "--device", "cpu"])
    with pytest.raises(RuntimeError, match="reached FastNet constructor"):
        train_fast.main()
    factory.assert_called_once_with(d=128, layers=2, pos=False, dim=16, win_head=False)


def test_distillation_coverage_counts_missing_targets(fast_experiment):
    train_fast = fast_experiment("train_fast")
    covered = {"qid": "q", "idx": [0, 2], "labels": [1, 0], "missing": 1}
    unmatched = {"qid": "other", "idx": [1], "labels": [1], "missing": 0, "tp": [0.5]}
    coverage = train_fast.attach_teacher({"m6": [covered, unmatched]}, {("m6", "q"): {0: 0.7, 1: 0.9}})
    np.testing.assert_allclose(covered["tp"], [0.7, np.nan])
    assert "tp" not in unmatched
    expected = {"matched_questions": 1, "total_questions": 2, "supervised_candidate_frac": 1 / 3,
                "teacher_top8_retention": 0.5, "gold_in_teacher_frac": 1 / 3}
    assert coverage == {"per_set": {"m6": expected}, "overall": expected}


def test_finetune_defaults_short_budget_and_missing_teacher(fast_experiment, tmp_path, monkeypatch):
    ft = fast_experiment("ft_colbert")
    expected = {"epochs": 0.5, "lines": 24, "bq": 4, "win_head": 0, "limit_h": 0}
    assert {key: ft.CONFIG[key] for key in expected} == expected
    assert ft.stage_deadline("rows_max_h") is None

    monkeypatch.setattr(ft, "START", 100)
    monkeypatch.setattr(ft, "time", SimpleNamespace(monotonic=lambda: 130, time=ft.time.time))
    monkeypatch.setitem(ft.CONFIG, "limit_h", 0.1)
    assert ft.stage_deadline("ft_max_h") == 460
    assert ft.time_left(ft.stage_deadline("rows_max_h")) == 330

    build_rows = fast_experiment("build_rows")
    build = Mock(return_value={"rows": [{"qid": "fixture"}]})
    monkeypatch.setattr(build_rows, "build", build)
    monkeypatch.setattr("dama_model.fast.ColBERT", Mock(return_value=object()))
    monkeypatch.setattr(ft, "OUT", tmp_path)
    monkeypatch.setattr(ft, "R", {"settings": {}, "errors": {}})
    ft.build_all_rows(["m6"], "cpu", False, tmp_path / "colbert")
    build.assert_called_once()
    assert ft.R["settings"]["rows_m6"]["rows"] == 1

    monkeypatch.setenv("DAMA_TEACHER", str(tmp_path / "missing-*.jsonl"))
    with pytest.raises(RuntimeError, match="No teacher targets found"):
        ft.examples()


def test_eval_reader_runs_outside_kaggle_and_uses_one_gpu(fast_experiment, monkeypatch):
    reader = fast_experiment("eval_reader")
    assert reader.KAGGLE is False
    assert reader.CONFIG["run_reader"] is True
    assert reader.CONFIG["gpus"] == ""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Mock GPU")
    monkeypatch.setattr(reader, "exp", reader.OUT, raising=False)
    monkeypatch.setattr(reader, "DamaMemory", DamaMemory, raising=False)
    monkeypatch.setattr(reader, "data", lambda: [])
    monkeypatch.setattr(reader, "dama_arms", lambda *_: ({}, {}))
    # Stop at server construction after the real reader entry point resolves GPU IDs.
    srv = Mock(side_effect=RuntimeError("reached reader server"))
    monkeypatch.setitem(sys.modules, "dama_paper_v3b", SimpleNamespace(
        Bm=SimpleNamespace(install_vllm=lambda _: True), VLLM="mock", Srv=srv,
    ))
    with pytest.raises(RuntimeError, match="reached reader server"):
        reader.main()
    assert reader.R["settings"]["reader_gpus"] == "0"
    assert srv.call_args.args[1] == "0"


@pytest.mark.parametrize(("bad_sha", "message"), [
    (True, "metadata mismatch.*colbert_sha"),
    (False, "S0 QID parity failed.*1 missing, 1 extra"),
])
def test_eval_fast_fails_closed_on_cache_or_s0_mismatch(fast_experiment, tmp_path, monkeypatch, bad_sha, message):
    evaluator = fast_experiment("eval_fast")
    meta = {"colbert_sha": "original", "retrieval": "unified", "pool_factor": 2, "dim": 16}
    saved = {**meta, "colbert_sha": "different" if bad_sha else meta["colbert_sha"]}
    (tmp_path / "fastnet.json").write_text(json.dumps(saved))
    monkeypatch.setattr(evaluator.T, "load", lambda _: {"meta": meta, "rows": [{"qid": "dev"}], "line_means": {}})
    monkeypatch.setattr(evaluator.T, "S0_PATH", tmp_path / "s0.jsonl")
    evaluator.T.S0_PATH.touch()
    monkeypatch.setattr(evaluator.T, "load_s0", lambda: {"other": True})
    monkeypatch.setattr(sys, "argv", ["eval_fast.py", str(tmp_path)])
    with pytest.raises(ValueError, match=message):
        evaluator.main()


def test_ft_colbert_finetune_and_resume(fast_experiment, tmp_path, monkeypatch):
    ft = fast_experiment("ft_colbert")
    fast_dir = _save_offline_fast_dir(tmp_path / "offline", kind="gte", dim=16, win_head=False, pool_factor=1)
    ft_out = tmp_path / "ft_out"
    ft_out.mkdir()
    monkeypatch.setattr(ft, "OUT", ft_out)
    monkeypatch.setattr(ft, "R", {"settings": {}, "errors": {}, "notes": []})
    for k, v in {
        "kind": "gte", "bq": 2, "lines": 2, "epochs": 1.0, "ckpt_every": 1,
        "resume": True, "grad_ckpt": False, "device": "cpu", "max_examples": 0,
        "limit_h": 0, "ft_max_h": 0, "expect_train_ex": 0,
    }.items():
        monkeypatch.setitem(ft.CONFIG, k, v)
    monkeypatch.setattr("dama_model.fast.ColBERT", lambda dev, *a, **kw: ColBERT(dev, fast_dir / "colbert", **kw))

    texts = {("m6", "h1"): ["alice lives in denver", "bob likes hiking and tea"]}
    ex = [{"hid": ("m6", "h1"), "q": "which city does alice live in", "idx": [0, 1], "p": [0.9, 0.1], "gold": [0]}] * 4

    ft.finetune(ex, texts)
    assert (ft_out / "ft_ckpt.pt").exists()
    assert (ft_out / "colbert_ft" / "colbert.json").exists()
    assert ft.R["settings"]["finetune"]["steps"] == 2
    assert ft.R["settings"]["finetune"]["target_steps"] == 2
    assert ft.R["settings"]["finetune"]["completed"] is True

    # Calling again with resume=True reloads ft_ckpt.pt (step 2/2) cleanly without re-running steps.
    ft.finetune(ex, texts)
    assert ft.R["settings"]["finetune"]["steps"] == 2
    assert ft.R["settings"]["finetune"]["completed"] is True

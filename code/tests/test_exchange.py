"""Unit tests for opt-in provenance packing and bounded exchange retrieval."""
import numpy as np
import pytest

from dama_model.exchange import (
    RESIDUAL_DIM,
    ExchangeIndex,
    compute_residual_features,
    is_personal_event,
    message_key,
    pack_provenance,
    pack_provenance_gated,
    query_clauses,
)
from dama_model.fast import FastNet
from dama_model.memory import DamaMemory


def test_is_personal_event_predicate():
    assert is_personal_event("How many books did I read last month?")
    assert is_personal_event("When did I buy my bicycle?")
    assert is_personal_event("Which cities did I visit before June?")
    assert not is_personal_event("Can you recommend a book for my trip?")
    assert not is_personal_event("What did you tell me last week about books?")
    assert not is_personal_event("What is the capital of France?")
    assert not is_personal_event("How many books did Caroline read last month?")


def test_pack_provenance_reserves_user_tokens_within_budget():
    # Two high-scoring long assistant turns (450 tok each), then another long assistant turn,
    # followed by short user turns ranked within top 32.
    scores = [10.0, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5]
    cost = [450, 450, 500, 100, 100, 100, 400]
    is_user = [False, False, False, True, True, True, False]
    chosen = pack_provenance(scores, cost, is_user, budget=1500, top_k=32, keep_top=2, user_reserve=750)
    # Top-2 assistant turns preserved (900 tok), then all 3 user turns admitted (300 tok, total 1200),
    # then 500-tok assistant skipped (>1500), then remaining 400-tok assistant skipped (1600>1500).
    assert chosen[:2] == [0, 1]
    assert set(chosen) == {0, 1, 3, 4, 5}
    assert sum(cost[j] for j in chosen) <= 1500


def test_message_key_handles_beam_and_chat_turns():
    # BEAM multi-chunk message: dia prefix != session
    assert message_key({"session": "b0", "dia": "42:0"}) == ("b0", "42")
    assert message_key({"session": "b0", "dia": "42:1"}) == ("b0", "42")
    # Explicit mid overrides dia parsing
    assert message_key({"session": "s1", "dia": "s1:0", "mid": 99}) == ("s1", "99")
    # LongMemEval / LoCoMo / M1 / M6 single-chunk turns stay distinct
    assert message_key({"session": "s1", "dia": "s1:0"}) == ("s1", "s1:0")
    assert message_key({"session": "s1", "dia": "s1:1"}) == ("s1", "s1:1")
    assert message_key({"session": "s1", "dia": "s1~2:0"}) == ("s1", "s1~2:0")
    assert message_key({"session": 1, "dia": "D1:1"}) == ("1", "D1:1")
    assert message_key({"session": 1, "dia": "D1:2"}) == ("1", "D1:2")


def test_pack_provenance_gated_separates_monologues_from_short_chunks():
    q = "When did I buy my bicycle?"
    # LongMemEval-like: 2 long assistant turns (400 tok each = 800 >= 500) + short user turns
    scores = [10.0, 9.0, 8.5, 8.0, 7.5]
    cost_lme = [400, 400, 400, 60, 60]
    speakers = ["assistant", "assistant", "assistant", "user", "user"]
    got_lme = pack_provenance_gated(q, scores, cost_lme, speakers, budget=1500, length_gate=True)
    # Gate activates: preserves top-2 (800 tok), admits both user turns (120 tok), skips 3rd 400-tok assistant? Wait 800+120+400=1320<=1500
    assert 3 in got_lme and 4 in got_lme

    # BEAM-like: short 75-tok chunks (no assistant line >= 160 tok) -> stays ordinary pack
    cost_beam = [75] * 25
    scores_beam = list(range(25, 0, -1))
    speakers_beam = ["assistant"] * 20 + ["user"] * 5
    got_beam = pack_provenance_gated(q, scores_beam, cost_beam, speakers_beam, budget=1500, length_gate=True)
    assert got_beam == list(range(20))


def test_tail_calibrated_rrf_strictly_below_original_union():
    dim = 4
    turns = [
        {"session": "b0", "dia": "11:0", "date": "1 Jan 2024", "speaker": "user", "text": "I started pottery at Clayworks."},
        {"session": "b0", "dia": "12:0", "date": "1 Jan 2024", "speaker": "assistant", "text": "Clayworks wheel guide."},
    ] + [
        {"session": "b1", "dia": f"{20+k}:0", "date": "2 Jan 2024", "speaker": "assistant", "text": f"Ceramics guide {k}."}
        for k in range(30)
    ]
    vecs = np.zeros((len(turns), dim), dtype=np.float32)
    vecs[0] = [0.5, 0.86, 0, 0]
    vecs[1:] = [0.95, 0.31, 0, 0]
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    idx = ExchangeIndex.build(turns, vecs)
    qvec = np.array([0.95, 0.31, 0, 0], dtype=np.float32)
    qvec /= np.linalg.norm(qvec)
    dense = vecs @ qvec
    bm = np.zeros(len(turns), dtype=np.float32)
    dense_top = np.argsort(-dense)[:20]
    assert 0 not in dense_top
    pool_idx, rrf, meta = idx.select_pool(
        "What pottery workshop did I start?", qvec, dense, bm, dense_top,
        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
        keep_dense=12, max_inject=8, rrf_mode="tail",
    )
    assert 0 in pool_idx
    min_orig = min(meta["orig_rrf"].values())
    assert rrf[0] < min_orig
    assert meta["injected_new"] >= 1


def test_residual_fastnet_zero_init_exact_parity():
    import torch
    base = FastNet(d=128, layers=2, dim=128)
    v2 = FastNet(d=128, layers=2, dim=128, residual_dim=RESIDUAL_DIM, residual_hidden=48)
    v2.load_state_dict(base.state_dict(), strict=False)
    base.eval(); v2.eval()
    B, N = 2, 10
    Fe = torch.randn(B, N, 13)
    S = torch.rand(B, N, 32)
    I = torch.randn(B, N, 128)
    C = torch.ones(B, N, dtype=torch.bool)
    K = torch.full((B, N), 50.0)
    M = torch.ones(B, N, dtype=torch.bool)
    RF = torch.randn(B, N, RESIDUAL_DIM)
    with torch.no_grad():
        lg0 = base(Fe, S, I, C, K, M)
        lg1 = v2(Fe, S, I, C, K, M, res_feats=RF)
    assert torch.allclose(lg0, lg1, atol=1e-6)
    # Also test compute_residual_features shape and finiteness
    turns = [{"session": "s1", "dia": f"s1:{i}", "speaker": "user" if i % 2 == 0 else "assistant", "text": f"t {i}"} for i in range(N)]
    rf = compute_residual_features("When did I buy it?", np.arange(N), Fe[0].numpy(), [50]*N, lg0[0].numpy(), turns)
    assert rf.shape == (N, RESIDUAL_DIM) and np.isfinite(rf).all()


def test_query_clauses_splits_conjunctive_questions():
    q = "Put my trip to Kyoto, adopting a rescue dog, and starting violin lessons in chronological order."
    clauses = query_clauses(q, max_clauses=3)
    assert len(clauses) == 3
    assert any("kyoto" in c for c in clauses)
    assert any("rescue" in c for c in clauses)
    assert any("violin" in c for c in clauses)
    assert query_clauses("Where did I buy coffee?") == []


def test_exchange_index_recovers_user_anchor_with_bounded_pool():
    # Construct a history where assistant messages have many chunks (drowning dense_k)
    # and use odd/even IDs inverted to prove role metadata (not ID parity) drives indexing.
    dim = 8
    turns = []
    vecs = []
    # 1. Target user message with odd message ID "11" (2 chunks) + assistant reply with even ID "12" (5 chunks)
    turns.append({"session": "b0", "dia": "11:0", "date": "1 Jan 2024", "speaker": "user",
                  "text": "I started learning pottery at Clayworks studio in January."})
    vecs.append([0.6, 0.8, 0, 0, 0, 0, 0, 0])
    turns.append({"session": "b0", "dia": "11:1", "date": "1 Jan 2024", "speaker": "user",
                  "text": "Always keep all my workshop answers under three bullet points."})
    vecs.append([0.5, 0.86, 0, 0, 0, 0, 0, 0])
    for k in range(5):
        turns.append({"session": "b0", "dia": f"12:{k}", "date": "1 Jan 2024", "speaker": "assistant",
                      "text": f"Here is pottery wheel guide section {k} with detailed steps."})
        vecs.append([0.95, 0.31, 0, 0, 0, 0, 0, 0])
    # 2. Many distractor assistant chunks that score higher in dense than the user message
    for m in range(20, 40):
        for k in range(4):
            turns.append({"session": "b1", "dia": f"{m}:{k}", "date": "2 Jan 2024", "speaker": "assistant",
                          "text": f"General ceramics overview paragraph {m} part {k}."})
            vecs.append([0.92, 0.39, 0, 0, 0, 0, 0, 0])

    vecs = np.asarray(vecs, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    idx = ExchangeIndex.build(turns, vecs)
    assert idx.has_roles
    assert len(idx.user_msg_ids) == 1
    assert idx.msg_user_anchor[idx.chunk_to_msg[2]] == idx.user_msg_ids[0]

    qvec = np.array([0.95, 0.31, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    qvec /= np.linalg.norm(qvec)
    dense = vecs @ qvec
    bm = np.zeros(len(turns), dtype=np.float32)
    # Simulate dense_top missing the user chunks (indices 0, 1) completely
    dense_top = np.argsort(-dense)[:30]
    assert 0 not in dense_top and 1 not in dense_top
    bm_top = np.zeros(0, dtype=np.int64)
    ent_top = np.zeros(0, dtype=np.int64)

    pool_idx, rrf, _meta = idx.select_pool(
        "What pottery workshop did I start?", qvec, dense, bm, dense_top, bm_top, ent_top,
        keep_dense=20, max_inject=10,
    )
    # Strictly bounded by original union size (30) and recovered a chunk of user message "11"
    assert len(pool_idx) <= len(dense_top)
    assert (0 in pool_idx) or (1 in pool_idx)
    assert all(rrf[int(i)] > 0 for i in pool_idx)


def test_exchange_index_two_person_chat_stays_neutral():
    turns = [
        {"session": "d1", "dia": "d1:1", "date": "1 May 2023", "speaker": "Caroline", "text": "I painted a sunrise."},
        {"session": "d1", "dia": "d1:2", "date": "1 May 2023", "speaker": "Melanie", "text": "That looks wonderful!"},
    ]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx = ExchangeIndex.build(turns, vecs)
    assert not idx.has_roles


def test_dama_memory_exchange_and_provenance_with_delete():
    def enc(xs):
        out = []
        for x in xs:
            v = np.array([float("pottery" in x.lower()) + 0.1, float("hiking" in x.lower()) + 0.1, 1.0], dtype=np.float32)
            v /= np.linalg.norm(v)
            out.append(v)
        return np.stack(out)

    class DummyFast:
        needs_selector_items = False

        def encode_lines(self, texts):
            return [np.ones((2, 4), dtype=np.float32) for _ in texts]

        def score(self, rows, store, with_window=False):
            scores = []
            for r in rows:
                # Score assistant turns higher than user turns to exercise provenance packing
                scores.append(np.linspace(1.0, 2.0, len(r["idx"]), dtype=np.float32))
            return (scores, [0.9] * len(rows)) if with_window else scores

    turns = [
        {"session": "s1", "dia": "s1:0", "date": "1 Jan 2024", "speaker": "user", "text": "I went hiking in Zion."},
        {"session": "s1", "dia": "s1:1", "date": "1 Jan 2024", "speaker": "assistant", "text": "Zion is great! " + ("detail " * 80)},
        {"session": "s2", "dia": "s2:0", "date": "5 Jan 2024", "speaker": "user", "text": "I started pottery class."},
        {"session": "s2", "dia": "s2:1", "date": "5 Jan 2024", "speaker": "assistant", "text": "Pottery is fun! " + ("tips " * 80)},
    ]
    m = DamaMemory(enc, enc, fast=DummyFast(), provenance_pack=True, exchange_retrieval=True, budget=1500)
    m.add(turns)
    pk = m.packet("When did I go hiking and start pottery?", style="assistant")
    assert pk["tokens"] <= 1500
    assert "s1:0" in pk["ids"] and "s2:0" in pk["ids"]
    assert m._reader.exchange_index is not None and m._reader.exchange_index.has_roles

    # Delete a turn and verify zero leaks in ExchangeIndex
    gone = m.delete(["s1:0"])
    assert gone == 1
    assert m._reader.exchange_index.n_chunks == 3
    pk2 = m.packet("When did I go hiking?", style="assistant")
    assert "s1:0" not in pk2["ids"]
    assert all(m._reader.exchange_index.chunk_to_msg[i] < len(m._reader.exchange_index.messages) for i in range(3))

    # Incremental append after delete works cleanly
    m.add([{"session": "s3", "dia": "s3:0", "date": "10 Jan 2024", "speaker": "user", "text": "I visited Kyoto."}])
    pk3 = m.packet("When did I visit Kyoto?", style="assistant")
    assert "s3:0" in pk3["ids"]
    assert m._reader.exchange_index.n_chunks == 4


def test_residual_context_matches_exhaustive_speaker_search():
    from dama_model.exchange import compute_residual_features
    import numpy as np

    names = ["A", "A", "B", "C", "B", "A"]
    turns = [dict(session="s" if i < 5 else "t", dia=f"D1:{i}", speaker=name)
             for i, name in enumerate(names)]
    logits = np.array([4, 3, 2, 2, 1, 0], dtype=np.float32)
    rf = compute_residual_features("When?", np.arange(6), np.zeros((6, 14)),
                                   [100] * 6, logits, turns)
    np.testing.assert_array_equal(rf[:, 18], [-2, -2, 0, 0, 0, -5])
    np.testing.assert_array_equal(rf[:, 17], [-1, 0, -1, -2, -2, -5])


def test_cached_training_geometry_matches_partial_message_at_inference():
    from dama_model.exchange import message_geometry

    turns = [dict(session="s", dia=f"42:{i}", mid="42", speaker="user", text="part")
             for i in range(3)]
    index = ExchangeIndex.build(turns, np.eye(3, dtype=np.float32))
    args = ("When?", np.array([1]), np.zeros((1, 14)), [20], np.array([1.]), turns)
    cached = compute_residual_features(*args, geometry=message_geometry(turns))
    live = compute_residual_features(*args, exchange_index=index)
    np.testing.assert_array_equal(cached, live)
    np.testing.assert_allclose(cached[0, 6:8], [np.log1p(3), 0.5])

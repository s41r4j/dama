"""Unit tests for dama_model.hub (pillar 4: one shared memory, many agents). Fake encoders and selectors, no models."""
import sys
import threading
import time
import zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from dama_agent.fake import FakeTier1
from dama_model.hub import DamaHub
from dama_model.memory import DamaMemory, Turn

FAKE = FakeTier1()
DOCS = lambda xs: FAKE.embed(list(xs))
QUERY = lambda xs: FAKE.embed(list(xs), query=True)
TEXTS = ["Hey Melanie! How are you doing today?", "Great, I painted a sunrise over the lake last year.",
         "I went to the LGBTQ support group yesterday.", "That sounds lovely, Caroline.",
         "My cat Miso is grey and very lazy.", "We went camping near the mountains with the kids in June."] * 5
QUESTIONS = ["What colour is the cat?", "When did Caroline go to the support group?", "What did Melanie paint?",
             "Where did they go camping?"]


def turns(prefix="D", n=len(TEXTS)):
    return [Turn(f"{prefix}{k // 6 + 1}:{k % 6 + 1}", f"{prefix}s{k // 6}", f"{k // 6 + 1} May 2023",
                 ["Caroline", "Melanie"][k % 2], TEXTS[k % len(TEXTS)], date_raw=f"1:56 pm on {k // 6 + 1} May, 2023")
            for k in range(n)]


def sel(items):          # deterministic, content-based scores (a stand-in for the trained selector)
    return [np.array([zlib.crc32(f"{q}|{l}".encode()) % 1000 / 1000 for l in lines]) for q, lines in items], [0.5] * len(items)


def single(selector=sel, ts=None, budget=60):
    m = DamaMemory(DOCS, QUERY, selector, budget=budget)
    m.add(ts or turns())
    return m


def test_hub_packets_equal_damamemory_packets():
    hub = DamaHub(DOCS, QUERY, sel, budget=60)
    hub.agent("w", write=["u1"]).add("u1", turns())
    ref = single()
    for q in QUESTIONS:
        assert hub.packet("u1", q)["ids"] == ref.packet(q)["ids"]
        assert hub.packet("u1", q)["text"] == ref.packet(q)["text"]


def test_concurrent_agents_get_serial_packets_and_are_batched():
    hub = DamaHub(DOCS, QUERY, sel, budget=60, batch_wait_ms=20)
    hub.add("u1", turns())
    ref = {q: single().packet(q)["ids"] for q in QUESTIONS}
    got, errs, barrier = {}, [], threading.Barrier(16)

    def agent(k):
        try:
            barrier.wait()
            q = QUESTIONS[k % len(QUESTIONS)] + f" (agent {k})"          # distinct questions: no cache sharing
            got[k] = (q, hub.packet("u1", q)["ids"])
        except Exception as e:     # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=agent, args=(k,)) for k in range(16)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs
    one = single()
    for q, ids in got.values():
        assert ids == one.packet(q)["ids"]
    b = hub.batching()
    assert b["requests"] == 16 and b["calls"] < 16                     # requests were scored together


def test_scope_isolation_and_permissions():
    hub = DamaHub(DOCS, QUERY, sel, budget=60)
    a = hub.agent("a", read=["u1"], write=["u1"])
    b = hub.agent("b", read=["u2"], write=["u2"])
    a.add("u1", turns("A"))
    b.add("u2", turns("B"))
    assert all(i.startswith("A") for i in a.packet("u1", QUESTIONS[0])["ids"])
    assert all(i.startswith("B") for i in b.packet("u2", QUESTIONS[0])["ids"])
    with pytest.raises(PermissionError):
        a.packet("u2", QUESTIONS[0])
    with pytest.raises(PermissionError):
        b.add("u1", turns("X", 2))
    reader = hub.agent("r", read=["u1"])
    with pytest.raises(PermissionError):
        reader.add("u1", turns("X", 2))


def test_cache_hits_and_writes_invalidate():
    hub = DamaHub(DOCS, QUERY, sel, budget=60)
    hub.add("u1", turns(n=12))
    p1 = hub.packet("u1", QUESTIONS[0])
    p2 = hub.packet("u1", QUESTIONS[0])
    assert not p1["cached"] and p2["cached"] and p1["ids"] == p2["ids"]
    v = hub.version("u1")
    hub.add("u1", [Turn("N1:1", "new", "9 May 2023", "Caroline", "My cat Miso turned grey and white.")])
    assert hub.version("u1") == v + 1
    p3 = hub.packet("u1", QUESTIONS[0])
    assert not p3["cached"]
    assert p3["ids"] == single(ts=turns(n=12) + [Turn("N1:1", "new", "9 May 2023", "Caroline",
                                                      "My cat Miso turned grey and white.")]).packet(QUESTIONS[0])["ids"]


def test_delete_removes_turns_for_good():
    hub = DamaHub(DOCS, QUERY, sel, budget=400)
    hub.add("u1", turns())
    cat = [t.id for t in turns() if "Miso" in t.text]
    assert set(cat) & set(hub.packet("u1", QUESTIONS[0])["ids"])
    assert hub.delete("u1", cat) == len(cat)
    pk = hub.packet("u1", QUESTIONS[0])
    assert not set(cat) & set(pk["ids"]) and "Miso" not in pk["text"]
    keep = [t for t in turns() if t.id not in cat]
    assert pk["ids"] == single(ts=keep, budget=400).packet(QUESTIONS[0])["ids"]


def test_fail_open_when_selector_is_late():
    def slow(items):
        time.sleep(0.3)
        return sel(items)
    hub = DamaHub(DOCS, QUERY, slow, budget=60, deadline_ms=50)
    hub.add("u1", turns())
    pk = hub.packet("u1", QUESTIONS[0])
    assert pk["degraded"] and pk["ids"] == single(None).packet(QUESTIONS[0])["ids"]      # the pool-order packet
    assert hub.stats["degraded"] == 1


def test_concurrent_writes_and_reads_stay_consistent():
    hub = DamaHub(DOCS, QUERY, sel, budget=60)
    hub.add("u1", turns(n=6))
    extra = turns("W", 24)
    errs = []

    def writer():
        for t in extra:
            hub.add("u1", [t])

    def reader(k):
        try:
            for _ in range(10):
                pk = hub.packet("u1", QUESTIONS[k % 4])
                assert pk["tokens"] <= 60
        except Exception as e:     # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=writer)] + [threading.Thread(target=reader, args=(k,)) for k in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs
    final = single(ts=turns(n=6) + extra)
    for q in QUESTIONS:
        assert hub.packet("u1", q)["ids"] == final.packet(q)["ids"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


class StubFast:
    """DAMA-fast's interface (dama_model.fast.FastSelector) without models: line 'vectors' at write, pool scores at read."""
    def __init__(self, delay=0.0):
        self.encoded, self.delay, self.calls = 0, delay, []

    def encode_lines(self, texts):
        self.encoded += len(texts)
        return [np.full((2, 96), (hash(t) % 997) / 997, dtype=np.float16) for t in texts]

    def score(self, rows, store):
        stores = store if isinstance(store, list) else [store] * len(rows)
        self.calls.append(len(rows)); time.sleep(self.delay)
        return [np.array([float(st.vecs[int(i)][0, 0]) + (hash((x["q"], int(i))) % 7) / 100 for i in x["idx"]])
                for x, st in zip(rows, stores)]


def test_parallel_encoders_overlap_and_use_the_correct_question():
    from types import SimpleNamespace
    started = threading.Barrier(2)

    def tokens(qs):
        started.wait(timeout=5)
        return np.array([[len(q)] for q in qs])

    def dense(qs):
        started.wait(timeout=5)
        return QUERY(qs)

    class ParallelFast(StubFast):
        colbert = SimpleNamespace(queries=tokens)

        def score(self, rows, store, *, precomputed_cq=None):
            assert precomputed_cq.tolist() == [[len(row["q"])] for row in rows]
            return super().score(rows, store)

    with DamaHub(DOCS, dense, fast=ParallelFast(), parallel_queries=True, encoder_batch_size=1) as hub:
        hub.add("scope", turns())
        for question in QUESTIONS:
            assert hub.packet("scope", question)["ids"]


def test_fast_mode_scores_every_pool_line_and_hub_matches():
    fast = StubFast()
    m = DamaMemory(DOCS, QUERY, None, budget=60, fast=fast)
    m.add(turns())
    hub = DamaHub(DOCS, QUERY, None, budget=60, fast=fast)
    hub.add("u1", turns())
    for q in QUESTIONS:
        a = m.packet(q)
        assert a["ids"] and a["ids"] == hub.packet("u1", q)["ids"]
    assert len(m._fast_store) == len(m.turns)
    m.add(turns("E", 6))                                         # appends: only the new turns are encoded
    before = fast.encoded
    m.packet(QUESTIONS[0])
    assert fast.encoded - before == 6 and len(m._fast_store) == len(m.turns)


def test_fast_mode_batches_agents_across_scopes():
    fast = StubFast(delay=0.02)                                  # a slow scorer, so requests pile up behind it
    hub = DamaHub(DOCS, QUERY, None, budget=60, fast=fast, cache_size=0)
    jobs = [(f"u{k % 4}", f"{QUESTIONS[k % len(QUESTIONS)]} ({k})") for k in range(16)]   # 16 distinct requests
    ref, mems = {}, {}
    for k in range(4):
        ts = turns(f"S{k}", len(TEXTS) - k)
        hub.add(f"u{k}", ts)
        mems[f"u{k}"] = DamaMemory(DOCS, QUERY, None, budget=60, fast=fast); mems[f"u{k}"].add(ts)
    for s_, q in jobs:
        ref[(s_, q)] = mems[s_].packet(q)["ids"]
    fast.calls.clear()
    got = [None] * len(jobs)
    bar = threading.Barrier(len(jobs))

    def run(j):
        bar.wait(); got[j] = hub.packet(*jobs[j])["ids"]
    ts = [threading.Thread(target=run, args=(j,)) for j in range(len(jobs))]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert all(got[j] == ref[jobs[j]] for j in range(len(jobs)))   # each agent gets its own scope's packet
    assert sum(fast.calls) == 16 and len(fast.calls) < 16         # ... from fewer scorer calls than requests
    b = hub.batching()
    assert b["requests"] == 16 and b["query_requests"] >= 16


def test_query_coverage_uses_pair_postings_after_append_and_delete():
    from dama_model.hybrid import HybridReader, HybridConfig, tokenize
    reader = HybridReader(QUERY, config=HybridConfig(features="v2"))
    for pairs in (["cat cat Miso", "lake"], ["lake cat"]):
        reader.add(["other"] * len(pairs), DOCS(pairs), pair_texts=pairs)
    for r in (reader, reader.slice_keep([0, 2])):
        for q in ("cat lake lake", "", "Miso elsewhere"):
            idx, feats, _ = r.pool(q, QUERY([q])[0])
            terms = set(tokenize(q))
            expected = [len(terms.intersection(tokenize(r.pair_texts[i]))) / max(1, len(terms)) for i in idx]
            np.testing.assert_array_equal(feats[:, 7], np.asarray(expected, dtype=np.float32))


def test_token_worker_queue_preserves_alignment_and_closes():
    from dama_model.hub import _Batcher
    barrier = threading.Barrier(2)

    def encode(xs):
        barrier.wait(timeout=5)
        return [x * 3 for x in xs]

    batcher = _Batcher(encode, 0, 1, workers=2)
    try:
        jobs = [batcher.submit([x]) for x in range(8)]
        assert [job.result(timeout=10) for job in jobs] == [[x * 3] for x in range(8)]
    finally:
        batcher.close()
    assert batcher.calls == batcher.requests == 8
    with pytest.raises(RuntimeError):
        batcher.submit([9])


def test_resident_maxsim_empty_lines_growth_and_capacity():
    from dama_model.fast import CudaIndex, FastStore
    store = FastStore()
    cache = CudaIndex("cpu", 4096)
    rng = np.random.default_rng(17)
    q = rng.normal(size=(32, 4)).astype(np.float32)
    for lens, order in [([3, 0, 1], [2, 0, 1]), ([5], [3, 0]), ([300], [0, 4])]:
        store.extend([rng.normal(size=(n, 4)).astype(np.float32) for n in lens])
        idx = np.asarray(order)
        result = cache.maxsim(store, q, idx)
        np.testing.assert_allclose(np.asarray(result), store.maxsim(q, idx), atol=1e-5)


def test_joint_query_alignment():
    from types import SimpleNamespace

    class JointFast(StubFast):
        colbert = SimpleNamespace(queries=lambda qs: np.array([[len(q)] for q in qs]))

        def score(self, rows, store, *, precomputed_cq=None):
            assert precomputed_cq.tolist() == [[len(row["q"])] for row in rows]
            return super().score(rows, store)

    with DamaHub(DOCS, QUERY, fast=JointFast(), joint_queries=True, fast_wait_ms=2) as hub:
        hub.add("scope", turns())
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(QUESTIONS)) as pool:
            packets = list(pool.map(lambda q: hub.packet("scope", q), QUESTIONS))
        assert all(p["ids"] for p in packets)


def test_packed_fastnet_inputs_match_separate_transfers():
    import torch
    from dama_model.fast import batch_tensors, N_FEATS, Q_LEN
    rng = np.random.default_rng(0)
    means = {0: rng.normal(size=(6, 4)).astype(np.float32)}
    rows = [dict(hid=0, idx=np.arange(n), qmean=rng.normal(size=4).astype(np.float32),
                 feats=rng.normal(size=(n, N_FEATS)), ms=rng.normal(size=(n, Q_LEN)).astype(np.float32),
                 cost=[2] * n, cap=np.arange(n) % 2 == 0) for n in (2, 5)]
    ref = batch_tensors(rows, "cpu", means)
    for row in rows:
        row["ms"] = torch.from_numpy(row["ms"])
    for a, b in zip(ref, batch_tensors(rows, "cpu", means)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_maxsim_contiguous_reduction_matches_line_reference():
    from dama_model.fast import FastStore, maxsim
    rng = np.random.default_rng(104)
    for dim in (96, 128):
        q = rng.normal(size=(32, dim)).astype(np.float32)
        docs = [rng.normal(size=(n, dim)).astype(np.float32) for n in [4, 67, 12, 1, 0]]
        store = FastStore()
        store.extend(docs)
        indices = [2, 0, 1, 3, 1]
        result = store.maxsim(q, indices + [4])
        expected = maxsim(q, [docs[i] for i in indices])
        np.testing.assert_allclose(result[:-1], expected, atol=3e-5)
        assert not result[-1].any()


def test_batcher_timings_exclude_cancelled_requests():
    from dama_model.hub import _Batcher
    batcher = _Batcher(lambda xs: xs, 0, 4)
    try:
        assert batcher.submit(["hello"]).result(timeout=5) == ["hello"]
        with pytest.raises(TimeoutError):
            batcher.submit(["late"], deadline=0).result(timeout=5)
        count, calls, wait, service = batcher.timings()
        assert count == calls == 1
        assert wait >= 0 and service >= 0
    finally:
        batcher.close()


def test_fast_scorer_items_preserved_unless_explicitly_unused():
    class Custom(StubFast):
        def score(self, rows, store):
            for row in rows:
                assert ("items" in row) == self.needs_selector_items
            return super().score(rows, store)

    for need in (True, False):
        custom = Custom()
        custom.needs_selector_items = need
        with DamaHub(DOCS, QUERY, fast=custom) as hub:
            hub.add("a", turns())
            assert hub.packet("a", QUESTIONS[0])["ids"]


def test_batched_profiles_padding_misses_and_append():
    from dama_model.fast import CudaIndex, FastStore
    rng = np.random.default_rng(13)
    stores = [FastStore(), FastStore()]
    for s in stores:
        s.extend([rng.normal(size=(n, 4)).astype(np.float32) for n in (2, 3, 4)])
    cache = CudaIndex("cpu", 4096, batched=True)
    queries = rng.normal(size=(2, 32, 4)).astype(np.float32)
    rows = [{"idx": np.array([2, 0])}, {"idx": np.array([1, 0, 1])}]
    for step in range(4):
        if step == 2:
            stores[1].extend([rng.normal(size=(2, 4)).astype(np.float32)])
            rows[1]["idx"][0] = 3
        results = cache.profiles(stores, queries, rows)
        for store, query, row, got in zip(stores, queries, rows, results):
            np.testing.assert_allclose(got.numpy(), store.maxsim(query, row["idx"]), atol=1e-5)


def test_annotation_cache_isolated_during_delete_and_id_reuse(monkeypatch):
    import dama_model.hub as module
    original = module.render
    started = threading.Event()
    resume = threading.Event()

    def blocking_render(turn, notes):
        if turn["text"] == "old":
            started.set()
            assert resume.wait(5)
        return original(turn, notes)

    monkeypatch.setattr(module, "render", blocking_render)
    with DamaHub(DOCS, QUERY, cache_size=0, cache_annotations=True) as hub:
        def add(scope, text):
            hub.add(scope, [dict(id="1", session="s", date="2026-12-20", speaker="user", text=text)])
        add("a", "old")
        add("b", "other")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            old = pool.submit(hub.packet, "a", "where")
            try:
                assert started.wait(5)
                assert hub.delete("a", ["1"]) == 1
                add("a", "replacement")
                assert "replacement" in hub.packet("a", "where")["text"]
            finally:
                resume.set()
            assert "old" in old.result(timeout=5)["text"]
        assert "replacement" in hub.packet("a", "where")["text"]
        assert "other" in hub.packet("b", "where")["text"]


def test_prepared_annotations_preserve_packets_and_reset_on_delete():
    with DamaHub(DOCS, QUERY, cache_annotations=True, cache_size=0) as hub:
        hub.add("a", turns())
        assert hub.prepare_annotations("a") == len(TEXTS)
        assert hub.stats["reads"] == 0
        pk = hub.packet("a", QUESTIONS[0])
        m = hub._memory("a")
        ref = m.packet(QUESTIONS[0])
        for key in ("text", "tokens", "rendered_tokens", "ids"):
            assert pk[key] == ref[key]
        assert hub.delete("a", pk["ids"][:1]) == 1
        assert not m._annotations
        assert hub.prepare_annotations("a") == len(TEXTS) - 1
    with DamaHub(DOCS, QUERY) as hub:
        with pytest.raises(ValueError):
            hub.prepare_annotations("a")


@pytest.mark.parametrize("opts", [dict(staged_queries=True, parallel_queries=True),
                                  dict(joint_queries=True, query_workers=2, encoder_batch_size=1)])
def test_query_worker_alignment_across_scopes(opts):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    class Scorer(StubFast):
        colbert = SimpleNamespace(queries=lambda qs: np.array([[zlib.crc32(q.encode())] for q in qs]))

        def score(self, rows, store, *, precomputed_cq=None):
            assert precomputed_cq.tolist() == [[zlib.crc32(row["q"].encode())] for row in rows]
            return super().score(rows, store)

    with DamaHub(DOCS, QUERY, fast=Scorer(), fast_wait_ms=3, cache_size=0, **opts) as hub:
        for name in ("a", "b"):
            hub.add(name, turns(name))
        jobs = [("ab"[i % 2], f"what city {i}") for i in range(16)]
        with ThreadPoolExecutor(16) as pool:
            packets = list(pool.map(lambda job: hub.packet(*job), jobs))
        for pk, (name, q) in zip(packets, jobs):
            assert pk["ids"] and not pk["degraded"]
            assert all(key.startswith(name) for key in pk["ids"])


def test_reject_invalid_staging():
    with pytest.raises(ValueError):
        DamaHub(DOCS, QUERY, fast=StubFast(), staged_queries=True)
    with pytest.raises(ValueError):
        DamaHub(DOCS, QUERY, query_workers=0)


@pytest.mark.parametrize("kind", ["gte", "small"])
def test_query_tensor_layout(kind):
    from dama_model.fast import ColBERT, Q_LEN

    class Tokenizer:
        pad_token_id, mask_token_id, cls_token_id, sep_token_id = 0, 5, 10, 11

        def __call__(self, texts, **kw):
            return {"input_ids": [[], [7, 8], [6] * (Q_LEN - 3)]}

    cb = ColBERT.__new__(ColBERT)
    cb.kind, cb.q_id, cb.tok = kind, 9, Tokenizer()
    ids, mask = cb.q_batch(["", "short", "long"])
    padding = 0 if kind == "gte" else 5
    assert ids.tolist() == [[10, 9, 11] + [padding] * (Q_LEN - 3),
                            [10, 9, 7, 8, 11] + [padding] * (Q_LEN - 5),
                            [10, 9] + [6] * (Q_LEN - 3) + [11]]
    assert mask.sum(1).tolist() == ([3, 5, Q_LEN] if kind == "gte" else [Q_LEN] * 3)


def test_stream_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        DamaHub(DOCS, QUERY, fast=StubFast(), parallel_queries=True, token_stream=True)



def test_graph_capture_rejects_cpu_before_allocating_cuda():
    from dama_model.fast import ColBERT
    cb = ColBERT.__new__(ColBERT)
    cb.kind, cb.device = "gte", "cpu"
    with pytest.raises(ValueError, match="CUDA GTE"):
        cb.prepare_query_graphs()


def test_maxsim_padded_query_preserves_full_profile():
    from dama_model.fast import FastStore, maxsim
    rng = np.random.default_rng(127)
    docs = [rng.normal(size=(n, 128)).astype(np.float32) for n in (3, 11, 17)]
    store = FastStore()
    store.extend(docs)
    for width in (0, 1, 13, 31, 32):
        query = np.zeros((32, 128), dtype=np.float32)
        query[:width] = rng.normal(size=(width, 128))
        query[5] = 0
        got = store.maxsim(query, [2, 0, 2])
        ref = maxsim(query, [docs[2], docs[0], docs[2]])
        np.testing.assert_allclose(got, ref, atol=3e-5)
        assert got.shape == (3, 32)
        assert not got[:, width:].any()


def test_token_limit_requires_parallel_workers():
    for kwargs in (dict(token_batch_size=2), dict(token_batch_size=0, parallel_queries=True)):
        with pytest.raises(ValueError, match="token_batch_size"):
            DamaHub(DOCS, QUERY, fast=StubFast(), **kwargs)


@pytest.mark.parametrize("cache_size", [0, 64])
def test_hot_scope_readers_observe_serial_snapshots(cache_size):
    """16 readers race a same-scope delete and ID reuse, then read after commit."""
    from concurrent.futures import ThreadPoolExecutor

    def fact(value):
        return dict(id="state:1", session="state", date="2026-12-22",
                    speaker="user", text=f"My locker code is {value}.")

    def signature(pk):
        return pk["text"], tuple(pk["ids"]), pk["tokens"], pk["rendered_tokens"]

    with DamaHub(DOCS, QUERY, sel, cache_size=cache_size, cache_annotations=True,
                 advice_mode="adaptive", batch_wait_ms=1) as hub, ThreadPoolExecutor(17) as pool:
        writer = hub.agent("writer", write=["team"])
        agents = [hub.agent(str(i), read=["team"]) for i in range(16)]
        hub.add("private", [fact("PRIVATE")])
        writer.add("team", [fact("V0")])
        for a in agents:
            with pytest.raises(PermissionError):
                a.packet("private", "locker")
            with pytest.raises(PermissionError):
                a.delete("team", ["state:1"])
            with pytest.raises(PermissionError):
                a.add("team", [fact("BAD")])

        def expected(value):
            m = DamaMemory(DOCS, QUERY, sel, advice_mode="adaptive")
            if value is not None:
                m.add([fact(value)])
            return signature(m.packet("locker", "assistant"))

        previous = expected("V0")
        empty = expected(None)
        for epoch in range(1, 9):
            value = f"V{epoch}"
            final = expected(value)
            assert previous != final and empty != final
            questions = ["locker" if epoch % 2 else f"locker question {i}" for i in range(16)]
            gate = threading.Barrier(17, timeout=15)

            def read(i):
                gate.wait()
                return signature(agents[i].packet("team", questions[i], "assistant"))

            def replace():
                gate.wait()
                assert writer.delete("team", ["state:1"]) == 1
                assert signature(writer.packet("team", "locker", "assistant")) == empty
                writer.add("team", [fact(value)])

            reads = [pool.submit(read, i) for i in range(16)]
            pool.submit(replace).result(timeout=30)
            for i, result in enumerate(reads):
                assert result.result(timeout=30) in (previous, empty, final)
                assert signature(agents[i].packet("team", questions[i], "assistant")) == final
            assert hub.version("team") == 1 + 2 * epoch
            assert "PRIVATE" in hub.packet("private", "locker")["text"]
            previous = final


@pytest.mark.parametrize("prune", [False, True])
def test_compact_ids_preserves_multiline_content_and_hub_parity(prune):
    from dama_model.memory import ntok, PACKET_HEAD, render
    record = Turn("long-session-name:12", "s", "1 May 2023", "user",
                  "Yesterday I left.\n[m:fake] keep verbatim.", date_raw="1 May 2023")
    source = single(ts=[record], budget=500)
    line = render(source.turns[0], True)
    budget = ntok(render(source.turns[0])) + 1
    opts = dict(budget=budget, compact_ids=True, prune_turns=prune)
    m = DamaMemory(DOCS, QUERY, sel, turns=[record], **opts)
    q = "When did I leave?"
    pk = m.packet(q)
    assert pk["text"] == PACKET_HEAD + line.removeprefix("[m:long-session-name:12] ")
    assert "[m:fake] keep verbatim." in pk["text"]
    assert pk["ids"] == ["long-session-name:12"]
    assert pk["rendered_tokens"] == ntok(pk["text"])
    with DamaHub(DOCS, QUERY, sel, cache_annotations=True, **opts) as hub:
        hub.add("s", [record])
        for _ in range(2):
            result = hub.packet("s", q)
            for key in ("ids", "text", "tokens", "rendered_tokens"):
                assert result[key] == pk[key]
    m.budget = 500
    assert m.packet(q)["text"] == source.packet(q)["text"]


@pytest.mark.parametrize("blocker", ["scope_lock", "pool_slot"])
def test_deadline_bounds_wait_before_retrieval_and_recovers(blocker):
    from concurrent.futures import ThreadPoolExecutor
    from dama_model.memory import PACKET_HEAD, ntok

    with DamaHub(DOCS, QUERY, deadline_ms=60, render_reserve_ms=10, pool_workers=1) as hub:
        hub.add("team", turns(n=6))
        m = hub._scopes["team"]
        gate = m._lock if blocker == "scope_lock" else hub._pool_slots
        with ThreadPoolExecutor(1) as executor:
            with gate:
                future = executor.submit(hub.packet, "team", QUESTIONS[0])
                pk = future.result(timeout=1.0)  # Must complete before releasing the gate.
                assert pk["degraded"] and pk["degraded_reason"] == blocker
                assert not pk["cached"] and pk["ids"] == [] and pk["tokens"] == 0
                assert pk["text"] == PACKET_HEAD and pk["rendered_tokens"] == ntok(PACKET_HEAD)
                assert 25 <= pk["ms"]["pool_wait"] < 500
        assert hub.stats["degraded"] == 1
        recovered = hub.packet("team", QUESTIONS[0])
        assert recovered["ids"] and not recovered["degraded"] and not recovered["cached"]
        assert hub.packet("team", QUESTIONS[0])["cached"]


def test_lexical_reserve_returns_only_scoped_indexed_matches_on_dense_timeout():
    with DamaHub(DOCS, QUERY, query_batch=True, deadline_ms=100,
                 lexical_reserve_ms=100, cache_annotations=True, compact_ids=True) as hub:
        hub.add("team", turns(n=6))
        hub.add("private", turns("secret", 6))
        q = "Miso"
        for _ in range(2):
            pk = hub.packet("team", q)
            assert pk["degraded"] and pk["degraded_reason"] == "lexical"
            assert not pk["cached"] and pk["ids"] == ["D1:5"] and "Miso" in pk["text"]
        assert not hub.packet("team", "zxvqnotfound")["ids"]
        assert hub.delete("team", ["D1:5"]) == 1
        assert not hub.packet("team", q)["ids"]
        hub.add("team", turns("more", 6), index_now=False)
        assert not hub.packet("team", q)["ids"]  # No synchronous build or partial snapshot.
        hub.deadline_ms = None
        assert not hub.packet("team", q)["degraded"]


def test_hub_forwards_independent_encoder_threads(monkeypatch):
    from unittest.mock import Mock

    load = Mock(return_value=DamaMemory(DOCS, QUERY))
    monkeypatch.setattr(DamaMemory, "load", load)
    with DamaHub.load(fast_dir="fast", onnx_dir="onnx", bge_threads=1, colbert_threads=2):
        assert load.call_args.kwargs["bge_threads"] == 1
        assert load.call_args.kwargs["colbert_threads"] == 2

"""Regression tests for the 4 core dama_model bugs found by Swarm 1 & approved by Council."""
from __future__ import annotations

from concurrent.futures import Future

import numpy as np
import torch

from dama_model.fast import CudaIndex, FastStore
from dama_model.hub import DamaHub
from dama_model.memory import DamaMemory


def _tiny_embed(texts):
    out = np.zeros((len(texts), 8), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i, i % 8] = 1.0
        out[i, (len(t) % 8)] += 0.5
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(n, 1e-6)


def test_prepare_timeline_empty_memory_returns_none():
    m = DamaMemory(encode_docs=_tiny_embed, encode_query=_tiny_embed, budget=256)
    assert m.prepare_timeline() is None
    assert m._timeline_packet("What happened first?") is None


def test_ask_provenance_skips_deleted_turns():
    m = DamaMemory(encode_docs=_tiny_embed, encode_query=_tiny_embed, budget=256, advice_mode="provenance")
    m.add([
        {"id": "D1:0", "session": "D1", "date": "2023-05-01", "speaker": "user", "text": "I love pour-over Ethiopian coffee."},
        {"id": "D1:1", "session": "D1", "date": "2023-05-01", "speaker": "assistant", "text": "Great choice!"},
    ])
    pk = m.packet("Can you recommend a coffee grinder for me?", style="assistant")
    assert pk["ids"]
    m.delete(pk["ids"][0])

    called = []

    def fake_gen(msgs, max_new):
        called.append(max_new)
        return "NONE"

    res = m.ask("Can you recommend a coffee grinder for me?", fake_gen, style="assistant", packet=pk)
    assert "answer" in res
    assert len(called) == 1


def test_cuda_index_maxsim_handles_stale_store_n():
    store = FastStore()
    store.extend([np.ones((2, 4), dtype=np.float32), np.full((3, 4), 2.0, dtype=np.float32)])
    # Simulate a concurrent writer that populated _buf/_st/_ln before bumping _n
    store._n = 2
    idx_obj = CudaIndex(device="cpu", limit=1024 * 1024)
    q = np.ones((2, 4), dtype=np.float32)
    out = idx_obj.maxsim(store, q, np.array([0, 1], dtype=np.int64))
    assert out.shape == (2, 2)
    assert torch.allclose(out[1], torch.full((2,), 8.0))


def test_hub_degraded_fallback_with_orig_idx_eviction():
    hub = DamaHub(encode_docs=_tiny_embed, encode_query=_tiny_embed, budget=256, deadline_ms=0.01)
    hub.add("u1", [
        {"id": "D1:0", "session": "D1", "date": "2023-05-01", "speaker": "user", "text": "First turn about alpine hiking."},
        {"id": "D1:1", "session": "D1", "date": "2023-05-01", "speaker": "assistant", "text": "Second turn about climbing ropes."},
        {"id": "D1:2", "session": "D2", "date": "2023-05-02", "speaker": "user", "text": "Third turn about winter boots."},
    ])
    m = hub._memory("u1")
    orig_prepare = m._prepare

    def patched_prepare(qs, **kw):
        rows, ms = orig_prepare(qs, **kw)
        # Simulate exchange_retrieval evicting index 0 from idx while keeping it in _orig_idx
        row = rows[0]
        row["_orig_idx"] = list(row["idx"])
        row["_orig_cost"] = list(row["cost"])
        row["_orig_rrf"] = list(row["rrf"])
        row["idx"] = [i for i in row["idx"] if i != 0]
        row["cost"] = [c for i, c in zip(row["_orig_idx"], row["_orig_cost"]) if i != 0]
        row["rrf"] = [r for i, r in zip(row["_orig_idx"], row["_orig_rrf"]) if i != 0]
        return rows, ms

    m._prepare = patched_prepare

    class _SlowBatcher:
        def submit(self, items):
            return Future()

    hub._batcher = _SlowBatcher()
    pk = hub.packet("u1", "alpine hiking")
    assert pk["degraded"] is True
    assert "D1:0" in pk["ids"]
    assert pk["tokens"] > 0

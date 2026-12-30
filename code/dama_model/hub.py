"""DamaHub: one shared DAMA memory for many agents (pillar 4 of docs/4-pillars-of-dama.md).

    hub = DamaHub.load(selector_dir)              # or DamaHub(encode_docs, encode_query, selector)
    a = hub.agent("planner", read=["user:7", "team:x"], write=["user:7"])
    a.add("user:7", turns)                        # written once ...
    b = hub.agent("coder", read=["user:7"])
    b.packet("user:7", "Which hotel did I book?") # ... read by every agent allowed to read the scope

What it adds to DamaMemory (one memory space behind one lock):
- **Scopes.** A scope (a user, a team, a project) is one DamaMemory. An agent reads and writes only the scopes it was
  granted; anything else raises PermissionError. Scopes never share turns, indexes or cached packets.
- **Concurrent reads.** The fast part of a read (index check, query embedding, pool, read cap: about 20 ms) runs under the
  scope's lock; the selector runs outside it, so agents reading one scope do not queue behind each other's selector.
- **Cross-agent batching.** Selector calls from all agents wait up to `batch_wait_ms` and run as one batch (one GPU call),
  up to `max_batch` requests. Each request gets exactly the scores it would get alone (the selector scores windows
  independently; batching changes padding only).
  With DAMA-fast (`fast=`), two stages are batched across agents and scopes: the question embedding (outside the scope
  lock) and the fast scorer (ColBERT query + FastNet). Their default wait is 0 (continuous batching: a worker takes
  whatever is queued; requests pile up while it is busy). Padding changes scores only at float-noise level.
- **Packet cache.** Keyed by (generation, scope, version, question, style): identical concurrent questions are scored once. A write
  or delete bumps the scope's version, so a stale packet is never served.
- **Writes off the read path.** `add(..., index_now=True)` builds the new turns' index right after the write, so the next
  read does not pay for it.
- **Delete.** `delete(scope, ids)` removes turns for good: the scope is rebuilt from the remaining turns and the next
  read cannot return them.
- **Fail-open.** With `deadline_ms`, a read whose selector result is late returns the pool-order packet, marked
  `degraded`, instead of waiting (pillar 1).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp
from zipfile import BadZipFile

import numpy as np

from dama_model.advice import ADVICE_RULE, advice_request, recover_user_turn
from dama_model.hybrid import HybridConfig, HybridReader, _top
from dama_model.memory import (
    EMBED_ID, POOL, READER_MAX_NEW, READER_RULES, DamaMemory, _empty_read, _fast_score_options, ntok, pair_text, parse_answer,
    PACKET_HEAD, compact_packet_ids, prev_index, render, render_packet_lines,
)
from dama_model.provenance import (
    NO_PREFERENCE, PLAN_TOKENS, contextual_recommendation_messages, grounded_source,
    plan_messages, recommendation_messages,
)


class _Batcher:
    """Collects requests from many threads and runs them together on one worker thread.
    fn(items) -> one result per item; submit(items) -> a Future of the results for those items."""
    def __init__(self, fn, wait_ms: float, max_batch: int, name: str = "dama-hub-batcher", *, max_queue: int = 1024, workers: int = 1):
        self.fn, self.wait, self.max_batch = fn, wait_ms / 1000.0, max_batch
        self._q: deque[tuple[list, Future, float | None]] = deque()
        self._cv = threading.Condition()
        self._closed, self._max_queue = False, max_queue
        self.calls = self.requests = 0
        self.queue_seconds = self.service_seconds = 0.0
        self._threads = [threading.Thread(target=self._run, name=name, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    def submit(self, items, *, deadline: float | None = None) -> Future:
        f = Future()
        with self._cv:
            if self._closed:
                raise RuntimeError("Batcher is closed")
            if len(self._q) >= self._max_queue:
                raise FutureTimeout("Batcher queue is full")
            f.enqueued_at = time.perf_counter()
            self._q.append((items, f, deadline))
            self._cv.notify()
        return f

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if threading.current_thread() not in self._threads:
            for thread in self._threads:
                thread.join()

    def timings(self):
        """Cumulative request counts and request-weighted seconds on successful calls."""
        with self._cv:
            return self.requests, self.calls, self.queue_seconds, self.service_seconds

    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._closed:
                    self._cv.wait()
                if not self._q:
                    return
                end = time.perf_counter() + self.wait
                while not self._closed and sum(len(i) for i, _, _ in self._q) < self.max_batch:
                    due = min((d for _, _, d in self._q if d is not None), default=end)
                    left = min(end, due) - time.perf_counter()
                    if left <= 0:
                        break
                    self._cv.wait(left)
                queued, n = [], 0
                while self._q and (not queued or n + len(self._q[0][0]) <= self.max_batch):
                    items, f, deadline = self._q.popleft()
                    queued.append((items, f, deadline))
                    n += len(items)
            take = []
            for items, f, deadline in queued:
                if not f.set_running_or_notify_cancel():
                    continue
                if deadline is not None and time.perf_counter() >= deadline:
                    f.set_exception(FutureTimeout("Deadline expired in batcher queue"))
                else:
                    take.append((items, f))
            if not take:
                continue
            flat = [x for items, _ in take for x in items]
            try:
                started = time.perf_counter()
                out = list(self.fn(flat))
                finished = time.perf_counter()
                if len(out) != len(flat):
                    raise ValueError(f"Batcher returned {len(out)} results for {len(flat)} items")
            except BaseException as e:
                for _, f in take:
                    f.set_exception(e)
                continue
            with self._cv:
                self.queue_seconds += sum(started - f.enqueued_at for _, f in take)
                self.service_seconds += (finished - started) * len(take)
                self.calls += 1
                self.requests += len(take)
            k = 0
            for items, f in take:
                f.set_result(out[k:k + len(items)])
                k += len(items)


class _Packet(dict):
    """Packet with the provenance data from its read snapshot."""

    def __init__(self, data, *, advice_mode, source_turns=()):
        super().__init__(data)
        self.advice_mode, self.source_turns = advice_mode, source_turns


def _clone_packet(pk, *, cached, ms_total):
    cloned = deepcopy(pk)
    cloned.update(cached=cached, ms_total=ms_total)
    return cloned


def _turn_ids_sha(turns):
    return hashlib.sha256(json.dumps([t["dia"] for t in turns], ensure_ascii=False).encode()).hexdigest()


def _paired_scores(probs, wins, count):
    if len(probs) != count or len(wins) != count:
        raise ValueError(f"Selector returned {len(probs)} scores and {len(wins)} windows for {count} items")
    return list(zip(probs, wins))


def _await_batch(batcher, items, deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise FutureTimeout("Deadline expired before batch submission")
    return _await_result(batcher.submit(items, deadline=deadline), deadline)


def _await_result(fut, deadline):
    try:
        remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
        return fut.result(timeout=remaining)
    except FutureTimeout:
        fut.cancel()
        raise


@contextmanager
def _pool_access(scope_lock, slots, deadline):
    """Share one wait budget across both locks. Never suppress errors from retrieval."""
    with ExitStack() as held:
        for name, lock in (("scope_lock", scope_lock), ("pool_slot", slots)):
            if lock is None:
                continue
            if deadline is None:
                held.enter_context(lock)
            elif lock.acquire(timeout=max(0.0, deadline - time.perf_counter())):
                held.callback(lock.release)
            else:
                yield name
                return
        yield None


def _lexical_pool(m, question):
    """Read an already-indexed snapshot while the scope is locked. Never build on timeout."""
    if not m._turns or m._needs_build():
        return None
    reader = m._reader
    hits = _top(reader.sparse.bm25(question), reader.cfg.bm25_k, positive=True)
    if not len(hits):
        return None
    order = np.argsort(hits)
    idx = hits[order]
    return {"q": question, "idx": idx, "rrf": 1.0 / (reader.cfg.rrf_k + order + 1),
            "cap": np.zeros(len(idx), dtype=bool), "cost": [int(reader.ntok[i]) for i in idx]}


class DamaHub:
    def __init__(self, encode_docs, encode_query, selector=None, *, batch_wait_ms: float = 5.0, max_batch: int = 32,
                 deadline_ms: float | None = None, cache_size: int = 4096, fast_wait_ms: float = 0.0,
                 query_batch: bool | None = None, encoder_batch_size: int | None = None,
                 token_batch_size: int | None = None, joint_queries: bool = False, query_workers: int = 1, staged_queries: bool = False,
                 token_workers: int = 1, pool_workers: int | None = None, gpu_index_mb: int = 0,
                 token_stream: bool = False, batch_maxsim: bool = False, cache_annotations: bool = False,
                 lexical_reserve_ms: float = 0, **memory_kw):
        """query_batch: embed many agents' questions in one call (default: on with DAMA-fast, off with the selector,
        whose packets are kept bit-identical to a single DamaMemory).
        parallel_queries overlaps dense and token encoding for separate encoders. encoder_batch_size
        bounds the query encoders independently of the FastNet batch size.
        token_batch_size overrides only a separate token worker's limit. With dynamic
        INT8, sizes above one require independent quantization for each question.
        joint_queries runs both encoders on one batch worker for a shared GPU.
        query_workers allows multiple workers on thread-safe dense or joint encoders.
        staged_queries submits a complete dense batch to the token encoder after dense
        inference, overlapping token inference with CPU retrieval.
        token_workers runs independent calls on a thread-safe token encoder. pool_workers
        limits concurrent CPU retrieval. gpu_index_mb enables a bounded CUDA MaxSim cache.
        token_stream uses a dedicated CUDA stream for the token encoder, which
        returns host arrays before its future is resolved.
        batch_maxsim groups resident token scoring across scopes. cache_annotations
        retains one rendered line per accessed turn until deletion or scope replacement."""
        if not np.isfinite(lexical_reserve_ms) or lexical_reserve_ms < 0:
            raise ValueError("lexical_reserve_ms must be finite and nonnegative")
        self.lexical_reserve_ms = lexical_reserve_ms
        if staged_queries and (joint_queries or query_batch is False or not memory_kw.get("parallel_queries")
                               or memory_kw.get("unified_dense") or selector is not None or memory_kw.get("fast") is None
                               or not _fast_score_options(memory_kw["fast"].score)[1]):
            raise ValueError("staged_queries requires separate parallel batchable query encoders")
        if token_stream:
            import torch
            fast = memory_kw.get("fast")
            if (not str(getattr(fast, "device", "")).startswith("cuda") or selector is not None
                    or not memory_kw.get("parallel_queries") or memory_kw.get("unified_dense")
                    or not _fast_score_options(fast.score)[1] or token_workers != 1):
                raise ValueError("token_stream requires one separate CUDA token worker")
            stream = torch.cuda.Stream(device=fast.device)
            stream.wait_stream(torch.cuda.current_stream(fast.device))

            def streamed_tokens(qs):
                with torch.cuda.stream(stream):
                    return fast.colbert.queries(qs)
        self._staged = staged_queries
        if query_workers < 1 or token_workers < 1 or (pool_workers is not None and pool_workers < 1) or gpu_index_mb < 0:
            raise ValueError("Invalid worker count or GPU cache size")
        self._pool_slots = threading.BoundedSemaphore(pool_workers) if pool_workers else None
        self.cache_annotations = cache_annotations
        self._gpu_index = None
        if batch_maxsim and not gpu_index_mb:
            raise ValueError("batch_maxsim requires gpu_index_mb")
        if gpu_index_mb:
            from dama_model.fast import CudaIndex, FastSelector
            scorer = memory_kw.get("fast")
            if selector is not None or not isinstance(scorer, FastSelector) or not str(scorer.device).startswith("cuda"):
                raise ValueError("gpu_index_mb requires a CUDA FastSelector")
            self._gpu_index = CudaIndex(scorer.device, gpu_index_mb * 1024**2, batched=batch_maxsim)
        self.encode_docs, self.encode_query = encode_docs, encode_query
        self.deadline_ms, self.memory_kw = deadline_ms, memory_kw
        fast = memory_kw.get("fast")
        encoder_batch_size = max_batch if encoder_batch_size is None else encoder_batch_size
        if encoder_batch_size < 1:
            raise ValueError("encoder_batch_size must be positive")
        if token_batch_size is not None and (token_batch_size < 1 or not memory_kw.get("parallel_queries")
                or staged_queries or memory_kw.get("unified_dense") or selector is not None or fast is None
                or not _fast_score_options(fast.score)[1]):
            raise ValueError("token_batch_size requires a positive size and a separate parallel token worker")
        self._token_batch = None
        self._unified_query = None
        self._batcher = self._fast = self._qbatch = None
        if selector is not None:
            def _select_batch(xs):
                probs, wins = selector(xs)
                return _paired_scores(probs, wins, len(xs))

            self._batcher = _Batcher(_select_batch, batch_wait_ms, max_batch)
        elif fast is not None:
            self._unified_query = (getattr(getattr(fast, "colbert", None), "query_with_dense", None)
                                   if memory_kw.get("unified_dense") else None)
            with_window, precomputed = _fast_score_options(fast.score)
            if joint_queries:
                if not precomputed or memory_kw.get("parallel_queries") or memory_kw.get("unified_dense") or query_batch is False:
                    raise ValueError("joint_queries requires separate batchable encoders on one worker")
                self._unified_query = lambda qs: (fast.colbert.queries(qs), encode_query(qs))
            if (memory_kw.get("parallel_queries") and precomputed and not memory_kw.get("unified_dense")):
                self._token_batch = _Batcher(streamed_tokens if token_stream else fast.colbert.queries,
                                             0 if staged_queries else fast_wait_ms, token_batch_size or encoder_batch_size,
                                             "dama-hub-colbert", workers=token_workers)

            def _fast_batch(xs):
                rs, sts = [r for r, _ in xs], [st for _, st in xs]
                kwargs = {"with_window": True} if with_window else {}
                if precomputed and all("_cq" in r for r in rs):
                    kwargs["precomputed_cq"] = np.stack([r["_cq"] for r in rs])
                if self._gpu_index is not None:
                    kwargs["gpu_index"] = self._gpu_index
                res = fast.score(rs, sts, **kwargs)
                probs, wins = res if isinstance(res, tuple) else (res, [None] * len(xs))
                return _paired_scores(probs, wins, len(xs))

            self._fast = _Batcher(_fast_batch, fast_wait_ms, max_batch, "dama-hub-fast")
        if query_batch if query_batch is not None else fast is not None and selector is None:
            def _query_batch(qs):
                if staged_queries:
                    dense = list(encode_query(qs))
                    job = self._token_batch.submit(qs)
                    return [(v, job, i) for i, v in enumerate(dense)]
                if self._unified_query is None:
                    return list(encode_query(qs))
                cq, qv = self._unified_query(qs)
                if len(cq) != len(qv) or len(cq) != len(qs):
                    raise ValueError("ColBERT must return one token array and dense vector per query")
                return list(zip(qv, cq))

            self._qbatch = _Batcher(_query_batch, fast_wait_ms, encoder_batch_size, "dama-hub-query", workers=query_workers)
        self._scopes: dict[str, DamaMemory] = {}
        self._version: dict[str, int] = {}
        self._lock = threading.Lock()                  # guards the scope table, versions and cache, never a read
        self._state_lock = threading.Lock()            # serializes manifest publication and state replacement
        self._gen = 0
        self._cache: OrderedDict = OrderedDict()
        self._inflight: dict = {}
        self.cache_size = cache_size
        self.stats = {"reads": 0, "cache_hits": 0, "degraded": 0}

    @classmethod
    def load(cls, selector_dir=None, device=None, fast_dir=None, onnx_dir=None, *, unified_dense: bool | None = None,
             onnx_quant: str = "fp32", bge_threads=None, colbert_threads: int | None = None,
             colbert_spin=False, direct_bge=False, **kw):
        """fast_dir: DAMA-fast (dama_model.fast) instead of the selector; its scorer is batched across agents and scopes.
        onnx_dir: CPU query encoders in ONNX Runtime (DamaMemory.load). Dynamic INT8 scales depend
        on the input batch, so encode one question at a time for single-agent parity."""
        if fast_dir is not None and onnx_dir is not None and onnx_quant == "int8":
            kw.setdefault("encoder_batch_size", 1)
            kw.setdefault("parallel_queries", not kw.get("joint_queries", False))
        base = DamaMemory.load(selector_dir, device=device, fast_dir=fast_dir, onnx_dir=onnx_dir,
                               unified_dense=unified_dense, onnx_quant=onnx_quant,
                               bge_threads=bge_threads, colbert_threads=colbert_threads,
                               colbert_spin=colbert_spin, direct_bge=direct_bge)
        if base.fast is not None:
            kw["fast"] = base.fast
        if base.unified_dense:
            kw["unified_dense"] = True
        return cls(base.encode_docs, base.encode_query, base.selector, **kw)

    def close(self):
        for batcher in (self._qbatch, self._token_batch, self._batcher, self._fast):
            if batcher is not None:
                batcher.close()

        if self._gpu_index is not None:
            self._gpu_index.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------------ scopes and agents
    def agent(self, name: str, read=(), write=()) -> "Agent":
        return Agent(self, name, frozenset(read) | frozenset(write), frozenset(write))

    def scopes(self):
        with self._lock:
            return sorted(self._scopes)

    def version(self, scope: str) -> int:
        with self._lock:
            return self._version.get(scope, 0)

    def _memory(self, scope: str) -> DamaMemory:
        with self._lock:
            m = self._scopes.get(scope)
        if m is not None:
            return m
        m = DamaMemory(self.encode_docs, self.encode_query, None, **self.memory_kw)
        with self._lock:
            self._version.setdefault(scope, 0)
            return self._scopes.setdefault(scope, m)

    def _bump(self, scope, m):
        with self._lock:
            if self._scopes.get(scope) is not m:
                return
            self._version[scope] = self._version.get(scope, 0) + 1
            for k in [k for k in self._cache if k[1] == scope]:
                del self._cache[k]

    # ------------------------------------------------------------------ write
    def add(self, scope: str, turns, index_now: bool = True):
        m = self._memory(scope)
        with m._lock:
            m.add(turns)
            self._bump(scope, m)
            if index_now and m._turns and m._needs_build():
                m._build()

    def prepare_annotations(self, scope: str) -> int:
        """Render all immutable lines ahead of reads without using any questions."""
        if not self.cache_annotations:
            raise ValueError("prepare_annotations requires cache_annotations=True")
        return self._memory(scope).prepare_annotations()

    def delete(self, scope: str, ids) -> int:
        """Remove turns by id without re-encoding surviving turns or ColBERT line vectors."""
        with self._lock:
            m = self._scopes.get(scope)
        if m is None:
            return 0
        with m._lock:
            gone = m.delete(ids)
            if gone:
                self._bump(scope, m)
            return gone

    # ------------------------------------------------------------------ persistence
    def _index_metadata(self):
        fast = self.memory_kw.get("fast")
        unified = bool(self.memory_kw.get("unified_dense") and fast is not None)
        return {"unified_dense": unified, "embed_id": None if unified else EMBED_ID,
                "fast_fingerprint": fast.fingerprint() if hasattr(fast, "fingerprint") else None}

    def save(self, directory) -> None:
        """Publish a new manifest only after its scope files have been written."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        with self._state_lock:
            with self._lock:
                snap, gen = list(self._scopes.items()), self._gen
            gen_dir = Path(mkdtemp(prefix=f"gen_{gen}_{time.time_ns()}_", dir=root))
            try:
                entries = []
                for k, (scope, m) in enumerate(snap):
                    sd = gen_dir / f"scope_{k}"
                    sd.mkdir()
                    with m._lock:
                        with self._lock:
                            ver = self._version.get(scope, 0)
                        turns = m._turns
                        with (sd / "turns.jsonl").open("w", encoding="utf-8") as f:
                            for t in turns:
                                rec = {key: val for key, val in t.items() if key != "i"}
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        has_dense = m._reader is not None and m._reader.n == len(turns) > 0
                        has_fast = m._fast_store is not None and len(m._fast_store) == len(turns) > 0
                        dense_dim = None
                        if has_dense:
                            vecs = m._reader.vectors
                            np.save(sd / "dense.npy", vecs)
                            dense_dim = vecs.shape[1]
                        if has_fast:
                            np.savez(sd / "fast.npz", **m._fast_store.to_arrays())
                        entries.append({
                            "name": scope, "dir": str(sd.relative_to(root)), "version": ver,
                            "turn_count": len(turns), "turn_ids_sha": _turn_ids_sha(turns),
                            "session_counts": dict(m._session_counts), "has_dense": has_dense,
                            "dense_dim": dense_dim, "has_fast": has_fast,
                        })
                meta = {"schema_version": 2, "generation": gen_dir.name, **self._index_metadata(), "scopes": entries}
                tmp = gen_dir / "hub.json.tmp"
                tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(root / "hub.json")
            except Exception:
                shutil.rmtree(gen_dir, ignore_errors=True)
                raise

    @staticmethod
    def _restore_indexes(m, sd, entry):
        turns = m._turns
        if not turns or not entry.get("has_dense", True):
            return
        try:
            vecs = np.asarray(np.load(sd / "dense.npy", allow_pickle=False), dtype=np.float32)
            if (vecs.ndim != 2 or len(vecs) != len(turns) or not vecs.shape[1] or not np.isfinite(vecs).all()
                    or entry.get("dense_dim", vecs.shape[1]) != vecs.shape[1]):
                return
            fast_store = None
            if m.fast is not None:
                if not entry.get("has_fast", True):
                    return
                from dama_model.fast import FastStore
                with np.load(sd / "fast.npz", allow_pickle=False) as z:
                    fast_store = FastStore.from_arrays(**{k: z[k] for k in z.files})
                dim = getattr(getattr(m.fast, "colbert", None), "dim", None)
                if (len(fast_store) != len(turns) or (dim is not None and fast_store.means.shape[1] != dim)
                        or (m.unified_dense and fast_store.means.shape[1] != vecs.shape[1])):
                    return
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, OverflowError):
            return
        r = HybridReader(m.encode_query, config=HybridConfig(
            **POOL, neighbours=0, budget_tokens=m.budget, rerank_n=0, features="v2",
            adaptive_dense_k=m.adaptive_dense_k,
            exchange_include_reply=getattr(m, "exchange_include_reply", False),
            exchange_rrf_mode=getattr(m, "exchange_rrf_mode", "tail")))
        texts = [render(t) for t in turns]
        r.add(texts, vecs, pair_texts=[pair_text(t) for t in turns], ntok=[ntok(x) + 1 for x in texts],
              prev=prev_index(turns), speakers=[t["speaker"] for t in turns])
        if getattr(m, "exchange_retrieval", False):
            from dama_model.exchange import ExchangeIndex
            r.exchange_index = ExchangeIndex.build(turns, vecs)
        m._reader, m._fast_store = r, fast_store
        m._last_indexed = {t.get("session") or t["dia"].split(":")[0]: t["i"] for t in turns}

    def load_state(self, directory) -> "DamaHub":
        """Restore turns and reuse compatible indexes from the published generation."""
        root = Path(directory)
        with self._state_lock:
            meta = json.loads((root / "hub.json").read_text(encoding="utf-8"))
            if meta.get("schema_version", 1) not in (1, 2):
                raise ValueError(f"Unsupported hub schema version: {meta['schema_version']}")
            compatible = all(meta.get(k, v) == v for k, v in self._index_metadata().items())
            scopes, versions = {}, {}
            for entry in meta.get("scopes", []):
                name, sd = entry["name"], root / entry["dir"]
                turns = [json.loads(line) for line in (sd / "turns.jsonl").read_text(encoding="utf-8").splitlines()
                         if line.strip()]
                m = DamaMemory(self.encode_docs, self.encode_query, None, **self.memory_kw)
                m.add(turns)
                if "session_counts" in entry:
                    for session, count in entry["session_counts"].items():
                        m._session_counts[session] = max(m._session_counts[session], int(count))
                else:
                    for t in m._turns:
                        session = str(t["session"])
                        head, sep, ordinal = t["dia"].rpartition(":")
                        if sep and head == session and ordinal.isascii() and ordinal.isdecimal():
                            m._session_counts[session] = max(m._session_counts[session], int(ordinal))
                if (compatible and entry.get("turn_count", len(turns)) == len(turns)
                        and ("turn_ids_sha" not in entry or entry["turn_ids_sha"] == _turn_ids_sha(m._turns))):
                    self._restore_indexes(m, sd, entry)
                scopes[name], versions[name] = m, int(entry.get("version", 0))
            with self._lock:
                self._gen += 1
                self._scopes, self._version = scopes, versions
                self._cache.clear()
        return self

    # ------------------------------------------------------------------ read
    def packet(self, scope: str, question: str, style: str = "two_people") -> dict:
        t0 = time.perf_counter()
        with self._lock:
            self.stats["reads"] += 1
            m = self._scopes.get(scope)
            key = (self._gen, scope, self._version.get(scope, 0), question, style)
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self.stats["cache_hits"] += 1
            else:
                fut = self._inflight.get(key)
                mine = fut is None
                if mine:
                    fut = self._inflight[key] = Future()
        if hit is not None:
            return _clone_packet(hit, cached=True, ms_total=(time.perf_counter() - t0) * 1000)
        if not mine:
            pk = fut.result()
            with self._lock:
                self.stats["cache_hits"] += 1
                if pk.get("degraded"):
                    self.stats["degraded"] += 1
            return _clone_packet(pk, cached=True, ms_total=(time.perf_counter() - t0) * 1000)
        try:
            pk = self._read(m, question, style)
        except BaseException as e:
            fut.set_exception(e)
            with self._lock:
                self._inflight.pop(key, None)
            raise
        with self._lock:
            if (not pk.get("degraded") and self.cache_size > 0
                    and self._gen == key[0] and self._version.get(scope, 0) == key[2]):
                self._cache[key] = pk
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        fut.set_result(pk)
        with self._lock:
            self._inflight.pop(key, None)
        return _clone_packet(pk, cached=False, ms_total=(time.perf_counter() - t0) * 1000)

    def _read(self, m: DamaMemory | None, question: str, style: str = "two_people") -> dict:
        t0 = time.perf_counter()
        reserve = self.memory_kw.get("render_reserve_ms", 0.0)
        deadline_at = None if self.deadline_ms is None else t0 + (self.deadline_ms - reserve) / 1000.0
        advice_mode = m.advice_mode if m is not None else self.memory_kw.get("advice_mode", "off")
        use_advice = advice_request(question, style)
        lookup = use_advice and advice_mode in ("lookup", "both")
        qv = cq = None
        by = {}
        degraded = False
        got = _empty_read()
        token_job = None
        token_index = 0
        token_queue_full = False
        lexical = False
        if m is not None and not self._staged and self._token_batch is not None and (deadline_at is None or t0 < deadline_at):
            try:
                token_job = self._token_batch.submit([question], deadline=deadline_at)
            except FutureTimeout:
                # A saturated encoder queue can still return a pool-order packet.
                token_queue_full = True
        if m is not None and self._qbatch is not None:
            try:
                dense_deadline = None if deadline_at is None else deadline_at - self.lexical_reserve_ms / 1000
                qv = _await_batch(self._qbatch, [question], dense_deadline)
                if self._staged:
                    vector, token_job, token_index = qv[0]
                    qv = [vector]
                elif self._unified_query is not None:
                    qv, cq = zip(*qv)
            except FutureTimeout:
                if token_job is not None:
                    token_job.cancel()
                degraded = True
                lexical = bool(self.lexical_reserve_ms and deadline_at and time.perf_counter() < deadline_at)
                got["degraded_reason"] = "dense_timeout"
                got["ms"]["embed_query"] = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        if m is not None and (not degraded or lexical):
            degraded = token_queue_full or lexical
            with _pool_access(m._lock, self._pool_slots, deadline_at) as blocked:
                pool_wait = time.perf_counter() - t1
                if blocked is not None:
                    # There is no safe pool snapshot yet. A staged job can serve other readers.
                    if token_job is not None and not self._staged:
                        token_job.cancel()
                    with self._lock:
                        self.stats["degraded"] += 1
                    got["ms"].update(pool_wait=pool_wait * 1000, embed_query=(t1 - t0) * 1000,
                                     render=0.0, count=0.0, prune=0.0)
                    return _Packet({**got, "degraded": True, "degraded_reason": blocked,
                                    "text": PACKET_HEAD, "tokens": 0, "rendered_tokens": ntok(PACKET_HEAD)},
                                   advice_mode=advice_mode)
                include_items = self._fast is None or getattr(m.fast, "needs_selector_items", True)
                if lexical:
                    started = time.perf_counter()
                    row = _lexical_pool(m, question) if started < deadline_at else None
                    got["ms"].update(pool_wait=pool_wait*1000, pool=(time.perf_counter()-started)*1000)
                    rows, ms = ([row], got["ms"]) if row is not None else (None, [got])
                else:
                    rows, ms = m._prepare([question], qv=qv, cq=cq, include_items=include_items)
                # Appends preserve existing turns and deletion replaces the list.
                turns_snap = tuple(m._turns) if lookup else m._turns
                store = m._fast_store
                if self.cache_annotations and not lookup:
                    # Deletion replaces the cache along with the immutable turn snapshot.
                    annotations = m._annotations
                if lookup and rows is not None and not lexical:
                    by = dict(m._turn_by_id)
                    ntok_snap = tuple(m._reader.ntok)
                    sparse_snap = deepcopy(m._reader.sparse)
            if rows is None:
                got = ms[0]
            else:
                ms["pool_wait"] = pool_wait * 1000
                if qv is not None:
                    ms["embed_query"] = (t1 - t0) * 1000
                probs, win = [None], [None]
                bat = self._batcher or self._fast
                if bat is not None and not degraded:
                    start = time.perf_counter()
                    items = [(rows[0], store)] if bat is self._fast else [rows[0]["items"]]
                    try:
                        if token_job is not None:
                            if self._staged:
                                # Other readers share the token job. A timeout must not cancel it.
                                left = None if deadline_at is None else max(0., deadline_at - time.perf_counter())
                                rows[0]["_cq"] = token_job.result(timeout=left)[token_index]
                            else:
                                rows[0]["_cq"] = _await_result(token_job, deadline_at)[0]
                        res = _await_batch(bat, items, deadline_at)
                    except FutureTimeout:
                        degraded = True
                    else:
                        probs, win = map(list, zip(*res))
                        if bat is self._fast:
                            rows[0]["full"] = True
                        if m.score_decimals is not None:
                            probs = [np.array([round(float(v), m.score_decimals) for v in p]) for p in probs]
                    ms["select"] = (time.perf_counter() - start) * 1000
                got = m._finish(rows, probs, win, ms, degraded=degraded, turns=turns_snap, style=style)[0]
                if lexical:
                    got["degraded_reason"] = "lexical"
                idx_src, cost_src = (
                    (rows[0]["_orig_idx"], rows[0]["_orig_cost"])
                    if (degraded and probs[0] is None and "_orig_idx" in rows[0])
                    else (rows[0]["idx"], rows[0]["cost"])
                )
                if not lookup or lexical:
                    candidates = (turns_snap[int(i)] for i in idx_src)
                    by = {t["dia"]: t for t in candidates}
                if lookup and not degraded:
                    start = time.perf_counter()
                    chosen_idx = [by[d]["i"] for d in got["ids"]]
                    chosen, recovered = recover_user_turn(question, turns_snap, chosen_idx, ntok_snap, sparse_snap, m.budget)
                    got["ids"] = [turns_snap[i]["dia"] for i in chosen]
                    got["recovered_id"] = recovered
                    got["ms"]["pack"] += (time.perf_counter() - start) * 1000
        if degraded:
            with self._lock:
                self.stats["degraded"] += 1
        start = time.perf_counter()
        pruning = bool(m and m.prune_turns)
        lines = []
        compact = m is not None and m.compact_ids
        if got["ids"] and not pruning and not lookup:
            if self.cache_annotations and not lookup:
                for d in got["ids"]:
                    line = annotations.get(d)
                    if line is None:
                        line = annotations[d] = render(by[d], True)
                    lines.append(line)
                text = PACKET_HEAD + "\n".join(lines)
            else:
                lines = [render(by[d], True) for d in got["ids"]]
                text = PACKET_HEAD + "\n".join(lines)
            costs = dict(zip(idx_src, cost_src))
            tokens = sum(costs[by[d]["i"]] for d in got["ids"])
        else:
            text, tokens = render_packet_lines(by, got["ids"], question=question, prune_turns=pruning,
                                               fast=m.fast if m else None, rendered_lines=lines if compact else None)
        got["ms"]["prune"] = (time.perf_counter() - start) * 1000 if pruning else 0.0
        source_turns = ()
        if use_advice and advice_mode in ("provenance", "provenance_context"):
            source_turns = tuple({key: by[d][key] for key in ("dia", "date", "speaker", "text")} for d in got["ids"])
        counted = time.perf_counter()
        rendered_tokens = ntok(text)
        if compact:
            text, rendered_tokens = compact_packet_ids(lines, got["ids"], m.budget, text, rendered_tokens)
        got["ms"]["render"] = (counted - start) * 1000
        got["ms"]["count"] = (time.perf_counter() - counted) * 1000
        return _Packet({**got, "degraded": degraded, "text": text, "tokens": tokens, "rendered_tokens": rendered_tokens},
                       advice_mode=advice_mode, source_turns=source_turns)

    def _packet_mode(self, pk, scope):
        if isinstance(pk, _Packet):
            return pk.advice_mode
        with self._lock:
            m = self._scopes.get(scope)
        return m.advice_mode if m is not None else self.memory_kw.get("advice_mode", "off")

    def messages(self, scope: str, question: str, style: str = "two_people",
                 current_date: str | None = None, packet: dict | None = None):
        pk = self.packet(scope, question, style) if packet is None else packet
        advice_mode = self._packet_mode(pk, scope)
        date = f"CURRENT DATE: {current_date}\n" if style == "assistant" else ""
        user = f"MEMORY:\n{pk['text']}\n\n{date}QUESTION: {question}\nNOTES:"
        rules = READER_RULES[style]
        if advice_mode == "adaptive" and style == "assistant":
            from dama_model.adaptive import focus, focused_rules
            if focus(question) == "advice":
                rules = focused_rules("advice")
        if advice_mode in ("reader", "both") and advice_request(question, style):
            rules += ADVICE_RULE
        return [{"role": "system", "content": rules}, {"role": "user", "content": user}]

    def ask(self, scope: str, question: str, generate, style: str = "two_people",
            current_date: str | None = None, *, packet: dict | None = None) -> dict:
        pk = self.packet(scope, question, style) if packet is None else packet
        advice_mode = self._packet_mode(pk, scope)
        if advice_mode in ("provenance", "provenance_context") and advice_request(question, style):
            if isinstance(pk, _Packet):
                by = {t["dia"]: t for t in pk.source_turns}
                turns = [by[d] for d in pk["ids"] if d in by]
            else:
                with self._lock:
                    m = self._scopes.get(scope)
                turns = []
                if m is not None:
                    with m._lock:
                        turns = [m._turn_by_id[d] for d in pk["ids"] if d in m._turn_by_id]
            raw_plan = generate(plan_messages(question, turns), PLAN_TOKENS)
            source, status = grounded_source(raw_plan, turns)
            if source is None:
                raw = NO_PREFERENCE
            else:
                messages = (
                    contextual_recommendation_messages(question, source, pk["text"])
                    if advice_mode == "provenance_context" else recommendation_messages(question, source)
                )
                raw = generate(messages, READER_MAX_NEW[style])
            return {"answer": parse_answer(raw), "raw": raw, "packet": pk, "provenance": status,
                    "source_id": source["dia"] if source else None}
        raw = generate(self.messages(scope, question, style, current_date, pk), READER_MAX_NEW[style])
        return {"answer": parse_answer(raw), "raw": raw, "packet": pk}

    def batching(self) -> dict:
        b = self._batcher or self._fast
        out = {"calls": b.calls, "requests": b.requests} if b else {}
        if self._qbatch is not None:
            out.update(query_calls=self._qbatch.calls, query_requests=self._qbatch.requests)
        return out


class Agent:
    """One agent's handle on the hub: reads and writes only the scopes it was granted."""
    def __init__(self, hub: DamaHub, name: str, read: frozenset, write: frozenset):
        self.hub, self.name, self.can_read, self.can_write = hub, name, read, write

    def _check(self, scope, allowed, what):
        if scope not in allowed:
            raise PermissionError(f"agent {self.name!r} may not {what} scope {scope!r}")

    def add(self, scope, turns, index_now: bool = True):
        self._check(scope, self.can_write, "write"); return self.hub.add(scope, turns, index_now)

    def delete(self, scope, ids):
        self._check(scope, self.can_write, "write"); return self.hub.delete(scope, ids)

    def packet(self, scope, question, style: str = "two_people"):
        self._check(scope, self.can_read, "read"); return self.hub.packet(scope, question, style)

    def messages(self, scope, question, style: str = "two_people",
                 current_date: str | None = None, packet: dict | None = None):
        self._check(scope, self.can_read, "read")
        return self.hub.messages(scope, question, style, current_date, packet)

    def ask(self, scope, question, generate, style: str = "two_people",
            current_date: str | None = None, *, packet: dict | None = None):
        self._check(scope, self.can_read, "read")
        return self.hub.ask(scope, question, generate, style, current_date, packet=packet)

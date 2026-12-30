"""DamaMemory: the working DAMA model in one object. Add a conversation, ask a question, get a packet or an answer.

The default packet follows the frozen release pipeline. Appending a turn preserves the existing index and
encodes the new keys on the next read. The optional advice modes are development candidates.

  lines      one per turn, "[m:<id>] (<date>) <speaker>: <text>"           (experiments/v2 v2lib.render)
  dense key  start of the previous turn of the same session + "speaker: text", bge-small-en-v1.5   (v2lib.key_texts)
  pool       HybridReader union pool: dense 256, BM25 32, entity 16, features v2                    (v2lib.POOL)
  read cap   best reciprocal-rank first until 14,000 tokens, a line counting at most 200            (contract.read_cap)
  selector   DAMA-M (synth_ua) keep-probabilities on the capped lines, read in date order           (contract)
  packet     best score first within 1,500 tokens (metrics.pack), shown in date order, with time notes
  answer     reader prompt P4 (notes, then one "ANSWER:" line)                                       (dama_v5 / v2b)

Token counts are tiktoken o200k_base (+1 per line), before date annotations and reader instructions.
See experiments/dama_astra_advice for the paired development evaluation.
Command line: python -m dama_model ask|chat HISTORY ... (see __main__.py).
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from dama_model.advice import ADVICE_MODES, ADVICE_RULE, advice_request, recover_user_turn

from dama_model.contract import LINE_CAP, POOL_CAP, full_scores, read_cap, strip_id
from dama_model.hybrid import HybridConfig, HybridReader, tokenize
from dama_model.metrics import pack, pack_diverse
from dama_model.provenance import (
    NO_PREFERENCE, PLAN_TOKENS, contextual_recommendation_messages, grounded_source,
    plan_messages, recommendation_messages,
)
from dama_model.timeparse import annotate

EMBED_ID = "BAAI/bge-small-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
POOL = {"dense_k": 256, "bm25_k": 32, "entity_k": 16}
BUDGET = 1500
PACKET_HEAD = "MEMORY LINES (exact words, by date):\n"
TIMELINE_HEAD = "MEMORY LINES (user message openings, trimmed if long, by date):\n"
NOT_FOUND = "Not mentioned in the conversation."

READER_RULES = {     # P4: LoCoMo-style (two people) and LongMemEval-style (user and assistant), verbatim from the runs
    "two_people": """You answer questions about a long conversation between two people, using only the memory provided.
Rules:
- Use only the MEMORY section. Do not use outside knowledge.
- Session summaries, if given, are overviews of whole sessions; memory lines are the exact words, each with its date and speaker. Use the summaries to see where to look and the lines for details. In a line, "I", "me" and "my" mean the speaker; "you" and "your" mean the other person.
- First write NOTES: list the lines and summaries that matter, each with its date and whom it is about. If the question asks for several things (which, what kinds, both), go through every date and list each matching item. For "how many", list each distinct occurrence with its date (the same event mentioned twice counts once), then count. If it needs date arithmetic, work it out step by step. Keep the notes under 150 words.
- Then write one final line that starts with "ANSWER:" and gives a short answer (at most 20 words).
- For time questions, give absolute dates (for example "7 May 2023"), using the session dates shown and any resolved dates in [= ...].
- If the question asks what is likely, or what someone would do, might be or would enjoy, never reply "Not mentioned": give your best guess from the related memories (for example "Likely yes, because ...").
- If the question names one person but the memories show that the other person did or said it, the final line is exactly: ANSWER: Not mentioned in the conversation. Do the same if nothing in the memory is about the question's topic.
- Otherwise answer from the closest memories, even when they are worded differently from the question.""",
    "assistant": """You answer questions about a user's past conversations with an AI assistant, using only the memory provided.
Rules:
- Use only the MEMORY section. Do not use outside knowledge.
- First write NOTES: list every memory line that matters for the question, with its session date. When the question asks how many, which ones or what changed, go through all the sessions and list each item before counting; if a fact was updated, the latest session wins. For time questions, work out the dates and the difference step by step from the session dates and the current date. Keep the notes under 150 words.
- If the question asks for a suggestion or recommendation, base it on the user's own preferences and details found in the memory.
- Then write one final line that starts with "ANSWER:" and gives the answer in at most 30 words.
- If the memory does not contain the answer, the final line is exactly: ANSWER: Not mentioned in the conversation."""}
READER_MAX_NEW = {"two_people": 600, "assistant": 400}

_ENC = None
_DEADLINE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dama-deadline")
_DEADLINE_SLOTS = threading.BoundedSemaphore(16)
_QUERY_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dama-query")
_QUERY_SLOTS = threading.BoundedSemaphore(2)


def ntok(s: str) -> int:
    """o200k_base token count; special-token look-alikes are counted as text (v2lib.ntok)."""
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("o200k_base")
    return len(_ENC.encode(s, disallowed_special=()))


def fmt_date(raw: str) -> str:
    """'1:56 pm on 8 May, 2023' -> '8 May 2023'; anything else unchanged (v2lib.fmt_date)."""
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", raw or "")
    return f"{int(m.group(1))} {m.group(2)} {m.group(3)}" if m else (raw or "")


@dataclass
class Turn:
    """One turn. `date` is shown in the line; `date_raw` (default `date`) resolves relative time ("last week")."""
    id: str
    session: str
    date: str
    speaker: str
    text: str
    date_raw: str | None = None

    def as_dict(self, i: int) -> dict:
        return {"i": i, "dia": self.id, "session": self.session, "date": self.date,
                "date_raw": self.date_raw if self.date_raw is not None else self.date, "speaker": self.speaker, "text": self.text}


def unique_turn_ids(turns: list[dict]) -> list[dict]:
    """Give repeated turn IDs their own names, keeping every turn and the order: the k-th copy (k >= 2) of an ID
    "<session>:<n>" becomes "<session>~k:<n>". For histories that hold one session more than once (LongMemEval-S,
    13 of 500), before DamaMemory.add, which rejects repeated IDs. Turns without an ID and unique IDs are unchanged.
    Rule R in experiments/dama_release_2026-11-27/README.md."""
    used, out = set(), []
    for t in turns:
        key = "dia" if "dia" in t else ("id" if "id" in t else None)
        if key is None:
            out.append(t)
            continue
        tid = new = str(t[key])
        k = 2
        while new in used:
            head, sep, tail = tid.rpartition(":")
            new = f"{head}~{k}:{tail}" if sep else f"{tid}~{k}"
            k += 1
        used.add(new)
        out.append(t if new == tid else {**t, key: new})
    return out


def base_id(tid: str) -> str:
    """A turn ID without its repeat mark: "s1~2:3" -> "s1:3" (see unique_turn_ids). Evidence is matched on this."""
    head, sep, tail = str(tid).rpartition(":")
    return f"{head.split('~')[0]}:{tail}" if sep else str(tid).split("~")[0]


def render(t: dict, time_notes: bool = False) -> str:
    text = annotate(t["text"], t["date_raw"]) if time_notes else t["text"]
    return f"[m:{t['dia']}] ({t['date']}) {t['speaker']}: {text}"


_PRONOUN_START = re.compile(r"^(?:He|She|They|It|This|That|These|Those)\b")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def prune_turn_text(question: str, text: str, colbert=None, min_chars: int = 240, *, qv=None, sentence_vecs=None) -> str:
    """Provence-style sentence pruning for long turns, keeping high-relevance sentences and pronoun antecedents."""
    if len(text) <= min_chars:
        return text
    sents = _SENTENCE_BREAK.split(text.strip())
    if len(sents) < 3:
        return text
    can_encode = hasattr(colbert, "queries") and hasattr(colbert, "docs")
    if can_encode or (qv is not None and sentence_vecs is not None):
        qv = np.asarray(colbert.queries([question])[0] if qv is None else qv, dtype=np.float32)
        dvs = colbert.docs(sents) if sentence_vecs is None else sentence_vecs
        scores = [
            float((np.asarray(dv, dtype=np.float32) @ qv.T).max(0).sum()) if len(dv) and len(qv) else 0.0
            for dv in dvs
        ]
    else:
        q_toks = set(tokenize(question))
        if q_toks:
            scores = [float(len(q_toks & set(tokenize(s)))) for s in sents]
        else:
            scores = [float(len(set(tokenize(s)))) for s in sents]
    med = float(np.median(scores))
    kept = [k for k, sc in enumerate(scores) if sc >= med]
    if max(scores) > min(scores) and len(kept) >= len(sents):
        strict = [k for k, sc in enumerate(scores) if sc > med]
        kept = strict if strict else [int(np.argmax(scores))]
    best = int(np.argmax(scores))
    if best not in kept:
        kept.append(best)
    kept_set = set(kept)
    for k in list(kept):
        if k > 0 and _PRONOUN_START.match(sents[k]):
            kept_set.add(k - 1)
    ordered = sorted(kept_set)
    parts = [sents[ordered[0]]]
    for prev_i, cur_i in zip(ordered, ordered[1:]):
        parts.append((" " if cur_i == prev_i + 1 else " ... ") + sents[cur_i])
    return "".join(parts)


def compact_packet_ids(lines, ids, budget, text, count):
    """Remove only renderer-owned ID prefixes on overflow. Never discard a turn."""
    if count <= budget or not ids:
        return text, count
    bodies = [line.removeprefix(f"[m:{tid}] ") for line, tid in zip(lines, ids, strict=True)]
    compact = PACKET_HEAD + "\n".join(bodies)
    size = ntok(compact)
    return (compact, size) if size < count else (text, count)


def render_packet_lines(turns_by_id, ids, *, question: str = "", prune_turns: bool = False,
                        fast=None, rendered_lines=None) -> tuple[str, int]:
    """Render selected turns into the packet text and token count (identical to frozen v1 when prune_turns=False)."""
    if not prune_turns:
        lines = [render(turns_by_id[d], True) for d in ids]
        if rendered_lines is not None:
            rendered_lines.extend(lines)
        return (
            PACKET_HEAD + "\n".join(lines),
            sum(ntok(render(turns_by_id[d])) + 1 for d in ids),
        )
    colbert = getattr(fast, "colbert", None)
    turns = [turns_by_id[d] for d in ids]
    annotated = [annotate(t["text"], t["date_raw"]) for t in turns]
    qv, vectors_by_turn = None, {}
    if hasattr(colbert, "queries") and hasattr(colbert, "docs"):
        all_sents, spans = [], {}
        for k, txt in enumerate(annotated):
            if len(txt) > 240:
                sents = _SENTENCE_BREAK.split(txt.strip())
                if len(sents) >= 3:
                    spans[k] = slice(len(all_sents), len(all_sents) + len(sents))
                    all_sents.extend(sents)
        if all_sents:
            qv = np.asarray(colbert.queries([question])[0], dtype=np.float32)
            vecs = colbert.docs(all_sents)
            vectors_by_turn = {k: vecs[span] for k, span in spans.items()}
    lines, tokens = [], 0
    for k, (t, txt) in enumerate(zip(turns, annotated)):
        pruned = prune_turn_text(question, txt, qv=qv, sentence_vecs=vectors_by_turn.get(k))
        line = f"[m:{t['dia']}] ({t['date']}) {t['speaker']}: {pruned}"
        lines.append(line)
        tokens += ntok(line) + 1
    if rendered_lines is not None:
        rendered_lines.extend(lines)
    return PACKET_HEAD + "\n".join(lines), tokens


def pair_text(t: dict) -> str:
    return f"{t['speaker']}: {t['text']}"


def prev_index(turns: list[dict]) -> list[int]:
    out, last = [], {}
    for j, t in enumerate(turns):
        s = t.get("session") or t["dia"].split(":")[0]
        out.append(last.get(s, -1)); last[s] = j
    return out


def key_texts(turns: list[dict]) -> list[str]:
    prev = prev_index(turns)
    return [(turns[p]["text"][:200] + "\n" if p >= 0 else "") + pair_text(t) for t, p in zip(turns, prev)]


def parse_answer(text: str) -> str:
    """The text after the last "ANSWER:" (its first line); with none (notes cut at the cap), the last line (v2b P1)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[1].strip().split("\n")[0].strip()
    lines = [l for l in text.split("\n") if l.strip()]
    return lines[-1].strip() if lines else ""


def _bge_query(emb):
    """Direct CLS pooling for the BGE-small query encoder on its native device."""
    import torch
    tok, bert = emb.tokenizer, emb[0].auto_model
    device = next(bert.parameters()).device

    @torch.no_grad()
    def query(xs):
        inputs = tok([BGE_PREFIX + x for x in xs], padding=True, truncation=True,
                     max_length=emb.max_seq_length, return_tensors="pt").to(device)
        hidden = bert(**inputs).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(hidden, dim=-1).float().cpu().numpy()
    return query


def _onnx_bge_query(emb, onnx_dir, *, quantize: str = "fp32", threads=None):
    """bge-small query embeddings (CLS, L2-normalised, as SentenceTransformer gives them) from ONNX Runtime."""
    import torch
    from dama_model.fast import onnx_session

    class _Cls(torch.nn.Module):
        def __init__(self, bert):
            super().__init__(); self.bert = bert

        def forward(self, ids, att):
            return torch.nn.functional.normalize(self.bert(input_ids=ids, attention_mask=att).last_hidden_state[:, 0], dim=-1)
    tok, bert = emb.tokenizer, emb[0].auto_model.cpu()
    enc = lambda xs: tok([BGE_PREFIX + x for x in xs], padding=True, truncation=True, max_length=emb.max_seq_length, return_tensors="pt")
    s = enc(["a short example question", "another, slightly longer example question"])
    sess = onnx_session(
        _Cls(bert), (s["input_ids"], s["attention_mask"]), Path(onnx_dir) / f"bge_query_{quantize}.onnx",
        quantize=quantize, threads=threads, meta={"embed_id": EMBED_ID, "quantize": quantize},
    )

    def query(xs):
        e = enc(list(xs))
        return query.session.run(None, {"ids": e["input_ids"].numpy(), "att": e["attention_mask"].numpy()})[0]
    query.session = sess
    return query


def _fast_score_options(score):
    try:
        params = inspect.signature(score).parameters
    except (TypeError, ValueError):
        return False, False
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return tuple(accepts_kwargs or (name in params and params[name].kind in keyword_kinds)
                 for name in ("with_window", "precomputed_cq"))


def _empty_read():
    return {"ids": [], "evidence_p": None, "pool": 0, "read": 0, "cap_read": 0, "degraded": False,
            "ms": dict.fromkeys(("index", "embed_query", "pool", "select", "pack"), 0.0)}


def _run_deadline_score(fut, score, rows, store):
    try:
        if fut.set_running_or_notify_cancel():
            try:
                fut.set_result(score(rows, None, store))
            except BaseException as exc:
                fut.set_exception(exc)
    finally:
        # A canceled job holds its slot until a worker drains it from the executor queue.
        _DEADLINE_SLOTS.release()


class DamaMemory:
    """One memory space (a conversation, a user). encode_docs / encode_query: list[str] -> (n, d) L2-normalised
    vectors (the query side adds BGE_PREFIX itself). selector: items -> (keep-probabilities, evidence-present
    probability), e.g. `SelectorModel.score_many(items, with_window=True)`; None = the pool's own order (rrf)."""
    def __init__(self, encode_docs, encode_query, selector=None, budget=BUDGET, pool_cap=POOL_CAP,
                 line_cap=LINE_CAP, score_decimals=5, turns=(), _reader=None, advice_mode="off", fast=None, *,
                 deadline_ms: float | None = None, adaptive_dense_k: bool = False,
                 parallel_queries: bool = False, render_reserve_ms: float = 0.0,
                 diverse_dates: bool = False, prune_turns: bool = False, unified_dense: bool = False,
                 compact_ids: bool = False, stop_expired: bool = False,
                 provenance_pack: bool = False, provenance_gate: bool = True,
                 exchange_retrieval: bool = False, exchange_include_reply: bool = False,
                 exchange_rrf_mode: str = "tail", witness_pack: bool = False, event_weights=None, timeline: bool = False):
        if advice_mode not in ADVICE_MODES:
            raise ValueError(f"advice_mode must be one of {ADVICE_MODES}")
        self.encode_docs, self.encode_query, self.selector = encode_docs, encode_query, selector
        self.budget, self.pool_cap, self.line_cap = budget, pool_cap, line_cap
        self.score_decimals, self.advice_mode = score_decimals, advice_mode
        self.fast, self._fast_store = fast, None     # DAMA-fast (dama_model.fast.FastSelector); None = off
        self.deadline_ms = deadline_ms
        self.parallel_queries = parallel_queries
        self.render_reserve_ms = render_reserve_ms
        self.adaptive_dense_k = adaptive_dense_k
        self.diverse_dates = diverse_dates
        self.compact_ids = compact_ids
        self.stop_expired = stop_expired
        self.event_weights = None if event_weights is None else np.array(event_weights, dtype=float)
        if self.event_weights is not None and (self.event_weights.shape != (13,) or
                                               not np.isfinite(self.event_weights).all()):
            raise ValueError("Expected 12 event coefficients and an intercept")
        self.witness_pack = witness_pack
        self.timeline, self._timeline_cache = timeline, None
        self.provenance_pack = provenance_pack
        self.provenance_gate = provenance_gate
        self.exchange_retrieval = exchange_retrieval
        self.exchange_include_reply = exchange_include_reply
        self.exchange_rrf_mode = exchange_rrf_mode
        self.prune_turns = prune_turns
        self.unified_dense = unified_dense
        self._deadline_pool = _DEADLINE_EXECUTOR
        self._lock = threading.RLock()
        self._reader = _reader
        self._last_indexed = {}
        self._turns = []
        self._turn_by_id = {}
        self._annotations, self._annotation_counts = {}, {}
        self._session_counts = Counter()
        self.add(turns)
        if _reader is not None:
            for turn in self._turns[:_reader.n]:
                self._last_indexed[turn.get("session") or turn["dia"].split(":")[0]] = turn["i"]

    @property
    def turns(self):
        """Read-only snapshot. Add new chronological turns through add()."""
        with self._lock:
            return tuple(self._turns)

    @classmethod
    def load(cls, selector_dir=None, device=None, fast_dir=None, onnx_dir=None, *, unified_dense: bool | None = None,
             onnx_quant: str = "fp32", bge_threads=None, colbert_threads: int | None = None,
             colbert_spin: bool = False, direct_bge=False, **kw):
        """The released model: bge-small-en-v1.5 for the pool and the DAMA-M selector saved in `selector_dir`.
        fast_dir: a DAMA-fast model instead (dama_model.fast); it is used when no selector_dir is given.
        onnx_dir: CPU read path: the query encoders (bge, and DAMA-fast's ColBERT query side) run in ONNX Runtime
        (exported into onnx_dir on first use, with precision set by onnx_quant). Writes stay on PyTorch.
        colbert_threads: ONNX query intra-op threads for DAMA-fast. Defaults to the PyTorch thread count.
        direct_bge: bypass SentenceTransformer sorting with normalized CLS query vectors.
        unified_dense: default to the trained retrieval mode (BGE for legacy models). Explicit values override it."""
        if colbert_threads is not None:
            if type(colbert_threads) is not int or colbert_threads < 1:
                raise ValueError("colbert_threads must be a positive integer")
            if fast_dir is None or onnx_dir is None:
                raise ValueError("colbert_threads requires fast_dir and onnx_dir")
        if unified_dense and fast_dir is None:
            raise ValueError("unified_dense=True requires fast_dir")
        if onnx_dir is not None and onnx_quant not in ("fp32", "int8"):
            raise ValueError(f"Unsupported ONNX quantization: {onnx_quant!r}")
        if fast_dir is not None:
            from dama_model.fast import FastSelector
            fast_obj = FastSelector.load(fast_dir, device=device or "cpu")
            if unified_dense is None:
                unified_dense = fast_obj.retrieval == "unified"
            if onnx_dir is not None:
                cb = fast_obj.colbert
                fp = cb.fingerprint()[:12] if hasattr(cb, "fingerprint") else "legacy"
                cb.use_onnx(Path(onnx_dir) / f"colbert_{cb.kind}_{fp}_{onnx_quant}.onnx",
                            quantize=onnx_quant, threads=colbert_threads, spin=colbert_spin)
            kw["fast"] = fast_obj
        if direct_bge and (unified_dense or onnx_dir is not None):
            raise ValueError("direct_bge requires a separate PyTorch BGE encoder")
        if unified_dense:
            docs = fast_obj.colbert.embed_docs
            query = fast_obj.colbert.embed_queries
        else:
            from sentence_transformers import SentenceTransformer
            emb = SentenceTransformer(EMBED_ID, device=device).eval()
            docs = lambda xs: emb.encode(list(xs), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
            query = lambda xs: emb.encode([BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True)
            if direct_bge:
                query = _bge_query(emb)
            if onnx_dir is not None:
                query = _onnx_bge_query(emb, onnx_dir, quantize=onnx_quant, threads=bge_threads)
        sel = None
        if selector_dir is not None:
            from dama_model.selector import SelectorModel
            model = SelectorModel.load(selector_dir, device=device)
            sel = lambda items: model.score_many(items, with_window=True)
        return cls(docs, query, sel, unified_dense=bool(unified_dense), **kw)

    # ------------------------------------------------------------------ write
    def add(self, turns):
        """Append turns (Turn objects or dicts with session, date, speaker, text[, id, date_raw]) in time order.
        A turn without an id is named "<session>:<n>" (n counts that session's turns from 1)."""
        with self._lock:
            pending = {}
            counts = Counter()
            for i, turn in enumerate(turns, start=len(self._turns)):
                data = turn.as_dict(i) if isinstance(turn, Turn) else dict(turn)
                session = str(data["session"])
                counts[session] += 1
                source_id = data.get("dia", data.get("id"))
                if source_id is None:
                    ordinal = self._session_counts[session] + counts[session]
                    while f"{session}:{ordinal}" in self._turn_by_id or f"{session}:{ordinal}" in pending:
                        ordinal += 1
                    counts[session] = ordinal - self._session_counts[session]
                    source_id = f"{session}:{ordinal}"
                source_id = str(source_id)
                if not source_id or source_id in self._turn_by_id or source_id in pending:
                    raise ValueError(f"Empty or duplicate turn ID: {source_id!r}")
                pending[source_id] = MappingProxyType({
                    **data, "dia": source_id, "i": i, "date_raw": data.get("date_raw", data["date"])})
            self._turns.extend(pending.values())
            self._turn_by_id.update(pending)
            self._session_counts.update(counts)

    def delete(self, ids) -> int:
        """Remove turns by id without re-encoding surviving turns or ColBERT line vectors."""
        with self._lock:
            drop = {str(x) for x in ids}
            keep_idx = [t["i"] for t in self._turns if t["dia"] not in drop]
            gone = len(self._turns) - len(keep_idx)
            if gone == 0:
                return 0
            new_turns = [
                MappingProxyType({**{k: v for k, v in self._turns[old_i].items()}, "i": new_j})
                for new_j, old_i in enumerate(keep_idx)
            ]
            new_by_id = {t["dia"]: t for t in new_turns}
            new_prev = prev_index(new_turns)
            new_reader, new_fast_store = self._reader, self._fast_store
            new_last_indexed = {}
            effective_unified = bool(self.unified_dense and self.fast is not None)
            if self._reader is not None:
                old_n = self._reader.n
                indexed_pos = [new_j for new_j, old_i in enumerate(keep_idx) if old_i < old_n]
                keep_indexed_old = [keep_idx[new_j] for new_j in indexed_pos]
                pos_map = {new_j: slice_pos for slice_pos, new_j in enumerate(indexed_pos)}
                changed = [
                    new_j for new_j in indexed_pos
                    if (keep_idx[new_prev[new_j]] if new_prev[new_j] >= 0 else -1) != self._reader.prev[keep_idx[new_j]]
                ]
                vecs_override = {}
                if changed and not effective_unified and self.encode_docs is not None:
                    re_keys = [
                        (new_turns[new_prev[j]]["text"][:200] + "\n" if new_prev[j] >= 0 else "") + pair_text(new_turns[j])
                        for j in changed
                    ]
                    re_vecs = np.asarray(self.encode_docs(re_keys), dtype=np.float32)
                    vecs_override = {pos_map[j]: re_vecs[k] for k, j in enumerate(changed)}
                new_reader = self._reader.slice_keep(
                    keep_indexed_old, vecs_override=vecs_override, prev=[new_prev[j] for j in indexed_pos]
                )
                if new_reader.n != len(keep_indexed_old):
                    raise ValueError("Sliced reader has an unexpected number of turns")
                if self.exchange_retrieval:
                    from dama_model.exchange import ExchangeIndex
                    new_reader.exchange_index = ExchangeIndex.build(new_turns[:new_reader.n], new_reader.vectors)
                if self._fast_store is not None:
                    new_fast_store = self._fast_store.slice_keep(keep_indexed_old)
                    if len(new_fast_store) != new_reader.n:
                        raise ValueError("Sliced fast store and reader have different lengths")
                new_last_indexed = {
                    t.get("session") or t["dia"].split(":")[0]: t["i"]
                    for t in new_turns[:new_reader.n]
                }
            self._reader, self._fast_store = new_reader, new_fast_store
            self._last_indexed = new_last_indexed
            self._turns = new_turns
            self._turn_by_id = new_by_id
            self._annotations, self._annotation_counts = {}, {}
            return gone

    def _build(self):
        r, fast_store, last_indexed = self._reader, self._fast_store, self._last_indexed
        if r is None or (self.fast is not None and r.n and (fast_store is None or len(fast_store) != r.n)):
            last_indexed, fast_store = {}, None
            r = HybridReader(self.encode_query, config=HybridConfig(
                **POOL, neighbours=0, budget_tokens=self.budget, rerank_n=0, features="v2",
                adaptive_dense_k=self.adaptive_dense_k,
                exchange_include_reply=self.exchange_include_reply,
                exchange_rrf_mode=self.exchange_rrf_mode))
        new = self._turns[r.n:]
        if not new:
            return
        last, prev, keys = {}, [], []
        for i, turn in enumerate(new, start=r.n):
            session = turn.get("session") or turn["dia"].split(":")[0]
            p = last.get(session, last_indexed.get(session, -1))
            prev.append(p)
            keys.append((self._turns[p]["text"][:200] + "\n" if p >= 0 else "") + pair_text(turn))
            last[session] = i
        texts = [render(t) for t in new]
        if self.unified_dense and self.fast is not None:
            fast_vecs = self.fast.encode_lines([strip_id(x) for x in texts])
            dim = getattr(getattr(self.fast, "colbert", None), "dim", None)
            if dim is None:
                for v in fast_vecs:
                    if len(v):
                        dim = int(np.asarray(v).shape[-1])
                        break
            if dim is None:
                dim = int(np.asarray(fast_vecs[0]).shape[-1]) if fast_vecs and np.asarray(fast_vecs[0]).ndim >= 2 else 1
            if fast_vecs:
                means = np.stack([
                    np.asarray(v, dtype=np.float32).reshape(-1, dim).mean(0) if len(v) else np.zeros(dim, dtype=np.float32)
                    for v in fast_vecs
                ])
                vecs = (means / np.maximum(np.linalg.norm(means, axis=-1, keepdims=True), 1e-12)).astype(np.float32)
            else:
                vecs = np.zeros((0, dim), dtype=np.float32)
        else:
            vecs = self.encode_docs(keys)
            fast_vecs = self.fast.encode_lines([strip_id(x) for x in texts]) if self.fast is not None else None   # before any write
        if fast_vecs is not None and len(fast_vecs) != len(new):
            raise ValueError("Fast encoder must return one vector array per turn")
        try:
            r.add(texts, vecs, pair_texts=[pair_text(t) for t in new], ntok=[ntok(t) + 1 for t in texts],
                  prev=prev, speakers=[t["speaker"] for t in new])
            if self.exchange_retrieval:
                from dama_model.exchange import ExchangeIndex
                if r.exchange_index is None:
                    r.exchange_index = ExchangeIndex.build(self._turns[:r.n], r.vectors)
                else:
                    r.exchange_index.extend(new, vecs)
            if self.fast is not None:
                if fast_store is None:
                    from dama_model.fast import FastStore
                    fast_store = FastStore()
                fast_store.extend(fast_vecs)
                if len(fast_store) != r.n:
                    raise ValueError("Fast store and reader have different lengths")
        except Exception:
            # Either append can modify its index before raising. Retry from the authoritative turns.
            self._reader = None
            self._fast_store = None
            self._last_indexed.clear()
            raise
        self._reader, self._fast_store = r, fast_store
        last_indexed.update(last)
        self._last_indexed = last_indexed

    def close(self):
        """The shared deadline executor stays available to other memories."""

    def _needs_build(self):
        return (self._reader is None or self._reader.n != len(self._turns)
                or (self.fast is not None and (self._fast_store is None or len(self._fast_store) != self._reader.n)))

    # ------------------------------------------------------------------ read
    def lines(self, questions):
        """Per question: {"ids": chosen turn ids in date order, "evidence_p": the selector's evidence-present
        probability (None without a selector), "pool": pool size, "read": lines the selector read, "ms": time per
        stage in milliseconds (index = building the index after new turns; shared stages are split evenly)}."""
        with self._lock:
            return self._lines(list(questions))

    def _lines(self, questions, *, reserve_ms=0.0, style="two_people"):
        started = time.perf_counter()
        query_job = None
        if (self.parallel_queries and questions and self._turns and self.fast is not None
                and self.selector is None and not self.unified_dense and not self._needs_build()
                and (self.deadline_ms is None or self.deadline_ms > reserve_ms)
                and _QUERY_SLOTS.acquire(blocking=False)):
            try:
                query_job = _QUERY_EXECUTOR.submit(self.fast.colbert.queries, questions)
            except BaseException:
                _QUERY_SLOTS.release()
                raise
            query_job.add_done_callback(lambda _: _QUERY_SLOTS.release())
        # Match the hub's fast path. Custom scorers may still consume stripped text.
        include_items = self.selector is not None or getattr(self.fast, "needs_selector_items", True)
        rows, ms = self._prepare(questions, include_items=include_items)
        if rows is None:
            return ms
        if query_job is not None:
            rows[0]["_query_job"] = query_job
        t3 = time.perf_counter()
        if self.deadline_ms is None or (self.selector is None and self.fast is None):
            probs, win = self._score(rows)
            degraded = False
        else:
            left_s = (self.deadline_ms - reserve_ms) / 1000.0 - (t3 - started)
            probs, win, degraded = [None] * len(rows), [None] * len(rows), True
            if left_s > 0 and _DEADLINE_SLOTS.acquire(blocking=False):
                # A late fast scorer can mark its own rows without affecting fallback accounting.
                score_rows = [dict(x) for x in rows]
                if self.stop_expired and self.fast is not None and self.selector is None:
                    score_rows[0]["_score_cutoff"] = t3 + left_s
                fut = Future()
                try:
                    self._deadline_pool.submit(_run_deadline_score, fut, self._score, score_rows, self._fast_store)
                except BaseException:
                    _DEADLINE_SLOTS.release()
                    raise
                try:
                    probs, win = fut.result(timeout=max(0.0, left_s - (time.perf_counter() - t3)))
                    rows, degraded = score_rows, False
                except FutureTimeout:
                    fut.cancel()
            if degraded and self.stop_expired and query_job is not None:
                query_job.cancel()
        ms["select"] = (time.perf_counter() - t3) * 1000 / max(1, len(rows))
        return self._finish(rows, probs, win, ms, degraded=degraded, style=style)

    def _prepare(self, questions, qv=None, *, cq=None, include_items=True):
        """Index (if new turns) + query embedding + pool + read cap. Returns (rows, ms), or (None, empty results).
        Split from _lines so a serving layer (dama_model.hub) can run the selector outside this memory's lock.
        qv: the questions' embeddings, if the caller already has them (the hub embeds many agents' questions at once)."""
        if not questions:
            return None, []
        if not self._turns:
            return None, [_empty_read() for _ in questions]
        t0 = time.perf_counter()
        built = self._needs_build()
        if built:
            self._build()
        t1 = time.perf_counter()
        r, qs = self._reader, list(questions)
        cb = getattr(self.fast, "colbert", None)
        if qv is None and self.unified_dense and self.selector is None and hasattr(cb, "query_with_dense"):
            cq, qv = cb.query_with_dense(qs)
        qv = self.encode_query(qs) if qv is None else qv
        t2 = time.perf_counter()
        rows = []
        for k, (q, v) in enumerate(zip(qs, qv)):
            # Keep fallback candidates local to this read even on shared indexes.
            exch_meta = {}
            idx, feats, _ = r.pool(q, np.asarray(v, dtype=np.float32), exchange_meta=exch_meta)
            o = np.argsort(idx, kind="stable")                       # date order: turns are stored in time order
            idx, feats = idx[o], feats[o]
            rrf = feats[:, 2].astype(float)
            cost = [int(r.ntok[i]) for i in idx.tolist()]
            cap = read_cap(rrf, cost, self.pool_cap, self.line_cap)
            row = {"q": q, "idx": idx, "rrf": rrf, "cost": cost, "cap": cap, "feats": feats}
            if exch_meta is not None and exch_meta.get("orig_idx") is not None:
                o_orig = np.argsort(exch_meta["orig_idx"], kind="stable")
                orig_idx = exch_meta["orig_idx"][o_orig]
                row["_orig_idx"] = orig_idx
                row["_orig_rrf"] = np.array([exch_meta["orig_rrf"][int(i)] for i in orig_idx.tolist()], dtype=float)
                row["_orig_cost"] = [int(r.ntok[i]) for i in orig_idx.tolist()]
                row["_exchange_signals"] = exch_meta.get("signals")
                row["_exchange_stats"] = {
                    "injected_new": exch_meta.get("injected_new", 0),
                    "evicted_orig": exch_meta.get("evicted_orig", 0),
                }
            if self.fast is not None and getattr(getattr(self.fast, "net", None), "residual_dim", 0) > 0:
                row["_turns"] = self._turns
                row["_exchange_index"] = r.exchange_index
                row["_budget"] = self.budget
            rows.append(row)
            if include_items:
                rows[-1]["items"] = (q, [strip_id(r.texts[i]) for i in idx[cap].tolist()])
            if cq is not None:
                rows[-1]["_cq"] = cq[k]
        t3 = time.perf_counter()
        n = max(1, len(rows))
        return rows, {"index": (t1 - t0) * 1000 if built else 0.0, "embed_query": (t2 - t1) * 1000 / n,
                      "pool": (t3 - t2) * 1000 / n, "select": 0.0, "pack": 0.0}

    def _score(self, rows, selector=None, store=None):
        """The selector's (keep-probabilities, evidence-present probability) per row; (None, None) per row without one.
        store: the DAMA-fast line vectors to use (the hub passes the one it saw under the lock)."""
        sel = self.selector if selector is None else selector
        if sel is None and self.fast is not None and rows:          # DAMA-fast: a score for every pool line
            st = self._fast_store if store is None else store
            with_window, precomputed = _fast_score_options(self.fast.score)
            kwargs = {"with_window": True} if with_window else {}
            if precomputed and "_query_job" in rows[0]:
                cutoff = rows[0].get("_score_cutoff")
                job = rows[0]["_query_job"]
                kwargs["precomputed_cq"] = (job.result() if cutoff is None else
                                             job.result(timeout=max(0.0, cutoff - time.perf_counter())))
            if precomputed and all("_cq" in x for x in rows):
                kwargs["precomputed_cq"] = np.stack([x["_cq"] for x in rows])
            cutoff = rows[0].get("_score_cutoff")
            if cutoff is not None and time.perf_counter() >= cutoff:
                raise FutureTimeout()
            res = self.fast.score(rows, st, **kwargs)
            probs, win = res if isinstance(res, tuple) else (res, [None] * len(rows))
            for x in rows:
                x["full"] = True
            if self.score_decimals is not None:
                probs = [np.array([round(float(v), self.score_decimals) for v in p]) for p in probs]
            return probs, win
        if sel is None or not rows:
            return [None] * len(rows), [None] * len(rows)
        probs, win = sel([x["items"] for x in rows])
        if self.score_decimals is not None:
            probs = [np.array([round(float(v), self.score_decimals) for v in p]) for p in probs]
        return probs, win

    def _finish(self, rows, probs, win, ms, degraded: bool = False, *, turns=None, style="two_people"):
        """Pack each row from its scores (None = pool order) and name the chosen turns."""
        t4 = time.perf_counter()
        src = self._turns if turns is None else turns
        picked = []
        for x, p in zip(rows, probs):
            # Deadline fallback preserves the original union, costs and RRF so timeouts stay isolated from exchange changes.
            if degraded and p is None and "_orig_idx" in x:
                fb_row = {"q": x["q"], "idx": x["_orig_idx"], "cost": x["_orig_cost"], "rrf": x["_orig_rrf"]}
                s = fb_row["rrf"]
                if self.advice_mode == "adaptive" and style == "assistant":
                    from dama_model.adaptive import adaptive_scores
                    s = adaptive_scores(fb_row["q"], s, fb_row, src, True)
                chosen_j = (pack_diverse(s, fb_row["cost"], [src[int(i)]["date"] for i in fb_row["idx"]], self.budget)
                            if self.diverse_dates else pack(s, fb_row["cost"], self.budget))
                picked.append(sorted(int(fb_row["idx"][j]) for j in chosen_j))
                continue
            s = x["rrf"] if p is None else (p if x.get("full") else full_scores(x["rrf"], x["cap"], p))
            if self.advice_mode == "adaptive" and style == "assistant":
                from dama_model.adaptive import adaptive_scores
                s = adaptive_scores(x["q"], s, x, src, degraded)
            if self.diverse_dates:
                chosen_j = pack_diverse(s, x["cost"], [src[int(i)]["date"] for i in x["idx"]], self.budget)
            elif (self.provenance_pack and not degraded and style == "assistant" and x.get("full")):
                from dama_model.exchange import pack_provenance_gated
                speakers = [src[int(i)]["speaker"] for i in x["idx"].tolist()]
                chosen_j = pack_provenance_gated(
                    x["q"], s, x["cost"], speakers, self.budget, length_gate=self.provenance_gate,
                )
            else:
                chosen_j = pack(s, x["cost"], self.budget)
            if self.event_weights is not None and not degraded and x.get("full") and p is not None:
                from dama_model.event_link import link_packet
                chosen_j = link_packet(x["q"], chosen_j, s, x["cost"], x["idx"], src,
                                       self.budget, self.event_weights)
            if (self.witness_pack and style == "assistant" and not degraded
                    and x.get("full") and p is not None):
                from dama_model.witness import compact_witnesses
                chosen_j = compact_witnesses(x["q"], chosen_j, p, x["idx"], src)
            picked.append(sorted(int(x["idx"][j]) for j in chosen_j))
        ms = {**ms, "pack": (time.perf_counter() - t4) * 1000 / max(1, len(rows))}
        return [{"ids": [src[i]["dia"] for i in chosen], "evidence_p": None if w is None else float(w),
                 "pool": int(len(x["idx"])), "read": int(len(x["idx"])) if x.get("full") else int(x["cap"].sum()),
                 "cap_read": int(x["cap"].sum()), "degraded": bool(degraded), "ms": dict(ms)}
                for x, chosen, w in zip(rows, picked, win)]

    def prepare_annotations(self, *, count_tokens: bool = False) -> int:
        """Pre-render turns and optionally count newline-terminated lines for standalone reads."""
        with self._lock:
            cache, counts, turns = self._annotations, self._annotation_counts, tuple(self._turns)
        for turn in turns:
            tid = turn["dia"]
            if tid not in cache:
                cache[tid] = render(turn, True)
            if count_tokens and tid not in counts:
                line = cache[tid]
                body = line.removeprefix(f"[m:{tid}] ")
                counts[tid] = (ntok(line + "\n"), ntok(body + "\n"))
        return len(turns)

    def _prepared_packet(self, lines, ids, text):
        # o200k_base separates a newline from the next '[' or '(' prefix.
        # The final line has no separator and needs its own exact count.
        prefix = ntok(PACKET_HEAD)
        counts = [self._annotation_counts[d] for d in ids[:-1]]
        count = prefix + sum(c[0] for c in counts) + ntok(lines[-1])
        if self.compact_ids and count > self.budget:
            bodies = [line.removeprefix(f"[m:{d}] ") for line, d in zip(lines, ids, strict=True)]
            size = prefix + sum(c[1] for c in counts) + ntok(bodies[-1])
            if size < count:
                return PACKET_HEAD + "\n".join(bodies), size
        return text, count

    def packet(self, question: str, style: str = "two_people") -> dict:
        """The memory packet for one question: its text (as the reader saw it in the runs) and the line ids."""
        with self._lock:
            return self._packet(question, style)

    def prepare_timeline(self):
        """The asker's message index for the current turns, rebuilt after any write or deletion."""
        from dama_model.timeline import TimelineIndex, trim
        with self._lock:
            if self._needs_build():
                self._build()
            r = self._reader
            if r is None:
                return None
            if self._timeline_cache is None or self._timeline_cache[0] is not r or self._timeline_cache[1] != r.n:
                index = TimelineIndex(self._turns, r.vectors)
                # Rendering and counting every opening line here keeps that work out of the timed read.
                index.lines = {}
                for i in index.heads:
                    turn = dict(self._turns[i], text=trim(self._turns[i]["text"]))
                    line = render(turn, True)
                    index.lines[i] = line, ntok(line + "\n"), ntok(render(turn)) + 1
                self._timeline_cache = r, r.n, index
            return self._timeline_cache[2]

    def _timeline_packet(self, question):
        """Experimental: short openings of the asker's own messages, or None if they said nothing."""
        from dama_model.timeline import topic
        t0 = time.perf_counter()
        index = self.prepare_timeline()
        if index is None:
            return None
        t1 = time.perf_counter()
        qv = np.asarray(self.encode_query([topic(question)])[0], dtype=np.float32)
        t2 = time.perf_counter()
        order = index.rank(question, qv)
        t3 = time.perf_counter()
        if not order:
            return None
        # Both counts are capped, so the rendered packet also stays within the budget.
        chosen, tokens, used = {}, 0, ntok(TIMELINE_HEAD)
        for i in order:
            line, cost, plain = index.lines[i]
            if used + cost <= self.budget and tokens + plain <= self.budget:
                chosen[i] = line
                used += cost
                tokens += plain
        ids = sorted(chosen)
        text = TIMELINE_HEAD + "\n".join(chosen[i] for i in ids)
        return {"ids": [self._turns[i]["dia"] for i in ids], "evidence_p": None, "pool": len(order), "read": 0,
                "cap_read": 0, "degraded": False, "route": "timeline", "text": text, "tokens": tokens,
                "rendered_tokens": ntok(text),
                "ms": {"index": (t1 - t0) * 1000, "embed_query": (t2 - t1) * 1000, "pool": (t3 - t2) * 1000,
                       "select": 0.0, "pack": (time.perf_counter() - t3) * 1000, "prune": 0.0}}

    def _packet(self, question, style):
        if self.timeline and style == "assistant" and self._turns:
            from dama_model.timeline import is_timeline
            if is_timeline(question):
                pk = self._timeline_packet(question)
                if pk is not None:
                    return pk
        got = self._lines([question], reserve_ms=self.render_reserve_ms, style=style)[0]
        by = self._turn_by_id
        if not got.get("degraded") and self._turns and self.advice_mode in ("lookup", "both") and advice_request(question, style):
            start = time.perf_counter()
            chosen, recovered = recover_user_turn(
                question, self._turns, [by[d]["i"] for d in got["ids"]], self._reader.ntok,
                self._reader.sparse, self.budget)
            got["ids"] = [self._turns[i]["dia"] for i in chosen]
            got["recovered_id"] = recovered
            got["ms"]["pack"] += (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        lines = []
        if not self.prune_turns and got["ids"]:
            lines = [self._annotations[d] if d in self._annotations else render(by[d], True)
                     for d in got["ids"]]
            text = PACKET_HEAD + "\n".join(lines)
            tokens = sum(int(self._reader.ntok[by[d]["i"]]) for d in got["ids"])
        else:
            text, tokens = render_packet_lines(by, got["ids"], question=question,
                                               prune_turns=self.prune_turns, fast=self.fast,
                                               rendered_lines=lines if self.compact_ids else None)
        got["ms"]["prune"] = (time.perf_counter() - start) * 1000 if self.prune_turns else 0.0
        if (not self.prune_turns and len(lines) > 1 and self._annotation_counts
                and all(d in self._annotation_counts for d in got["ids"][:-1])):
            text, count = self._prepared_packet(lines, got["ids"], text)
        else:
            count = ntok(text)
            if self.compact_ids:
                text, count = compact_packet_ids(lines, got["ids"], self.budget, text, count)
        return {**got, "text": text, "tokens": tokens, "rendered_tokens": count}

    def messages(self, question: str, style: str = "two_people", current_date: str | None = None, packet: dict | None = None):
        """Chat messages for the reader (P4). style: "two_people" (LoCoMo-like) or "assistant" (user + AI assistant)."""
        ctx = (packet or self.packet(question, style))["text"]
        date = f"CURRENT DATE: {current_date}\n" if style == "assistant" else ""
        user = f"MEMORY:\n{ctx}\n\n{date}QUESTION: {question}\nNOTES:"
        rules = READER_RULES[style]
        if self.advice_mode == "adaptive" and style == "assistant":
            from dama_model.adaptive import focus, focused_rules
            if focus(question) == "advice":
                rules = focused_rules("advice")
        if self.advice_mode in ("reader", "both") and advice_request(question, style):
            rules += ADVICE_RULE
        return [{"role": "system", "content": rules}, {"role": "user", "content": user}]

    def ask(self, question: str, generate, style: str = "two_people", current_date: str | None = None,
            *, packet: dict | None = None) -> dict:
        """generate(messages, max_new) -> text (any chat LLM; the runs used Qwen3.5-9B, temperature 0, no thinking)."""
        pk = self.packet(question, style) if packet is None else packet
        if self.advice_mode in ("provenance", "provenance_context") and advice_request(question, style):
            with self._lock:
                turns = [self._turn_by_id[d] for d in pk["ids"] if d in self._turn_by_id]
            raw_plan = generate(plan_messages(question, turns), PLAN_TOKENS)
            source, status = grounded_source(raw_plan, turns)
            if source is None:
                raw = NO_PREFERENCE
            else:
                messages = (
                    contextual_recommendation_messages(question, source, pk["text"])
                    if self.advice_mode == "provenance_context" else recommendation_messages(question, source)
                )
                raw = generate(messages, READER_MAX_NEW[style])
            return {"answer": parse_answer(raw), "raw": raw, "packet": pk, "provenance": status,
                    "source_id": source["dia"] if source else None}
        raw = generate(self.messages(question, style, current_date, pk), READER_MAX_NEW[style])
        return {"answer": parse_answer(raw), "raw": raw, "packet": pk}

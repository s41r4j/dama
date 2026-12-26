"""Opt-in DAMA v2 retrieval, packing, and residual feature helpers.

All features remain opt-in so frozen v1 and existing Stage 2 defaults stay bit-for-bit identical.
Zero LLM calls on read or write; exchange vectors reuse existing BGE chunk embeddings.
"""
from __future__ import annotations

import re
import numpy as np

from .adaptive import focus
from .hybrid import SparseIndex, _top, tokenize
from .metrics import pack
from .timeparse import TEMPORAL_QUERY

FIRST_PERSON = re.compile(r"\b(?:I|my|me|mine|myself|I'm|I've|I'd|I'll)\b", re.I)
SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself|you're|you've|you'd|you'll)\b", re.I)
_CLAUSE_SPLIT = re.compile(r"\s*(?:;|\n|\band\b|\bor\b|,)\s*", re.I)
_CLAUSE_STOP = frozenset({
    "chronological", "order", "following", "events", "summarize", "summary", "please",
    "list", "describe", "explain", "discussed", "conversation", "conversations", "mention",
    "mentioned", "earlier", "before", "after", "between", "during", "times", "happened",
})

RESIDUAL_DIM = 24


def is_personal_event(question: str) -> bool:
    """First-person personal event/temporal query, excluding advice and second-person references."""
    route = focus(question)
    if route == "advice":
        return False
    if not (route == "events" or TEMPORAL_QUERY.search(question)):
        return False
    return bool(FIRST_PERSON.search(question)) and not bool(SECOND_PERSON.search(question))


def pack_provenance(scores, cost, is_user, budget: int, *,
                    top_k: int = 32, keep_top: int = 2, user_reserve: int = 750) -> list[int]:
    """Preserve top-2 ordinary hits, reserve user tokens from FastNet's top-k, then fill in score order."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable").tolist()
    chosen, seen, used, user_tok = [], set(), 0, 0
    for j in order:
        if len(chosen) >= keep_top:
            break
        if used + cost[j] <= budget:
            chosen.append(j)
            seen.add(j)
            used += cost[j]
            if is_user[j]:
                user_tok += cost[j]
    for j in order[:top_k]:
        if user_tok >= user_reserve:
            break
        if j in seen or not is_user[j]:
            continue
        if used + cost[j] <= budget:
            chosen.append(j)
            seen.add(j)
            used += cost[j]
            user_tok += cost[j]
    for j in order:
        if j in seen:
            continue
        if used + cost[j] <= budget:
            chosen.append(j)
            seen.add(j)
            used += cost[j]
    return chosen


def pack_provenance_gated(question: str, scores, cost, speakers, budget: int, *,
                          length_gate: bool = True, min_line_cost: int = 160,
                          top_k: int = 32, keep_top: int = 2, user_reserve: int = 750) -> list[int]:
    """Apply provenance user-token reserve only when long assistant turns crowd the ordinary packet."""
    ordinary = pack(scores, cost, budget)
    if not is_personal_event(question):
        return ordinary
    if length_gate:
        long_asst = sum(
            cost[j]
            for j in ordinary
            if speakers[j].casefold() == "assistant" and cost[j] >= min_line_cost
        )
        if long_asst < budget // 3:
            return ordinary
    is_user = [s.casefold() == "user" for s in speakers]
    return pack_provenance(scores, cost, is_user, budget, top_k=top_k, keep_top=keep_top, user_reserve=user_reserve)


def message_key(turn: dict) -> tuple[str, str]:
    """Identify the logical message a turn/chunk belongs to without relying on ID parity.

    Explicit `mid` always wins. Multi-chunk messages (e.g. BEAM '42:0', '42:1' inside session 'b0')
    share (session, '42'). Single-chunk chat turns (e.g. 's1:0', 's1~2:0', or M1/M6 'D1:1' with
    session 1) stay distinct per turn.
    """
    session = str(turn.get("session") or str(turn["dia"]).split(":")[0])
    mid = turn.get("mid")
    if mid is not None:
        return session, str(mid)
    dia = str(turn["dia"])
    head, sep, _ = dia.rpartition(":")
    base_head = head.split("~")[0]
    if sep and base_head != session and base_head.casefold() != f"d{session}".casefold():
        return session, head
    return session, dia


def speaker_role(speaker: str | None) -> str:
    s = (speaker or "").strip().casefold()
    if s == "user":
        return "user"
    if s == "assistant":
        return "assistant"
    return "other"


def query_clauses(query: str, max_clauses: int = 3) -> list[str]:
    """Split a long conjunctive query into up to `max_clauses` informative lexical clauses."""
    parts = []
    for raw in _CLAUSE_SPLIT.split(query.strip()):
        toks = [w for w in tokenize(raw) if w not in _CLAUSE_STOP]
        if len(toks) >= 2:
            parts.append(" ".join(toks))
    if len(parts) < 2:
        return []
    uniq = list(dict.fromkeys(parts))
    if len(uniq) > max_clauses:
        scored = sorted(enumerate(uniq), key=lambda kv: (-len(kv[1].split()), kv[0]))[:max_clauses]
        uniq = [uniq[i] for i, _ in sorted(scored)]
    return uniq


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return (mat / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


class ExchangeIndex:
    """Appendable message- and exchange-level index built solely from existing chunk metadata and BGE vectors.

    Groups multi-chunk messages, links assistant replies to the immediately preceding user message in the
    same session using actual speaker metadata, and maintains user-message sparse postings plus normalized
    user and exchange mean vectors.
    """

    def __init__(self):
        self.messages: list[dict] = []
        self._msg_by_key: dict[tuple[str, str], int] = {}
        self.chunk_to_msg: list[int] = []
        self.chunk_rel_pos: list[float] = []
        self.msg_user_anchor: list[int] = []
        self.msg_assistant_reply: list[int] = []
        self._last_user_in_session: dict[str, int] = {}
        self.user_msg_ids: list[int] = []
        self._user_pos: dict[int, int] = {}
        self.user_sparse = SparseIndex()
        self._msg_vec_sums: list[np.ndarray] = []
        self._msg_vec_counts: list[int] = []
        self._dirty_mats = True
        self._msg_vecs = np.zeros((0, 1), dtype=np.float32)
        self._user_vecs = np.zeros((0, 1), dtype=np.float32)
        self._exch_vecs = np.zeros((0, 1), dtype=np.float32)
        self._has_assistant = False
        self._dim = 0
        self.n_chunks = 0

    @property
    def has_roles(self) -> bool:
        return bool(self.user_msg_ids) and self._has_assistant

    def extend(self, turns, vecs: np.ndarray):
        """Append new turns and their corresponding dense chunk vectors."""
        turns = list(turns)
        if not turns:
            return
        vecs = np.asarray(vecs, dtype=np.float32)
        if len(vecs) != len(turns):
            raise ValueError("ExchangeIndex.extend requires one vector per turn")
        self._dim = vecs.shape[1]
        touched_user_msgs = []
        touched_msgs = set()
        for offset, turn in enumerate(turns):
            chunk_idx = self.n_chunks + offset
            key = message_key(turn)
            role = speaker_role(turn.get("speaker"))
            session = key[0]
            v = vecs[offset]
            m_idx = self._msg_by_key.get(key)
            if m_idx is None:
                m_idx = len(self.messages)
                self._msg_by_key[key] = m_idx
                self.messages.append({
                    "key": key,
                    "session": session,
                    "role": role,
                    "chunks": [chunk_idx],
                    "text_parts": [turn.get("text", "")],
                })
                self._msg_vec_sums.append(v.copy())
                self._msg_vec_counts.append(1)
                if role == "user":
                    self.msg_user_anchor.append(m_idx)
                    self.msg_assistant_reply.append(-1)
                    self._last_user_in_session[session] = m_idx
                    self._user_pos[m_idx] = len(self.user_msg_ids)
                    self.user_msg_ids.append(m_idx)
                    touched_user_msgs.append(m_idx)
                elif role == "assistant":
                    self._has_assistant = True
                    prev_u = self._last_user_in_session.get(session, -1)
                    self.msg_user_anchor.append(prev_u)
                    self.msg_assistant_reply.append(-1)
                    if prev_u >= 0 and self.msg_assistant_reply[prev_u] == -1:
                        self.msg_assistant_reply[prev_u] = m_idx
                else:
                    self.msg_user_anchor.append(-1)
                    self.msg_assistant_reply.append(-1)
            else:
                msg = self.messages[m_idx]
                msg["chunks"].append(chunk_idx)
                msg["text_parts"].append(turn.get("text", ""))
                self._msg_vec_sums[m_idx] = self._msg_vec_sums[m_idx] + v
                self._msg_vec_counts[m_idx] += 1
                if msg["role"] == "user" and m_idx not in touched_user_msgs:
                    touched_user_msgs.append(m_idx)
            self.chunk_to_msg.append(m_idx)
            self.chunk_rel_pos.append(0.0)
            touched_msgs.add(m_idx)
        for m_idx in touched_msgs:
            chunks = self.messages[m_idx]["chunks"]
            denom = max(1, len(chunks) - 1)
            for k, ci in enumerate(chunks):
                self.chunk_rel_pos[ci] = float(k) / denom if len(chunks) > 1 else 0.0
        self.n_chunks += len(turns)
        if touched_user_msgs:
            first_new_pos = len(self.user_sparse)
            if all(self._user_pos[m] >= first_new_pos for m in touched_user_msgs):
                new_user_texts = [
                    " ".join(self.messages[self.user_msg_ids[u_pos]]["text_parts"])
                    for u_pos in range(first_new_pos, len(self.user_msg_ids))
                ]
                self.user_sparse.add(new_user_texts)
            else:
                self.user_sparse = SparseIndex()
                self.user_sparse.add(" ".join(self.messages[m]["text_parts"]) for m in self.user_msg_ids)
        self._dirty_mats = True

    @classmethod
    def build(cls, turns, vecs: np.ndarray) -> "ExchangeIndex":
        idx = cls()
        idx.extend(turns, vecs)
        return idx

    def _ensure_mats(self):
        if not self._dirty_mats:
            return
        if not self.messages:
            dim = self._dim or 1
            self._msg_vecs = np.zeros((0, dim), dtype=np.float32)
            self._user_vecs = np.zeros((0, dim), dtype=np.float32)
            self._exch_vecs = np.zeros((0, dim), dtype=np.float32)
            self._dirty_mats = False
            return
        m_raw = np.stack([self._msg_vec_sums[m] / max(1, self._msg_vec_counts[m]) for m in range(len(self.messages))])
        self._msg_vecs = _l2_normalize(m_raw)
        if not self.user_msg_ids:
            dim = self._msg_vecs.shape[1]
            self._user_vecs = np.zeros((0, dim), dtype=np.float32)
            self._exch_vecs = np.zeros((0, dim), dtype=np.float32)
            self._dirty_mats = False
            return
        self._user_vecs = self._msg_vecs[np.asarray(self.user_msg_ids, dtype=np.int64)]
        exch_rows = []
        for u_pos, m in enumerate(self.user_msg_ids):
            reply = self.msg_assistant_reply[m]
            if reply >= 0:
                exch_rows.append(self._user_vecs[u_pos] + self._msg_vecs[reply])
            else:
                exch_rows.append(self._user_vecs[u_pos])
        self._exch_vecs = _l2_normalize(np.stack(exch_rows))
        self._dirty_mats = False

    def select_pool(self, query: str, qvec: np.ndarray, dense: np.ndarray, bm: np.ndarray,
                    dense_top: np.ndarray, bm_top: np.ndarray, ent_top: np.ndarray, *,
                    keep_dense: int = 192, max_inject: int = 48, user_k: int = 32,
                    exch_k: int = 16, rrf_k: int = 60, include_reply: bool = False,
                    rrf_mode: str = "tail") -> tuple[np.ndarray, dict[int, float], dict]:
        """Return bounded candidate indices (<= original union size), calibrated RRF scores, and exchange metadata."""
        orig_rrf: dict[int, float] = {}
        for lst in (dense_top, bm_top, ent_top):
            for r, i in enumerate(lst.tolist()):
                orig_rrf[i] = orig_rrf.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
        cap_size = len(orig_rrf)
        orig_idx = np.fromiter(orig_rrf.keys(), dtype=np.int64, count=cap_size)
        if not self.has_roles or cap_size == 0:
            meta = {"orig_idx": orig_idx, "orig_rrf": orig_rrf, "signals": {}}
            return orig_idx, orig_rrf, meta

        self._ensure_mats()
        qvec = np.asarray(qvec, dtype=np.float32)

        # 1. Retrieve user messages and exchanges (zero extra neural encoder calls)
        u_dense = self._user_vecs @ qvec
        e_dense = self._exch_vecs @ qvec
        u_bm = self.user_sparse.bm25(query)
        u_bm_max = float(u_bm.max()) if len(u_bm) else 0.0

        u_dense_top = _top(u_dense, min(user_k, len(self.user_msg_ids)))
        u_bm_top = _top(u_bm, min(user_k, len(self.user_msg_ids)), positive=True)
        e_dense_top = _top(e_dense, min(exch_k, len(self.user_msg_ids)))

        msg_scores: dict[int, float] = {}
        from_exchange: set[int] = set()
        backlink_scores: dict[int, float] = {}
        for r, u_pos in enumerate(u_dense_top.tolist()):
            m = self.user_msg_ids[u_pos]
            msg_scores[m] = msg_scores.get(m, 0.0) + 1.0 / (rrf_k + r + 1)
        for r, u_pos in enumerate(u_bm_top.tolist()):
            m = self.user_msg_ids[u_pos]
            msg_scores[m] = msg_scores.get(m, 0.0) + 1.0 / (rrf_k + r + 1)
        for r, u_pos in enumerate(e_dense_top.tolist()):
            m = self.user_msg_ids[u_pos]
            msg_scores[m] = msg_scores.get(m, 0.0) + 1.0 / (rrf_k + r + 1)
            from_exchange.add(m)

        for clause in query_clauses(query, max_clauses=3):
            cbm = self.user_sparse.bm25(clause)
            for r, u_pos in enumerate(_top(cbm, min(12, len(self.user_msg_ids)), positive=True).tolist()):
                m = self.user_msg_ids[u_pos]
                msg_scores[m] = msg_scores.get(m, 0.0) + 0.75 / (rrf_k + r + 1)

        for r, ci in enumerate(dense_top[:16].tolist()):
            m = self.chunk_to_msg[ci]
            u = self.msg_user_anchor[m]
            if u >= 0 and u != m:
                inc = 1.0 / (rrf_k + r + 1)
                msg_scores[u] = msg_scores.get(u, 0.0) + inc
                backlink_scores[u] = max(backlink_scores.get(u, 0.0), 1.0 / (1.0 + r))
        for r, ci in enumerate(bm_top[:8].tolist()):
            m = self.chunk_to_msg[ci]
            u = self.msg_user_anchor[m]
            if u >= 0 and u != m:
                inc = 1.0 / (rrf_k + r + 1)
                msg_scores[u] = msg_scores.get(u, 0.0) + inc
                backlink_scores[u] = max(backlink_scores.get(u, 0.0), 1.0 / (1.0 + r))

        # 2. Base preserved set: top keep_dense original dense + all BM25 + all entity
        selected: list[int] = []
        seen: set[int] = set()
        for lst in (dense_top[:keep_dense], bm_top, ent_top):
            for ci in lst.tolist():
                if ci not in seen:
                    seen.add(ci)
                    selected.append(ci)
        represented_msgs = {self.chunk_to_msg[ci] for ci in selected}

        def best_chunk(m_idx: int) -> int:
            chunks = self.messages[m_idx]["chunks"]
            if len(chunks) == 1:
                return chunks[0]
            return max(chunks, key=lambda c: (float(dense[c]) + 0.1 * float(bm[c]), -c))

        # 3. Allocate up to max_inject slots to newly retrieved exchange anchors (within cap_size)
        ranked_msgs = sorted(msg_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        msg_rank_map = {m_idx: r for r, (m_idx, _) in enumerate(ranked_msgs)}
        injected: list[int] = []
        room = min(max_inject, max(0, cap_size - len(selected)))
        for m_idx, _ in ranked_msgs:
            if len(injected) >= room:
                break
            if m_idx not in represented_msgs:
                c_u = best_chunk(m_idx)
                if c_u not in seen:
                    seen.add(c_u)
                    selected.append(c_u)
                    injected.append(c_u)
                    represented_msgs.add(m_idx)
            if include_reply and len(injected) < room and m_idx in from_exchange:
                reply = self.msg_assistant_reply[m_idx]
                if reply >= 0 and reply not in represented_msgs:
                    c_a = best_chunk(reply)
                    if c_a not in seen:
                        seen.add(c_a)
                        selected.append(c_a)
                        injected.append(c_a)
                        represented_msgs.add(reply)

        # 4. Refill remaining slots up to cap_size in original dense order
        for ci in dense_top[keep_dense:].tolist():
            if len(selected) >= cap_size:
                break
            if ci not in seen:
                seen.add(ci)
                selected.append(ci)

        # 5. Calibrated RRF: preserve real retrieval votes; tail-rank genuinely new candidates
        if rrf_mode == "tail":
            tail = max(len(dense_top), len(bm_top), len(ent_top))
            rrf: dict[int, float] = {}
            new_rank = 0
            for ci in selected:
                if ci in orig_rrf:
                    rrf[ci] = orig_rrf[ci]
                else:
                    new_rank += 1
                    rrf[ci] = 1.0 / (rrf_k + tail + new_rank)
        elif rrf_mode == "legacy":
            rrf = {ci: orig_rrf.get(ci, 0.0) for ci in selected}
            for r, ci in enumerate(injected):
                rrf[ci] = rrf.get(ci, 0.0) + 1.0 / (rrf_k + r + 1)
        else:
            raise ValueError(f"Unsupported rrf_mode: {rrf_mode!r}")

        # 6. Per-candidate sidecar signals for learned residual selector (kept out of legacy RRF)
        injected_set = set(injected)
        m_sims = self._msg_vecs @ qvec
        signals: dict[int, tuple[float, float, float, float, float, float, float]] = {}
        for ci in selected:
            m_idx = self.chunk_to_msg[ci]
            orig_m = 1.0 if ci in orig_rrf else 0.0
            inj_m = 1.0 if (ci in injected_set and ci not in orig_rrf) else 0.0
            er = msg_rank_map.get(m_idx)
            exch_r = (1.0 / (1.0 + er)) if er is not None else 0.0
            u_anchor = self.msg_user_anchor[m_idx]
            if u_anchor >= 0 and u_anchor in self._user_pos:
                up = self._user_pos[u_anchor]
                ud = float(u_dense[up])
                ub = float(u_bm[up] / u_bm_max) if u_bm_max > 0 else 0.0
                bl = float(backlink_scores.get(u_anchor, 0.0))
            else:
                ud = float(m_sims[m_idx])
                ub = 0.0
                bl = 0.0
            role = self.messages[m_idx]["role"]
            if role == "user":
                partner = self.msg_assistant_reply[m_idx]
            elif role == "assistant":
                partner = self.msg_user_anchor[m_idx]
            else:
                partner = -1
            pair_sim = float(m_sims[partner]) if partner >= 0 and partner != m_idx else 0.0
            signals[ci] = (orig_m, inj_m, exch_r, ud, ub, bl, pair_sim)

        idx = np.asarray(selected, dtype=np.int64)
        meta = {
            "orig_idx": orig_idx,
            "orig_rrf": orig_rrf,
            "signals": signals,
            "injected_new": sum(1 for ci in injected if ci not in orig_rrf),
            "evicted_orig": len(orig_rrf) - sum(1 for ci in selected if ci in orig_rrf),
        }
        return idx, rrf, meta


def message_geometry(turns):
    """Full message lengths and within-message offsets for cached training histories."""
    groups = {}
    for i, turn in enumerate(turns):
        groups.setdefault(message_key(turn), []).append(i)
    geometry = np.empty((len(turns), 2), dtype=np.float32)
    for group in groups.values():
        for k, i in enumerate(group):
            geometry[i] = len(group), k / max(1, len(group) - 1)
    return geometry


def compute_residual_features(
    question: str,
    idx: np.ndarray,
    feats: np.ndarray,
    cost,
    base_logits: np.ndarray,
    turns,
    *,
    exchange_index: ExchangeIndex | None = None,
    geometry: np.ndarray | None = None,
    signals: dict | None = None,
    budget: int = 1500,
) -> np.ndarray:
    """Compute the 24 vectorized residual features for one candidate pool (shared between training and inference)."""
    n = len(idx)
    out = np.zeros((n, RESIDUAL_DIM), dtype=np.float32)
    if n == 0:
        return out
    idx_list = [int(i) for i in idx.tolist()]
    base = np.asarray(base_logits, dtype=np.float32)
    costs = np.asarray(cost, dtype=np.float32)

    q_fp = 1.0 if FIRST_PERSON.search(question) else 0.0
    q_sp = 1.0 if SECOND_PERSON.search(question) else 0.0

    # Group pool candidates by message and session
    msg_groups: dict[tuple[str, str], list[int]] = {}
    sess_groups: dict[str, list[int]] = {}
    speakers = []
    roles = []
    mkeys = []
    for pos, ci in enumerate(idx_list):
        t = turns[ci]
        sp = (t.get("speaker") or "").strip().casefold()
        speakers.append(sp)
        role = speaker_role(sp)
        roles.append(role)
        mk = message_key(t)
        mkeys.append(mk)
        msg_groups.setdefault(mk, []).append(pos)
        sess_groups.setdefault(mk[0], []).append(pos)

    # Compute group reductions once, without allocating small arrays per message.
    scores = base.tolist()
    prices = costs.tolist()
    pool_max = max(scores)
    for mk, grp in msg_groups.items():
        length = len(grp)
        if exchange_index is not None and mk in exchange_index._msg_by_key:
            length = len(exchange_index.messages[exchange_index._msg_by_key[mk]]["chunks"])
        peak = max(map(scores.__getitem__, grp))
        total = sum(map(prices.__getitem__, grp))
        for i, pos in enumerate(grp):
            out[pos, 6] = length
            ci = idx_list[pos]
            if exchange_index is not None and ci < len(exchange_index.chunk_rel_pos):
                out[pos, 7] = exchange_index.chunk_rel_pos[ci]
            else:
                out[pos, 7] = i / max(1, len(grp) - 1)
            out[pos, 8] = total
            out[pos, 9] = peak - scores[pos]
    if geometry is not None:
        out[:, 6:8] = geometry[idx_list]
    out[:, 6] = np.log1p(out[:, 6].astype(np.float64))
    out[:, 8] = np.log1p(out[:, 8].astype(np.float64)) / 6.0

    # Only the winning speaker needs the runner-up. Avoid rescanning a
    # long session for every candidate, including named multi-party chats.
    for grp in sess_groups.values():
        best = max(grp, key=scores.__getitem__)
        winner = speakers[best]
        other = max((scores[i] for i in grp if speakers[i] != winner), default=None)
        for k, pos in enumerate(grp):
            left = scores[grp[k - 1]] if k else -np.inf
            right = scores[grp[k + 1]] if k + 1 < len(grp) else -np.inf
            out[pos, 17] = max(left, right) - pool_max if len(grp) > 1 else -5.0
            diff = other if speakers[pos] == winner else scores[best]
            out[pos, 18] = diff - pool_max if diff is not None else -5.0

    # Budget geometry from detached base_logits (exact greedy pack boundary)
    order = np.argsort(-base.astype(np.float64), kind="stable")
    cum_higher = np.zeros(n, dtype=np.float32)
    running = 0.0
    for j in order.tolist():
        cum_higher[j] = running
        running += float(costs[j])
    ordinary = pack(base, [int(c) for c in costs.tolist()], budget)
    boundary_logit = float(min(base[j] for j in ordinary)) if ordinary else float(base.max())

    sig_map = signals or {}
    for pos, ci in enumerate(idx_list):
        role = roles[pos]
        mk = mkeys[pos]
        # Speaker (0..5)
        out[pos, 0] = 1.0 if role == "user" else 0.0
        out[pos, 1] = 1.0 if role == "assistant" else 0.0
        out[pos, 2] = 1.0 if role == "other" else 0.0
        out[pos, 3] = float(feats[pos, 8]) if feats.shape[1] > 8 else 0.0
        out[pos, 4] = q_fp
        out[pos, 5] = q_sp
        # Exchange (10..16)
        if ci in sig_map:
            out[pos, 10:17] = sig_map[ci]
        else:
            out[pos, 10] = 1.0  # orig_member
            out[pos, 11] = 0.0  # is_injected
            out[pos, 12] = 0.0  # exch_rank
            out[pos, 13] = float(feats[pos, 0])  # dense_cos fallback
            out[pos, 14] = float(feats[pos, 1])  # bm25_minmax fallback
            out[pos, 15] = 0.0  # backlink
            out[pos, 16] = float(feats[pos, 11]) if feats.shape[1] > 11 else 0.0  # context_dense fallback
        # Context (17..19)
        out[pos, 19] = float(feats[pos, 12]) if feats.shape[1] > 12 else 0.0
        # Budget (20..23)
        out[pos, 20] = float(costs[pos]) / float(budget)
        out[pos, 21] = min(4.0, float(cum_higher[pos]) / float(budget))
        out[pos, 22] = max(-4.0, (float(budget) - float(cum_higher[pos])) / float(budget))
        out[pos, 23] = float(base[pos] - boundary_logit)
    return out

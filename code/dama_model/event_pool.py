"""Experimental event retrieval using message vectors and short local context."""
import re
from collections import Counter

import numpy as np

from .exchange import message_key
from .hybrid import SparseIndex, _top, tokenize

BROAD = re.compile(r"\b(?:order|chronolog\w*|summari[sz]\w*|over time|progress\w*|"
                   r"sequence|timeline|throughout|evolv\w*|how many|between|before|after)\b", re.I)


class EventPool:
    """Immutable history snapshot. Use one vector per source message regardless of chunk count."""
    def __init__(self, turns, vectors):
        if len(turns) != len(vectors):
            raise ValueError("Mismatched turn and vector counts")
        groups = {}
        self.owner = []
        self.days = []
        self.sessions = []
        self.chunks = []
        for i, turn in enumerate(turns):
            key = message_key(turn)
            if key not in groups:
                groups[key] = len(groups)
                self.days.append(turn.get("date") or key[0])
                self.sessions.append(key[0])
                self.chunks.append([])
            self.owner.append(groups[key])
            self.chunks[groups[key]].append(i)
        self.vectors = vectors
        self.sparse = SparseIndex()
        self.sparse.add(" ".join(turns[i]["text"] for i in group) for group in self.chunks)
        self.centers = np.zeros((len(groups), vectors.shape[1]), dtype=np.float32)
        np.add.at(self.centers, np.asarray(self.owner, dtype=int), vectors)
        self.centers /= np.maximum(np.linalg.norm(self.centers, axis=1, keepdims=True), 1e-9)

    def expand(self, query, vector, pool, prior, *, spread=False, limit=48):
        """Protect the top 64 and replace only redundant chunks of represented messages."""
        base = list(map(int, pool))
        if len(base) <= 64 or limit <= 0 or not BROAD.search(query):
            return base
        if not tokenize(query):
            return base
        order = np.argsort(-np.asarray(prior, dtype=float), kind="stable")
        seen = set()
        redundant = []
        for rank, j in enumerate(order):
            mid = self.owner[base[j]]
            if rank >= 64 and mid in seen:
                redundant.append(j)
            seen.add(mid)
        if not redundant:
            return base
        dense = self.centers @ vector
        bm = self.sparse.bm25(query)
        score = np.zeros(len(dense))
        for ranking in (_top(dense, 256), _top(bm, 128, positive=True)):
            score[ranking] += 1. / (32 + np.arange(len(ranking)))
        # Diffuse query relevance to adjacent messages without crossing a session boundary.
        local = score.copy()
        sessions = np.asarray(self.sessions)
        for offset, weight in ((1, .45), (2, .20)):
            same = sessions[offset:] == sessions[:-offset]
            local[offset:] += weight * same * score[:-offset]
            local[:-offset] += weight * same * score[offset:]
        counts = Counter()
        for mid in _top(local, len(local), positive=True):
            day = self.days[mid]
            if mid in seen or (spread and counts[day] >= 2):
                continue
            group = self.chunks[mid]
            best = group[0] if len(group) == 1 else group[int(np.argmax(self.vectors[group] @ vector))]
            base[redundant.pop()] = best
            counts[day] += 1
            if not redundant or sum(counts.values()) >= limit:
                break
        return base

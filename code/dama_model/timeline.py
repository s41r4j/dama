"""Experimental timeline packets for questions about what the asker raised over time.

"In what order did I bring up X?" needs many short statements by the asker, spread over sessions. Relevance
ranking of the mixed pool spends the budget on a few assistant passages instead. This route reads only the
question text, ranks the asker's own messages across the whole history and packs one chunk per message.
It uses the existing dense and BM25 indexes and no token encoder, so it has no scorer deadline to miss.
"""
import re

import numpy as np

from .exchange import message_key, speaker_role
from .hybrid import SparseIndex, _top

_ORDER = re.compile(r"\b(?:in (?:chronological |the )?(?:order|sequence)|(?:the|what) (?:order|sequence)|"
                    r"chronological(?:ly)?|timeline)\b", re.I)
_RAISED = (r"(?:brought up|bring up|mention(?:ed)?|discuss(?:ed)?|raised?|talked? about|asked?(?: you)?(?: about)?|"
           r"shared?|told you|described?|covered)")
_SELF = re.compile(rf"\b(?:I(?:'ve| have| had| first)?(?: \w+)?? {_RAISED}|did I(?: \w+)?? {_RAISED}|"
                   r"my (?:\w+ ){0,2}?(?:discussions?|conversations?|chats?|questions?|focus|concerns?))\b", re.I)
_BREADTH = re.compile(r"\b(?:different|various|aspects?|topics?|things|subjects?|types? of|kinds? of|throughout|across|"
                      r"evolv\w*|progress(?:ed)?|develop(?:ed)?|discussions|conversations|chats|questions|concerns)\b", re.I)
_COUNT = re.compile(r"\bhow (?:many|much|long|often)\b", re.I)
# Request wording that would otherwise match every message about a conversation.
_BOILERPLATE = re.compile(
    r"\b(?:can|could|would) you\b|\b(?:please|list|walk me through|tell me|give me|show me)\b|"
    r"\b(?:the|what) (?:order|sequence) (?:in which|that|of)\b|\bin (?:what|which) (?:order|sequence)\b|"
    rf"\b(?:did )?I(?:'ve| have| had)?(?: \w+)?? {_RAISED}\b|\b(?:different|various) (?:aspects|topics|things|types)(?: of| related to)?\b|"
    r"\b(?:throughout|across|during|over|in) (?:all )?(?:of )?our (?:\w+ )?(?:conversations?|chats?|discussions?)\b|"
    r"\bin (?:chronological |the )?(?:order|sequence)\b|\(?\bmention (?:only|\d+)\b.*$|\(\s*\d+ items?.*$|"
    r"\bhow did my (?:discussions?|conversations?|chats?|focus)(?: (?:about|on))?\b|\b(?:progress|evolve|develop)\b", re.I | re.S)


def is_timeline(question: str) -> bool:
    """The asker wants several of their own statements in order. Precision first: anything unclear is not routed."""
    return bool(_ORDER.search(question) and _SELF.search(question) and _BREADTH.search(question)
                and not _COUNT.search(question))


def topic(question: str) -> str:
    """The question without request wording; the question itself if almost nothing is left."""
    t = re.sub(r"\s+", " ", _BOILERPLATE.sub(" ", question)).strip(" ,.?!:;()")
    return t if len(t.split()) >= 2 else question


class TimelineIndex:
    """Immutable snapshot of the asker's messages. Reuses the store's vectors and token counts."""
    def __init__(self, turns, vectors, cost, *, balance: float = 0.5, first_chunk: bool = True):
        if not len(turns) == len(vectors) == len(cost):
            raise ValueError("Mismatched turn, vector and cost counts")
        self.n, self.balance, self.first_chunk = len(turns), balance, first_chunk
        groups = {}
        for i, t in enumerate(turns):
            if speaker_role(t.get("speaker")) == "user":
                groups.setdefault(message_key(t), []).append(i)
        self.chunks = [np.asarray(g, dtype=np.int64) for g in groups.values()]
        self.flat = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.int64)
        self.starts = np.cumsum([0] + [len(g) for g in self.chunks[:-1]]) if self.chunks else np.zeros(0, np.int64)
        self.sessions = [key[0] for key in groups]
        self.vectors = np.asarray(vectors)[self.flat]
        self.cost = cost
        self.sparse = SparseIndex()
        self.sparse.add(" ".join(turns[i]["text"] for i in g) for g in self.chunks)

    def select(self, question: str, qvec, budget: int) -> list[int]:
        """Turn indices in time order, at most one chunk per message and `budget` tokens in total."""
        if not len(self.chunks):
            return []
        sim = self.vectors @ np.asarray(qvec, dtype=np.float32)
        dense = np.maximum.reduceat(sim, self.starts)
        score = np.zeros(len(self.chunks))
        for ranking in (_top(dense, len(dense)), _top(self.sparse.bm25(topic(question)), 128, positive=True)):
            score[ranking] += 1.0 / (32 + np.arange(len(ranking)))
        queues = {}
        for m in np.argsort(-score, kind="stable").tolist():
            queues.setdefault(self.sessions[m], []).append(m)
        taken, at, out, used = dict.fromkeys(queues, 0), dict.fromkeys(queues, 0), [], 0
        while at:
            s = max(at, key=lambda k: score[queues[k][at[k]]] / (1 + self.balance * taken[k]) ** 0.5)
            m = queues[s][at[s]]
            g = self.chunks[m]
            i = int(g[0] if self.first_chunk else g[int(np.argmax(sim[self.starts[m]:self.starts[m] + len(g)]))])
            if used + self.cost[i] <= budget:
                out.append(i); used += self.cost[i]; taken[s] += 1
            at[s] += 1
            if at[s] == len(queues[s]):
                del at[s]
        return sorted(out)

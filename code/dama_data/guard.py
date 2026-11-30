"""Leakage guard: training text must not repeat benchmark text.

Guard(benchmark_texts) remembers every run of `n` consecutive words of the benchmark texts (hashed). overlap(text) is
the share of a text's n-word runs found there. A text counts as leaked when at least `min_hits` of its runs match AND
they are at least `threshold` of all its runs: one shared stock phrase ("thank you so much for being there for me")
is not a copy, but half a turn repeated word for word is. (First M1 generation run, 2026-11-11: with one matching run
enough, 0.3% of Conversation Chronicles lines were flagged against LoCoMo - both are LLM-written small talk.)
"""
from __future__ import annotations
import hashlib
import re

_WORD = re.compile(r"[a-z0-9']+")


def _grams(text: str, n: int):
    w = _WORD.findall(text.lower())
    for i in range(len(w) - n + 1):
        yield hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest()


class Guard:
    def __init__(self, texts=(), n: int = 8):
        self.n, self.seen = n, set()
        self.add(texts)

    def add(self, texts):
        for t in texts:
            self.seen.update(_grams(t, self.n))

    def overlap(self, text: str) -> float:
        g = list(_grams(text, self.n))
        return sum(x in self.seen for x in g) / len(g) if g else 0.0

    def hits(self, text: str) -> tuple[int, int]:
        """(matching runs, all runs) of a text."""
        g = list(_grams(text, self.n))
        return sum(x in self.seen for x in g), len(g)

    def leaked(self, texts, threshold: float = 0.5, min_hits: int = 3) -> list[int]:
        """Indices of the texts with at least `min_hits` matching runs that make up at least `threshold` of their runs."""
        out = []
        for i, t in enumerate(texts):
            h, n = self.hits(t)
            if h >= min_hits and h >= threshold * n:
                out.append(i)
        return out

    def check(self, texts, threshold: float = 0.5, min_hits: int = 3, max_share: float = 0.0):
        bad = self.leaked(texts, threshold, min_hits)
        if len(bad) > max_share * max(1, len(texts)):
            raise ValueError(f"{len(bad)} of {len(texts)} training texts overlap benchmark text (first index {bad[0]})")
        return bad

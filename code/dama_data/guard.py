"""Leakage guard: training text must not repeat benchmark text.

Guard(benchmark_texts) remembers every run of `n` consecutive words of the benchmark texts (hashed). overlap(text) is
the share of a text's n-word runs found there; check() raises when a training text shares too much. Eight-word runs
are long enough that ordinary phrases ("how have you been doing lately") almost never match by chance.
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

    def leaked(self, texts, threshold: float = 0.2) -> list[int]:
        """Indices of the texts whose overlap is at least `threshold`."""
        return [i for i, t in enumerate(texts) if self.overlap(t) >= threshold]

    def check(self, texts, threshold: float = 0.2, max_share: float = 0.0):
        bad = self.leaked(texts, threshold)
        if len(bad) > max_share * max(1, len(texts)):
            raise ValueError(f"{len(bad)} of {len(texts)} training texts overlap benchmark text (first index {bad[0]})")
        return bad

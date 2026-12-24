"""Development-only second lookup. Inputs exclude question types and labels."""
from collections import Counter
from math import log
import re

from dama_model.hybrid import tokenize
from dama_model.memory import render_packet_lines, ntok, compact_packet_ids

SIGNAL = re.compile(r"\b(?:I (?:prefer|like|love|hate|avoid|dislike|always|never|want you to)|"
                    r"my (?:favorite|preferred)|please (?:always|never|remember)|from now on|"
                    r"whenever|make sure (?:you|to)|keep in mind|do not|don't forget)\b", re.I)
GENERIC = set("please thanks thank about tell give help like want need know some could would also make more time really just".split())


def terms(s):
    return {w for w in tokenize(s) if len(w) >= 3 and w not in GENERIC}


class Directives:
    def __init__(self, turns):
        self.by = {t["dia"]: t for t in turns}
        self.words = {k: terms(t["text"]) for k, t in self.by.items()}
        df = Counter(w for words in self.words.values() for w in words)
        self.weight = {w: log((1 + len(turns))/(1 + n)) for w, n in df.items()}
        self.candidates = [k for k, t in self.by.items()
                           if t["speaker"].casefold() == "user" and SIGNAL.search(t["text"])]

    def recover(self, question, ids):
        query = terms(question)
        def rank(k):
            match = self.words[k] & query
            return (sum(self.weight[w] for w in sorted(match)) if len(match) >= 2 else 0,
                    self.by[k]["i"])
        best = max(self.candidates, key=rank, default=None)
        if best is None or rank(best)[0] == 0 or best.split(":")[0] in {k.split(":")[0] for k in ids}:
            return None
        keep = set(ids) | {best}
        # A single displaced assistant chunk must carry no topical overlap.
        drops = [k for k in ids if self.by[k]["speaker"].casefold() == "assistant"
                 and not self.words[k] & query]
        for drop in [None, *sorted(drops, key=lambda k: len(self.by[k]["text"]), reverse=True)]:
            pick = sorted(keep - {drop}, key=lambda k: self.by[k]["i"])
            lines = []
            text, cost = render_packet_lines(self.by, pick, rendered_lines=lines)
            if cost <= 1500:
                text, size = compact_packet_ids(lines, pick, 1500, text, ntok(text))
                if size <= 1500:
                    return pick, text
        return None

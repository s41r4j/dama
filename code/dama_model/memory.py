"""DamaMemory: the working DAMA model in one object. Add a conversation, ask a question, get a packet or an answer.

It runs exactly the pipeline the benchmark runs measured (LoCoMo / LongMemEval dev end to end, BEAM dev), with no
experiment code:

  lines      one per turn, "[m:<id>] (<date>) <speaker>: <text>"           (experiments/v2 v2lib.render)
  dense key  start of the previous turn of the same session + "speaker: text", bge-small-en-v1.5   (v2lib.key_texts)
  pool       HybridReader union pool: dense 256, BM25 32, entity 16, features v2                    (v2lib.POOL)
  read cap   best reciprocal-rank first until 14,000 tokens, a line counting at most 200            (contract.read_cap)
  selector   DAMA-M (synth_ua) keep-probabilities on the capped lines, read in date order           (contract)
  packet     best score first within 1,500 tokens (metrics.pack), shown in date order, with time notes
  answer     reader prompt P4 (notes, then one "ANSWER:" line)                                       (dama_v5 / v2b)

Token counts are tiktoken o200k_base (+1 per line), as in every run. The benchmark outputs that this reproduces are
checked by tests/test_memory.py (rules) and experiments/dama_release_2026-11-27 (saved e2e packets, T4 timing).
Command line: python -m dama_model ask|chat HISTORY ... (see __main__.py).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from dama_model.contract import LINE_CAP, POOL_CAP, full_scores, read_cap, strip_id
from dama_model.metrics import pack

EMBED_ID = "BAAI/bge-small-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
POOL = {"dense_k": 256, "bm25_k": 32, "entity_k": 16}
BUDGET = 1500
PACKET_HEAD = "MEMORY LINES (exact words, by date):\n"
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


def render(t: dict, time_notes: bool = False) -> str:
    from dama_agent.timeparse import annotate
    text = annotate(t["text"], t["date_raw"]) if time_notes else t["text"]
    return f"[m:{t['dia']}] ({t['date']}) {t['speaker']}: {text}"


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


@dataclass
class DamaMemory:
    """One memory space (a conversation, a user). encode_docs / encode_query: list[str] -> (n, d) L2-normalised
    vectors (the query side adds BGE_PREFIX itself). selector: items -> (keep-probabilities, evidence-present
    probability), e.g. `SelectorModel.score_many(items, with_window=True)`; None = the pool's own order (rrf)."""
    encode_docs: object
    encode_query: object
    selector: object = None
    budget: int = BUDGET
    pool_cap: int = POOL_CAP
    line_cap: int = LINE_CAP
    score_decimals: int | None = 5   # the runs packed scores read back from train.py --score, rounded to 5 decimals;
    #                                  ties in the near-zero tail then keep date order (2026-11-27, release runs rel1-rel3)
    turns: list = field(default_factory=list)
    _reader: object = None

    @classmethod
    def load(cls, selector_dir=None, device=None, **kw):
        """The released model: bge-small-en-v1.5 for the pool and the DAMA-M selector saved in `selector_dir`."""
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(EMBED_ID, device=device)
        docs = lambda xs: emb.encode(list(xs), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
        query = lambda xs: emb.encode([BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True)
        sel = None
        if selector_dir is not None:
            from dama_model.selector import SelectorModel
            model = SelectorModel.load(selector_dir, device=device)
            sel = lambda items: model.score_many(items, with_window=True)
        return cls(docs, query, sel, **kw)

    # ------------------------------------------------------------------ write
    def add(self, turns):
        """Append turns (Turn objects or dicts with session, date, speaker, text[, id, date_raw]) in time order.
        A turn without an id is named "<session>:<n>" (n counts that session's turns from 1)."""
        for t in turns:
            if isinstance(t, Turn):
                d = t.as_dict(len(self.turns))
            else:
                tid = t.get("dia", t.get("id"))
                if tid is None:
                    s = str(t["session"])
                    tid = f"{s}:{sum(1 for u in self.turns if str(u.get('session')) == s) + 1}"
                d = {**t, "i": len(self.turns), "dia": str(tid), "date_raw": t.get("date_raw", t["date"])}
            self.turns.append(d)
        self._reader = None                  # rebuilt on the next read (dense keys depend on the previous turn)

    def _build(self):
        from dama_agent.hybrid import HybridConfig, HybridReader
        r = HybridReader(self.encode_query, config=HybridConfig(**POOL, neighbours=0, budget_tokens=self.budget, rerank_n=0, features="v2"))
        r.add([render(t) for t in self.turns], self.encode_docs(key_texts(self.turns)), pair_texts=[pair_text(t) for t in self.turns],
              ntok=[ntok(render(t)) + 1 for t in self.turns], prev=prev_index(self.turns), speakers=[t["speaker"] for t in self.turns])
        self._reader = r

    # ------------------------------------------------------------------ read
    def lines(self, questions):
        """Per question: {"ids": chosen turn ids in date order, "evidence_p": the selector's evidence-present
        probability (None without a selector), "pool": pool size, "read": lines the selector read, "ms": time per
        stage in milliseconds (index = building the index after new turns; shared stages are split evenly)}."""
        t0 = time.perf_counter()
        built = self._reader is None
        if built:
            self._build()
        t1 = time.perf_counter()
        r, qs = self._reader, list(questions)
        qv = self.encode_query(qs)
        t2 = time.perf_counter()
        rows = []
        for q, v in zip(qs, qv):
            idx, feats, _ = r.pool(q, np.asarray(v, dtype=np.float32))
            o = np.argsort(idx, kind="stable")                       # date order: turns are stored in time order
            idx, rrf = idx[o], feats[o][:, 2].astype(float)
            cost = [int(r.ntok[int(i)]) for i in idx]
            cap = read_cap(rrf, cost, self.pool_cap, self.line_cap)
            rows.append({"q": q, "idx": idx, "rrf": rrf, "cost": cost, "cap": cap,
                         "items": (q, [strip_id(r.texts[int(i)]) for i in idx[cap]])})
        t3 = time.perf_counter()
        if self.selector is not None and rows:
            probs, win = self.selector([x["items"] for x in rows])
            if self.score_decimals is not None:
                probs = [np.array([round(float(v), self.score_decimals) for v in p]) for p in probs]
        else:
            probs, win = [None] * len(rows), [None] * len(rows)
        t4 = time.perf_counter()
        n = max(1, len(rows))
        picked = []
        for x, p in zip(rows, probs):
            s = x["rrf"] if p is None else full_scores(x["rrf"], x["cap"], p)
            picked.append(sorted(int(x["idx"][j]) for j in pack(s, x["cost"], self.budget)))
        t5 = time.perf_counter()
        ms = {"index": (t1 - t0) * 1000 if built else 0.0, "embed_query": (t2 - t1) * 1000 / n,
              "pool": (t3 - t2) * 1000 / n, "select": (t4 - t3) * 1000 / n, "pack": (t5 - t4) * 1000 / n}
        return [{"ids": [self.turns[i]["dia"] for i in chosen], "evidence_p": None if w is None else float(w),
                 "pool": int(len(x["idx"])), "read": int(x["cap"].sum()), "ms": dict(ms)}
                for x, w, chosen in zip(rows, win, picked)]

    def packet(self, question: str) -> dict:
        """The memory packet for one question: its text (as the reader saw it in the runs) and the line ids."""
        got = self.lines([question])[0]
        by = {t["dia"]: t for t in self.turns}
        return {**got, "text": PACKET_HEAD + "\n".join(render(by[d], True) for d in got["ids"]),
                "tokens": sum(ntok(render(by[d])) + 1 for d in got["ids"])}

    def messages(self, question: str, style: str = "two_people", current_date: str | None = None, packet: dict | None = None):
        """Chat messages for the reader (P4). style: "two_people" (LoCoMo-like) or "assistant" (user + AI assistant)."""
        ctx = (packet or self.packet(question))["text"]
        date = f"CURRENT DATE: {current_date}\n" if style == "assistant" else ""
        user = f"MEMORY:\n{ctx}\n\n{date}QUESTION: {question}\nNOTES:"
        return [{"role": "system", "content": READER_RULES[style]}, {"role": "user", "content": user}]

    def ask(self, question: str, generate, style: str = "two_people", current_date: str | None = None) -> dict:
        """generate(messages, max_new) -> text (any chat LLM; the runs used Qwen3.5-9B, temperature 0, no thinking)."""
        pk = self.packet(question)
        raw = generate(self.messages(question, style, current_date, pk), READER_MAX_NEW[style])
        return {"answer": parse_answer(raw), "raw": raw, "packet": pk}

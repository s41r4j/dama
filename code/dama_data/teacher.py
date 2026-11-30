"""The teacher LLM writes questions about one episode of a history, each with the line numbers that answer it.

One call per episode. The teacher sees the episode's turns numbered 1..N with their dates and speakers and returns a
JSON list. parse_questions() keeps only items that are well-formed and pass cheap checks; nothing here calls a model.

Question kinds follow LoCoMo's categories, so the selector sees the same jobs it will get:
  single    one line holds the answer
  multi     two or three lines, from different sessions where possible
  temporal  "when": the answer is a date, taken from the date of the line that states it
  inference "would / likely": no line states the answer; the evidence lines are what it is inferred from
swap_person() makes LoCoMo-style unanswerable questions: the same question with the other speaker's name. Its evidence
stays the same, because the reader needs those lines to see that the other person did it.
"""
from __future__ import annotations
import json
import re

KINDS = ("single", "multi", "temporal", "inference")
PROMPT = """Below is part of a long conversation between {a} and {b}. Each line has a number, its date and its speaker.

{lines}

Write {n} questions that someone could ask months later to test memory of this conversation. Rules:
- Every question names {a} or {b} (never "the speaker", "he" or "she") and can be understood without seeing the lines.
- Ask about concrete things that were said: events, plans, choices, reasons, things owned, places, people, amounts.
- Do not ask about greetings or feelings in general, and do not ask anything that general knowledge could answer.
- Kinds to write: {kinds}.
  "single": one line holds the answer.
  "multi": the answer needs two or three lines; use lines with different dates when you can.
  "temporal": a "when" question whose answer is a date; give the date of the line that states the event.
  "inference": a "would" or "is it likely" question that no line answers directly; the evidence is the lines it follows from.
- "ev" lists the numbers of the lines needed to answer, and nothing else. At most 4 numbers.
- "a" is a short answer (at most 15 words).

Reply with only a JSON list, one object per question:
[{{"kind": "single", "q": "...", "a": "...", "ev": [3]}}, ...]"""
_WORD = re.compile(r"[a-z0-9']+")
_STOP = set("a an the and or but if of to in on at for with by from is are was were be been being do does did have has had "
            "i you he she it we they me my your his her its our their this that these those what when where who whom which why "
            "how would could should will can may might not no yes as so than then there here about into over after before".split())


def episode_lines(history, episode: int):
    """[(number, turn)] for the turns of one episode, numbered from 1."""
    return list(enumerate([t for t in history["turns"] if t["episode"] == episode], 1))


def build_prompt(history, episode: int, n: int = 5, kinds=("single", "single", "multi", "temporal", "inference")) -> str:
    a, b = history["speakers"]
    lines = "\n".join(f"[{k}] ({t['date']}) {t['speaker']}: {t['text']}" for k, t in episode_lines(history, episode))
    return PROMPT.format(a=a, b=b, lines=lines, n=n, kinds=", ".join(kinds[:n]))


def _content(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def parse_questions(output: str, history, episode: int) -> list[dict]:
    """Valid items of the teacher's reply as {"kind", "question", "answer", "evidence": [dia, ...]}. An item is dropped
    if it is malformed, names neither speaker, cites a line that does not exist or more than 4 lines, or shares no
    content word between its question + answer and its evidence lines (a sign of a wrong citation)."""
    m = re.search(r"\[.*\]", output or "", flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except Exception:
        return []
    by = dict(episode_lines(history, episode))
    a, b = history["speakers"]
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        q, ans, kind, ev = str(it.get("q", "")).strip(), str(it.get("a", "")).strip(), str(it.get("kind", "")).strip().lower(), it.get("ev")
        if kind not in KINDS or not (12 <= len(q) <= 300) or not ans or not isinstance(ev, list) or not (1 <= len(ev) <= 4):
            continue
        try:
            nums = sorted({int(x) for x in ev})
        except Exception:
            continue
        if any(x not in by for x in nums) or q.lower() in seen:
            continue
        if not (re.search(rf"\b{re.escape(a)}\b", q) or re.search(rf"\b{re.escape(b)}\b", q)):
            continue
        ev_text = " ".join(by[x]["text"] for x in nums)
        if kind != "inference" and not (_content(q + " " + ans) & _content(ev_text)):
            continue
        seen.add(q.lower())
        out.append({"kind": kind, "question": q, "answer": ans, "evidence": [by[x]["dia"] for x in nums]})
    return out


# ------------------------------------------------------------------ user-assistant histories (WildChat, run M6)
UA_KINDS = ("user_fact", "assistant_fact", "temporal", "multi")
UA_PROMPT = """Below is one past conversation between a user and an AI assistant. Each line has a number, its date and its speaker.

{lines}

Months later the same user asks the assistant questions that test whether it remembers this conversation. Write {n}
such questions. Rules:
- Write them as the user would, in the first person: "I", "my", "me" for the user and "you" for the assistant.
- Each question must be understandable on its own, without seeing the lines, and must name the topic (for example
  "the cover letter for my nursing job", not "the letter").
- Ask about concrete details: what the user said about themselves, their work, plans or preferences; or a specific
  name, number, step, title, recommendation or fact the assistant gave.
- Do not ask anything that general knowledge could answer without this conversation.
- Kinds to write: {kinds}.
  "user_fact": one line where the user states the answer.
  "assistant_fact": one line where the assistant states the answer.
  "temporal": a "when did I ..." question; the answer is the date of the line that holds the event.
  "multi": the answer needs two or three lines.
- "ev" lists the numbers of the lines needed to answer, and nothing else. At most 4 numbers.
- "a" is a short answer (at most 15 words).

Reply with only a JSON list, one object per question:
[{{"kind": "assistant_fact", "q": "...", "a": "...", "ev": [3]}}, ...]"""
_PERSON = re.compile(r"\b(I|my|me|mine|you|your|we|our)\b", re.I)


def build_ua_prompt(history, episode: int, n: int = 4, kinds=("assistant_fact", "user_fact", "multi", "temporal")) -> str:
    lines = "\n".join(f"[{k}] ({t['date']}) {t['speaker']}: {t['text']}" for k, t in episode_lines(history, episode))
    return UA_PROMPT.format(lines=lines, n=n, kinds=", ".join(kinds[:n]))


def parse_ua_questions(output: str, history, episode: int) -> list[dict]:
    """parse_questions' rules for user-assistant questions: the speaker-name check becomes a first/second-person check."""
    m = re.search(r"\[.*\]", output or "", flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except Exception:
        return []
    by = dict(episode_lines(history, episode))
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        q, ans, kind, ev = str(it.get("q", "")).strip(), str(it.get("a", "")).strip(), str(it.get("kind", "")).strip().lower(), it.get("ev")
        if kind not in UA_KINDS or not (12 <= len(q) <= 300) or not ans or not isinstance(ev, list) or not (1 <= len(ev) <= 4):
            continue
        try:
            nums = sorted({int(x) for x in ev})
        except Exception:
            continue
        if any(x not in by for x in nums) or q.lower() in seen or not _PERSON.search(q):
            continue
        if not (_content(q + " " + ans) & _content(" ".join(by[x]["text"] for x in nums))):
            continue
        seen.add(q.lower())
        out.append({"kind": kind, "question": q, "answer": ans, "evidence": [by[x]["dia"] for x in nums]})
    return out


def swap_person(item, speakers):
    """The LoCoMo-style unanswerable twin: the other speaker's name in the question. None if the question names both
    speakers or neither."""
    a, b = speakers
    has_a, has_b = (bool(re.search(rf"\b{re.escape(n)}\b", item["question"])) for n in (a, b))
    if has_a == has_b:
        return None
    old, new = (a, b) if has_a else (b, a)
    return {**item, "kind": "swapped", "question": re.sub(rf"\b{re.escape(old)}\b", new, item["question"]), "answer": "Not mentioned in the conversation."}


# ---------------------------------------------- duplicate lines (audit 2026-11-16: 16% of M6's questions affected)
def expand_evidence(history, evidence, min_chars: int = 40) -> list[str]:
    """`evidence` plus every other line of the history with the same text (stripped, at least `min_chars` long), so an
    identical copy is not a negative. WildChat users often re-ask the same prompt in a later conversation.
    For pool statistics ("missing", "all evidence in pool") keep using the original evidence: an expanded copy that
    is not in the pool does not make the question unanswerable."""
    by_text = {}
    for t in history["turns"]:
        by_text.setdefault(t["text"].strip(), []).append(t["dia"])
    text = {t["dia"]: t["text"].strip() for t in history["turns"]}
    out = list(evidence)
    for d in evidence:
        s = text.get(d, "")
        if len(s) >= min_chars:
            out += [x for x in by_text[s] if x not in out]
    return out


def date_ambiguous(history, evidence, min_chars: int = 40) -> bool:
    """True if an evidence line has an identical copy on another date (a "when" question about it has two answers)."""
    date = {t["dia"]: t["date"] for t in history["turns"]}
    return len({date[d] for d in expand_evidence(history, evidence, min_chars)}) > len({date[d] for d in evidence})

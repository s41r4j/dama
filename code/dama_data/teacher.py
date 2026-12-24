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

from dama_data.guard import Guard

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


# --------------------------------------------------------- v2 cross-session & cue-trigger user-assistant generator
UA_V2_KINDS = ("cross_update", "cue_preference", "standing_instruction", "multi_session", "temporal_delta", "counterfactual")
UA_V2_PROMPT = """Below are turns from multiple dated past conversations (episodes) between a user and an AI assistant. Each line has a number, its episode, its date and its speaker: [k] (ep=<ep>, <date>) <speaker>: <text>.

{lines}

Months later the same user asks the assistant questions that test long-term memory across these conversations. Write {n}
realistic user questions. Rules:
- Write them as the user would, in first/second person ("I", "my", "me" for the user and "you", "your" for the assistant).
- Each question must be understandable on its own, without seeing the lines.
- Do not ask anything that general knowledge could answer without these conversations.
- Kinds to write: {kinds}.
  "cross_update": a fact or plan changed across episodes; "ev" must include BOTH the old and new lines from at least 2 different episodes.
  "cue_preference": an implicit recommendation or advice question (e.g. asking for a gift, activity, media, or restaurant) whose wording avoids repeating the exact keywords of the user's earlier stated preference; "ev" includes the user turn stating that preference.
  "standing_instruction": an ongoing user constraint, rule, or preference (from a user turn) that the assistant must obey later.
  "multi_session": requires combining 2 to 6 facts across at least 2 different episodes.
  "temporal_delta": asks "how long between ..." or "how many days/months since ..."; "ev" spans at least 2 different episodes with dates.
  "counterfactual": a preference or fact stated by a friend, quoted, or retracted by the user, testing speaker or status attribution.
- "ev" lists 1 to 6 line numbers needed to answer, and nothing else.
- "a" is a short answer (at most 20 words).

Reply with only a JSON list, one object per question:
[{{"kind": "cross_update", "q": "...", "a": "...", "ev": [2, 9]}}, ...]"""

TWO_PERSON_V2_KINDS = ("cross_update", "multi_session", "temporal_delta", "counterfactual")
TWO_PERSON_V2_PROMPT = """Below are dated episodes of a long conversation between {a} and {b}.
Each line shows its number, episode, date and speaker.

{lines}

Write {n} questions that test memory across episodes of this dialogue.
- Name {a} or {b} in each question and make the question understandable on its own.
- Ask about concrete events, plans, choices or preferences established in the dialogue.
- Use these kinds: {kinds}.
  "cross_update": ask about a changed fact or plan, citing both the old and new statements.
  "multi_session": ask for details that have to be combined across episodes.
  "temporal_delta": ask how much time elapsed between events on different dates.
  "counterfactual": test which person held a preference or whether a statement still holds, citing the lines that resolve the attribution.
- "ev" lists 2 to 6 line numbers needed to verify the answer across at least two episodes.
- "a" is a short answer (at most 20 words).

Reply with only a JSON list:
[{{"kind": "cross_update", "q": "...", "a": "...", "ev": [2, 9]}}, ...]"""


def multi_episode_lines(history, episodes: list[int]) -> list[tuple[int, dict]]:
    """[(number, turn)] for turns in `history["turns"]` whose episode is in `episodes`, in chronological order, numbered 1..M."""
    ep_set = set(episodes)
    return list(enumerate([t for t in history["turns"] if t["episode"] in ep_set], 1))


def _render_multi_episode_lines(history, episodes: list[int]) -> str:
    return "\n".join(
        f"[{k}] (ep={t['episode']}, {t['date']}) {t['speaker']}: {t['text']}"
        for k, t in multi_episode_lines(history, episodes)
    )


def is_single_user_history(history: dict) -> bool:
    """Check the user count and single-user marker when present."""
    users = history.get("users")
    return (users is None or int(users) <= 1) and history.get("single_user") is not False


def is_user_assistant_history(history: dict) -> bool:
    """Accept histories declaring the user role or omitting speaker metadata."""
    return "speakers" not in history or "user" in {s.casefold() for s in history["speakers"]}


def build_ua_v2_prompt(history, episodes: list[int], n: int = 6, kinds=UA_V2_KINDS,
                       *, allow_mixed: bool = False) -> str:
    if not allow_mixed and not is_single_user_history(history):
        raise ValueError("Refusing mixed-user history for UA v2 prompt; pass single-user history or allow_mixed=True")
    if not is_user_assistant_history(history):
        raise ValueError("UA v2 prompt requires user-assistant turns; use build_two_person_v2_prompt for named dialogues")
    lines = _render_multi_episode_lines(history, episodes)
    return UA_V2_PROMPT.format(lines=lines, n=n, kinds=", ".join(kinds[:n]))


def build_two_person_v2_prompt(history, episodes: list[int], n: int = 6, kinds=TWO_PERSON_V2_KINDS) -> str:
    """Build the cross-episode prompt for a named two-person dialogue."""
    a, b = history["speakers"]
    lines = _render_multi_episode_lines(history, episodes)
    return TWO_PERSON_V2_PROMPT.format(a=a, b=b, lines=lines, n=n, kinds=", ".join(kinds[:n]))


def parse_ua_v2_questions(output: str, history, episodes: list[int], *, max_answer_words: int = 30) -> list[dict]:
    """Validate v2 cross-session & cue-trigger user-assistant teacher items."""
    return _parse_v2_questions(output, history, episodes, UA_V2_KINDS, _PERSON, max_answer_words)


def parse_two_person_v2_questions(output: str, history, episodes: list[int],
                                  *, max_answer_words: int = 30) -> list[dict]:
    """Validate named-dialogue questions and require evidence from multiple episodes."""
    a, b = history["speakers"]
    person = re.compile(rf"\b(?:{re.escape(a)}|{re.escape(b)})\b", re.I)
    return _parse_v2_questions(output, history, episodes, TWO_PERSON_V2_KINDS, person, max_answer_words,
                               all_multi_episode=True)


def _parse_v2_questions(output, history, episodes, kinds, person, max_answer_words, *, all_multi_episode=False):
    m = re.search(r"\[.*\]", output or "", flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    by = dict(multi_episode_lines(history, episodes))
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        q = str(it.get("q", "")).strip()
        answer = it.get("a")
        ans = "" if answer is None else str(answer).strip()
        kind = str(it.get("kind", "")).strip().lower()
        ev = it.get("ev")
        if kind not in kinds or not (12 <= len(q) <= 300) or not (1 <= len(ans.split()) <= max_answer_words):
            continue
        if not isinstance(ev, list) or not (1 <= len(ev) <= 6):
            continue
        try:
            nums = sorted({int(x) for x in ev})
        except (TypeError, ValueError, OverflowError):
            continue
        if any(x not in by for x in nums) or q.lower() in seen or not person.search(q):
            continue
        turns = [by[x] for x in nums]
        needs_multi_episode = all_multi_episode or kind in ("cross_update", "multi_session", "temporal_delta")
        if needs_multi_episode and len({t["episode"] for t in turns}) < 2:
            continue
        if kind == "temporal_delta":
            dates = {str(t["date"]).strip() for t in turns if t.get("date")}
            dates.discard("")
            if len(dates) < 2:
                continue
        if kind in ("cue_preference", "standing_instruction") and not any(t["speaker"].casefold() == "user" for t in turns):
            continue
        if kind == "cue_preference":
            q_toks = _content(q)
            ev_toks = _content(" ".join(t["text"] for t in turns))
            if len(q_toks) >= 4 and len(q_toks & ev_toks) / len(q_toks) >= 0.6:
                continue
        elif kind not in ("standing_instruction", "counterfactual"):
            if not (_content(q + " " + ans) & _content(" ".join(t["text"] for t in turns))):
                continue
        seen.add(q.lower())
        out.append({"kind": kind, "question": q, "answer": ans, "evidence": [t["dia"] for t in turns]})
    return out


def dedup_qa(items: list[dict]) -> list[dict]:
    """Keep the first item for each question, ignoring case and whitespace differences."""
    seen, out = set(), []
    for item in items:
        key = " ".join(item["question"].casefold().split())
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def filter_v2_leakage(items: list[dict], benchmark_texts, min_run: int = 5,
                      min_matches: int = 1) -> tuple[list[dict], int]:
    """Return kept items and the count of items that share runs with benchmark text."""
    guard = Guard(benchmark_texts, n=min_run)
    kept = []
    for item in items:
        question = item["question"]
        combined = f"{question} {item['answer']}"
        if not guard.leaked((question, combined), threshold=0.0, min_hits=min_matches):
            kept.append(item)
    return kept, len(items) - len(kept)

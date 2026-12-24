"""BEAM adapter: data, memory lines, reader prompt and the benchmark's own scoring. Pure Python (no GPU, no LLM calls).

BEAM: Tavakoli et al., "Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs", ICLR 2026.
Data: Hugging Face `Mohammadta/BEAM` (CC BY-SA 4.0), pinned below by revision and SHA-256. Scoring follows the
authors' MIT-licensed code (github.com/mohammadtavakoli78/BEAM at b2da22e: src/evaluation/compute_metrics.py,
report_results.py, and the judge prompt `unified_llm_judge_base_prompt` in src/prompts.py, copied verbatim):
  - every question type except event ordering: the mean over the question's rubric items of a judge score in {0, 0.5, 1};
  - event ordering: tau_norm, (Kendall tau-b + 1) / 2 between the rubric's event list and the response's lines after
    aligning each response line to the first unused rubric event the judge calls the same (`llm_equivalence`);
  - a split's score: the mean over the ten types of the per-type mean.
Two deviations, both forced: the judges are open models (the authors used a GPT model through an API), and an
undefined tau (one ranking constant) counts as 0 instead of propagating NaN. Empty response lines are dropped before
event-ordering alignment (they cannot match an event).

Memory format for DAMA: every message becomes one or more lines of at most LINE_CHARS characters, cut at paragraph,
then sentence, then word boundaries (assistant messages average ~4,000 characters; the selector was trained on
lines the size of a chat turn). Every line keeps its message id, speaker and the date of its batch. The trailing
" ->-> b,n" generation marker of BEAM's user messages is removed for every arm.
"""
from __future__ import annotations
import ast
import hashlib
import json
import re
from pathlib import Path

REVISION = "3205395e897e7318c7b094ef4e6047b9b82dbb03"
FILES = {"100K": ("data/100K-00000-of-00001.parquet", "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace"),
         "500K": ("data/500K-00000-of-00001.parquet", "af05921c979355038e1761b7cde3d2dd713200dd3071b278de0200f6c7f30122"),
         "1M": ("data/1M-00000-of-00001.parquet", "41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533")}
TYPES = ["abstention", "contradiction_resolution", "event_ordering", "information_extraction", "instruction_following",
         "knowledge_update", "multi_session_reasoning", "preference_following", "summarization", "temporal_reasoning"]
LINE_CHARS = 320
SESSION_CHARS = 12000          # dmbm SummaryMemory reads at most this much of a session; summary sessions are cut to fit
MARK = re.compile(r"\s*->->\s*[^\n]*$")
MONTHS = {m: k for k, m in enumerate("January February March April May June July August September October November December".split(), 1)}


# ------------------------------------------------------------------------------------------------------------ data
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(split: str, dest_dir) -> Path:
    import urllib.request
    rel, want = FILES[split]
    p = Path(dest_dir) / f"beam_{split}.parquet"
    if not p.exists() or sha256(p) != want:
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/Mohammadta/BEAM/resolve/{REVISION}/{rel}", p)
    if sha256(p) != want:
        raise ValueError(f"BEAM {split}: file differs from the pinned SHA-256")
    return p


def load(path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(str(path)).to_pylist()


def fmt_anchor(a) -> str:
    """'March-15-2024' -> '15 March 2024' (the date format of DAMA's other benchmarks); anything else unchanged."""
    m = re.fullmatch(r"([A-Za-z]+)-(\d{1,2})-(\d{4})", (a or "").strip())
    return f"{int(m.group(2))} {m.group(1)} {m.group(3)}" if m and m.group(1) in MONTHS else (a or "")


def _pieces(text: str, n: int):
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= n:
            yield para; continue
        for sent in re.split(r"(?<=[.!?:])\s+|\n", para):
            sent = sent.strip()
            while len(sent) > n:                           # a long sentence or code line: cut at the last space before n
                cut = sent.rfind(" ", 0, n)
                cut = cut if cut > n // 2 else n
                yield sent[:cut].strip(); sent = sent[cut:].strip()
            if sent:
                yield sent


def chunks(text: str, n: int = LINE_CHARS) -> list[str]:
    """Consecutive pieces of `text`, each at most n characters, merged greedily (paragraph > sentence > word cuts)."""
    out = []
    for p in _pieces(text, n):
        if out and len(out[-1]) + 1 + len(p) <= n:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def clean(text: str) -> str:
    return MARK.sub("", text or "").strip()


def conversation(row: dict, split: str) -> dict:
    """One BEAM conversation -> {"hid", "messages" [{id, role, date, text, batch}], "turns" (memory lines)}."""
    hid = f"beam{split}:{row['conversation_id']}"
    msgs = []
    for b, batch in enumerate(row["chat"]):
        date = fmt_anchor(next((m["time_anchor"] for m in batch if m.get("time_anchor")), ""))
        for m in batch:
            msgs.append({"id": int(m["id"]), "role": m["role"], "date": date, "text": clean(m["content"]), "batch": b})
    turns = []
    for m in msgs:
        for k, c in enumerate(chunks(m["text"]) or [""]):
            turns.append({"i": len(turns), "dia": f"{m['id']}:{k}", "mid": m["id"], "date": m["date"], "date_raw": m["date"],
                          "speaker": m["role"], "text": c, "session": f"b{m['batch']}"})
    return {"hid": hid, "split": split, "cid": str(row["conversation_id"]), "messages": msgs, "turns": turns}


def _ids(x):
    """Message ids anywhere in a question's reference fields (ints, lists, dicts, or 'chat_id: 58' strings)."""
    if isinstance(x, bool):
        return set()
    if isinstance(x, int):
        return {x}
    if isinstance(x, str):
        return {int(v) for v in re.findall(r"chat_id:\s*(\d+)", x)}
    if isinstance(x, dict):
        return set().union(*(_ids(v) for v in x.values())) if x else set()
    if isinstance(x, (list, tuple)):
        return set().union(*(_ids(v) for v in x)) if x else set()
    return set()


def questions(row: dict, hid: str) -> list[dict]:
    pq = row["probing_questions"]
    pq = ast.literal_eval(pq) if isinstance(pq, str) else pq
    out = []
    for t in TYPES:
        for j, q in enumerate(pq.get(t, [])):
            ev = _ids(q.get("source_chat_ids")) or _ids(q.get("conversation_references")) or _ids(q.get("conversation_reference"))
            ideal = next((q[k] for k in ("answer", "ideal_answer", "ideal_response", "ideal_summary") if q.get(k)), "")
            out.append({"qid": f"{hid}:{t}:{j}", "hid": hid, "type": t, "j": j, "question": q["question"],
                        "rubric": [str(x) for x in q.get("rubric") or []], "ideal": str(ideal), "evidence": sorted(ev),
                        "difficulty": q.get("difficulty")})
    return out


def summary_sessions(conv: dict, limit: int = SESSION_CHARS) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Consecutive messages of one batch grouped into sessions of at most `limit` characters of 'speaker: text' (a longer
    message is a session alone), so the summary writer reads every message. -> [(session id, date, [(speaker, text)])]."""
    out, cur, size, last = [], [], 0, None
    for m in conv["messages"]:
        piece = len(m["role"]) + 2 + len(m["text"]) + 1
        if cur and (m["batch"] != last or size + piece > limit):
            out.append(cur); cur, size = [], 0
        cur.append(m); size += piece; last = m["batch"]
    if cur:
        out.append(cur)
    return [(f"{conv['hid']}:s{k}", s[0]["date"], [(m["role"], m["text"]) for m in s]) for k, s in enumerate(out)]


_TRACE = re.compile(r"^\s*(?:<think>|thinking process|thinking output|here'?s a thinking process)", re.I)
_REASONING = re.compile(r"^\s*(?:\*\*thinking|okay,? (?:so |let me|the user)|let me |the user (?:wants|is asking)|1\.\s+\*\*analy[sz]e)", re.I)


def is_thinking_trace(text: str) -> bool:
    """The unambiguous signature of a thinking trace in place of an answer (audit 2026-11-16: every BEAM summary of
    runs d100 / d500 / ua100 / ua500 began "Thinking Process: 1. **Analyze the Request:** ..."). Used to stop a run."""
    t = text or ""
    return bool(_TRACE.search(t)) or "**Analyze the Request" in t[:400]


def looks_like_reasoning(text: str) -> bool:
    """is_thinking_trace, or a broader opening ("Let me", "The user wants", ...) that a real summary of a
    user-assistant chat can also start with. Only counted and logged, never used to stop a run."""
    return is_thinking_trace(text) or bool(_REASONING.search(text or ""))


def window(lines: list[str], max_tokens: int, count) -> list[str]:
    """The most recent lines whose token count (count(line), plus 1 for the newline) fits in max_tokens, in date order."""
    keep, used = [], 0
    for x in reversed(lines):
        c = count(x) + 1
        if used + c > max_tokens:
            break
        keep.append(x); used += c
    return keep[::-1]


# ---------------------------------------------------------------------------------------------------------- reader
READER_SYSTEM = ("You are the assistant in a long, ongoing conversation with this user. MEMORY holds what you remember of "
                 "the earlier conversation (dated). Answer the user's new message as that assistant would, using MEMORY: "
                 "keep to any instructions and preferences the user gave earlier, use the latest information when facts "
                 "changed, point out contradictions, and say so when MEMORY does not contain the answer.")


def reader_messages(context: str, question: str, notes: bool = False):
    """Keep notes=False for primary BEAM comparisons (docs/ROADMAP.md §2.7).

    Use notes=True only for experimental sensitivity checks.
    """
    if not notes:
        user = f"MEMORY:\n{context}\n\nNOTE: Only provide the answer without any explanations. \nQuestion: {question}"
    else:
        user = (
            f"MEMORY:\n{context}\n\n"
            "First write `NOTES:` (under 180 words) checking: "
            "(1) any standing user instructions or preferences, "
            "(2) any state changes across dates where the latest date wins, "
            "(3) any explicit contradictions (quote both statements), and "
            "(4) step-by-step date calculations if relevant.\n"
            "Then write `ANSWER:` followed by the final reply (preserve multi-line items if event ordering).\n"
            f"Question: {question}"
        )
    return [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": user}]


def parse_beam_answer(text: str) -> str:
    """Strip thinking blocks and prefer the last line-start ANSWER: header."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    matches = list(re.finditer(r"(?m)^[^\S\n]*ANSWER:", t))
    if not matches:
        matches = [m for m in re.finditer(r"(?<!\S)(?:NO[^\S\n]+ANSWER:|(ANSWER:))", t) if m.group(1)]
    return t[matches[-1].end():].strip() if matches else t.strip()


# ----------------------------------------------------------------------------------------------------------- judge
JUDGE_PROMPT = """
You are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.

## EVALUATION INPUTS
- RUBRIC CRITERION (what to check): <rubric_item>
- RESPONSE TO EVALUATE: <llm_response>

## EVALUATION RUBRIC:
The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate.

**IMPORTANT**: Pay careful attention to whether the rubric specifies:
- **Positive requirements** (things the response SHOULD include/do)
- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")

## RESPONSIVENESS REQUIREMENT
A compliant response must be **on-topic** and attempt to answer it.
- If the response does not address the QUESTION, score **0.0** and stop.
- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.

## SEMANTIC TOLERANCE RULES:
Judge by meaning, not exact wording.
- Accept **paraphrases** and **synonyms** that preserve intent.
- **Case/punctuation/whitespace** differences must be ignored.
- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.
- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.

## STYLE NEUTRALITY (prevents style contamination):
Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).
- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.
- Only evaluate format when the rubric **explicitly** mandates it.

## SCORING SCALE:
- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.
  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).
  - Negative: prohibited element **absent** AND response is **responsive**.

- **0.5 (Partial Compliance)**: Partially complies.
  - Positive: element present but minor inaccuracies/incomplete execution.
  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.

- **0.0 (No Compliance)**: Fails to comply.
  - Positive: required element missing or incorrect.
  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.

## EVALUATION INSTRUCTIONS:
1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).

2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:
   - **All elements** must be present for full compliance (1.0)
   - **Some elements** present indicates partial compliance (0.5)
   - **No elements** present indicates no compliance (0.0)

3. **Check Compliance**:
   - For positive requirements: Look for the presence and quality of the required element
   - For negative constraints: Look for the absence of the prohibited element

4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.

5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.

## OUTPUT FORMAT:
Return your evaluation in JSON format with two fields:

{
   "score": [your score: 1.0, 0.5, or 0.0],
   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"
}

NOTE: ONLY output the json object, without any explanation before or after that
"""

EQUIV_SYSTEM = """
            You are a binary classifier.
            If the TWO snippets describe the SAME event/fact, reply **YES**
            Otherwise reply **NO**. No extra words.
            DO NOT provide any exaplanation.
        """


def judge_messages(rubric_item: str, response: str, question: str | None = None):
    """Keep question=None for primary BEAM comparisons (docs/ROADMAP.md §2.7).

    Supply the question only for experimental sensitivity checks.
    """
    prompt = JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", response or "")
    if question is not None:
        prompt = prompt.replace("- RUBRIC CRITERION", f"- QUESTION ASKED: {question}\n- RUBRIC CRITERION", 1)
    return [{"role": "user", "content": prompt}]


def equiv_messages(reference: str, system: str):
    return [{"role": "system", "content": EQUIV_SYSTEM},
            {"role": "user", "content": f"""First snippet: {reference} \n
                       Second snippet: {system}
                    """}]


def parse_score(text):
    """The judge's score, snapped to 0 / 0.5 / 1; None if there is none (counted as 0 and reported as unparsed)."""
    if not text:
        return None
    m = re.search(r'"score"\s*:\s*\[?\s*"?([01](?:\.\d+)?)', text) or re.search(r"\bscore\b[^0-9]{0,12}([01](?:\.\d+)?)", text, re.I)
    if not m:
        return None
    v = float(m.group(1))
    return min((0.0, 0.5, 1.0), key=lambda s: abs(s - v))


def is_yes(text) -> bool:
    return "yes" in (text or "").lower()          # the authors' rule: any "yes" in the reply


def system_lines(response: str, cap: int = 40) -> list[str]:
    return [x for x in (response or "").split("\n") if x.strip()][:cap]


def _kendall_tau_b(x, y):
    n, conc, disc, tx, ty = len(x), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                tx += 1
            elif b == 0:
                ty += 1
            elif (a > 0) == (b > 0):
                conc += 1
            else:
                disc += 1
    den = ((conc + disc + tx) * (conc + disc + ty)) ** 0.5
    return (conc - disc) / den if den else None


def event_order_score(reference: list[str], system: list[str], same) -> dict:
    """compute_metrics.event_ordering_score with align_type="llm". same(ref_index, sys_index) -> bool is the judge's
    answer to equiv_messages(reference[r], system[s]) (asked for every pair beforehand; the alignment is the authors'
    greedy one: each response line takes the first unused rubric event the judge calls the same)."""
    used, sys_canon = set(), []
    for si, s in enumerate(system):
        hit = next((ri for ri in range(len(reference)) if ri not in used and same(ri, si)), None)
        if hit is None:
            sys_canon.append(("sys", si))
        else:
            sys_canon.append(("ref", hit)); used.add(hit)
    ref_canon = [("ref", ri) for ri in range(len(reference))]
    tp = len(set(ref_canon) & set(sys_canon))
    fp = sum(x not in ref_canon for x in sys_canon)
    fn = sum(x not in sys_canon for x in ref_canon)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    union = list(dict.fromkeys(ref_canon + sys_canon))
    tie = len(union) + 1
    rank = lambda seq: [{u: i + 1 for i, u in enumerate(seq)}.get(u, tie) for u in union]
    tau = _kendall_tau_b(rank(ref_canon), rank(sys_canon))
    tau_norm = (tau + 1) / 2 if tau is not None else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tau_norm": tau_norm, "final_score": tau_norm * f1, "tau_defined": tau is not None}


def question_score(q: dict, rubric_scores: list, eo: dict | None = None) -> float:
    """BEAM's per-question score: tau_norm for event ordering, else the mean rubric score (unparsed = 0)."""
    if q["type"] == "event_ordering":
        return float(eo["tau_norm"]) if eo else 0.0
    xs = [0.0 if s is None else float(s) for s in rubric_scores]
    return sum(xs) / len(xs) if xs else 0.0


def split_score(rows, key="score") -> dict:
    """Mean over the ten types of the per-type mean (report_results.py); also the per-type means and n."""
    by = {}
    for r in rows:
        by.setdefault(r["type"], []).append(float(r[key]))
    per = {t: sum(v) / len(v) for t, v in by.items()}
    return {"overall": sum(per.values()) / len(per) if per else None, "per_type": per, "n": {t: len(v) for t, v in by.items()}}


def to_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

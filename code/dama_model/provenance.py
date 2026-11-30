"""Select and verify a source turn before using a personal preference."""
import json
import re

PLAN_TOKENS = 192
NO_PREFERENCE = "I don't have a confirmed preference from you for this request."

PLAN_RULE = (
    "Identify a single current preference that the user personally holds and that is useful for the request. "
    "Distinguish who wrote each turn from whom the statement describes. Reported speech, quotations from a friend, "
    "assistant suggestions without user endorsement, and preferences later withdrawn do not count. Inspect later "
    "turns for corrections. Use only the supplied turns. Return exactly one JSON object with keys source_id and quote. "
    "source_id must identify a user turn. quote must be a short, exact, contiguous substring that states the preference. "
    "If you cannot establish a relevant current preference, return {\"source_id\":null,\"quote\":null}."
)


def plan_messages(question, turns):
    sources = [{"id": t["dia"], "date": t["date"], "speaker": t["speaker"], "text": t["text"]} for t in turns]
    return [{"role": "system", "content": PLAN_RULE},
            {"role": "user", "content": json.dumps({"request": question, "turns": sources}, ensure_ascii=False)}]


def grounded_source(raw, turns):
    """Require a real user turn and exact quote. Ownership within a turn is a model judgment."""
    if isinstance(raw, str):
        fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", raw, re.DOTALL | re.IGNORECASE)
        if fenced:
            raw = fenced[1]
    try:
        decision = json.loads(raw)
    except (TypeError, ValueError):
        return None, "malformed"
    if not isinstance(decision, dict) or decision.keys() != {"source_id", "quote"}:
        return None, "malformed"
    source_id, quote = decision["source_id"], decision["quote"]
    if source_id is None and quote is None:
        return None, "no_source"
    if not isinstance(source_id, str) or not isinstance(quote, str) or not quote.strip():
        return None, "malformed"
    source = next((t for t in turns if t["dia"] == source_id), None)
    if source is None or source["speaker"].casefold() != "user" or quote not in source["text"]:
        return None, "invalid_source"
    return source, "accepted"


def recommendation_messages(question, source):
    rules = (
        "Give one concise recommendation that fits the confirmed preference in the source turn. "
        "Use the whole turn to interpret the statement and distinguish quoted preferences from the user's own. "
        "Avoid adding personal details that are unsupported by the turn. Respond with one line beginning ANSWER:."
    )
    return [{"role": "system", "content": rules},
            {"role": "user", "content": json.dumps({
                "request": question,
                "source": {key: source[key] for key in ("dia", "date", "speaker", "text")},
            }, ensure_ascii=False)}]


def contextual_recommendation_messages(question, source, packet):
    messages = recommendation_messages(question, source)
    messages[0]["content"] += (
        " The remaining memory may contain useful factual details for this request. "
        "Use it to tailor the answer to the request while using only the confirmed source for personal preferences."
    )
    messages[1]["content"] += "\n\nAdditional conversation context:\n" + packet
    return messages

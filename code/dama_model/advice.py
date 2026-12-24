"""A bounded second lookup for the user's own words on advice questions."""
import re

ADVICE_MODES = ("off", "reader", "lookup", "both", "provenance", "provenance_context", "adaptive")
_REQUEST = re.compile(
    r"\b(?:recommend(?:ation|ations)?|suggest(?:ion|ions)?|tips?|advice|"
    r"ideas? for|how (?:can|should|could) I|what (?:can|should|could) I|"
    r"help me (?:choose|decide|pick|find))\b", re.I)
_GENERIC = set("recommend recommendations recommendation suggest suggestions suggestion "
               "any tips tip advice give me mine i my we us you could would can should "
               "please let's what how why which best good find some want need like looking "
               "something anything try do to for on with in the a an are is of and or "
               "have help ideas idea better getting get based past previous tonight".split())

ADVICE_RULE = (
    "\nFor a recommendation, use your NOTES to identify the user's own relevant statement "
    "by line ID and speaker. Give a concrete suggestion that fits that statement. A "
    "suggestion can be new. Treat assistant suggestions and other people's likes as "
    "theirs unless the user endorsed them. Prefer the user's latest explicit correction. "
    "If their preference is unknown, say so without inventing one.")


def advice_request(question, style):
    return style == "assistant" and bool(_REQUEST.search(question))


def recover_user_turn(question, turns, chosen, costs, sparse, budget):
    """Return the chosen positions plus at most one source. Keep original chronological order."""
    terms = [t for t in re.findall(r"[a-z]+", question.lower()) if len(t) > 2 and t not in _GENERIC]
    if not terms:
        return chosen, None
    score = sparse.bm25(" ".join(terms))
    candidates = (i for i, turn in enumerate(turns) if turn["speaker"].casefold() == "user"
                  and costs[i] <= budget // 4 and score[i] > 0)
    best = max(candidates, key=lambda i: (score[i], i), default=None)
    if best is None or best in chosen:
        return chosen, None
    # Equal lexical support already present is sufficient. Never evict a selected user turn.
    if any(turns[i]["speaker"].casefold() == "user" and score[i] >= score[best] for i in chosen):
        return chosen, None
    used = sum(costs[i] for i in chosen) + costs[best]
    remove = set()
    for i in sorted(chosen, key=lambda i: (score[i], i)):
        if used <= budget:
            break
        if turns[i]["speaker"].casefold() == "assistant" and score[i] < score[best]:
            remove.add(i)
            used -= costs[i]
    if used > budget:
        return chosen, None
    return sorted([i for i in chosen if i not in remove] + [best]), turns[best]["dia"]

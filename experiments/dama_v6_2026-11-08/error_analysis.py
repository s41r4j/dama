"""TODO step 0.4 (dev only): why does v5_add miss questions on LoCoMo dev? Tags every wrong v5_add answer in categories
1-4 and every wrong adversarial answer, from the v5 dev rows and the dev items (evidence turn ids). Light; runs anywhere.

Tags (first that applies): bad_gold (LoCoMo audit), evidence_missing (some gold evidence turn is not in the packet's
memory lines), false_decline (answered "Not mentioned"), count_list ("how many" / which / list questions), temporal
(category 2), other (reasoning or judge). Also: which tags full context gets right (where DAMA could gain).
"""
import json
import re
from collections import Counter
from pathlib import Path

E = Path(__file__).resolve().parents[1]
items = {q["qid"]: q for q in map(json.loads, open(E / "dama_v4_2026-11-02/packets/items.jsonl"))}
rows = lambda p: {r["qid"]: r for r in map(json.loads, open(E / p))}
v5 = rows("dama_v5_2026-11-03/out/paper/methods/v5_dama_v5_add_P4.jsonl")
full = rows("dama_v4_2026-11-02/out/paper/methods/v4_full_context_P3.jsonl")
full.update({k: r for k, r in rows("dama_v5_2026-11-03/out/paper/methods/v5_full_context_retry_P3.jsonl").items() if (r.get("raw") or "").strip()})
norm = lambda q: " ".join(str(q).lower().split())
BAD = {(int(e["question_id"].split("_")[1]), norm(e["question"])) for e in json.load(open(E / "data_locomo_audit/errors.json"))
       if e["error_type"] != "WRONG_CITATION"}
LIST = re.compile(r"\b(how many|which|what (kinds?|types?|activities|things|books|items|events)|list|both|every|all the)\b", re.I)


def tag(q, r):
    if (q["ci"], norm(q["question"])) in BAD:
        return "bad_gold"
    if q["cat"] == 5:
        return "adversarial_answered"
    in_pkt = set(re.findall(r"\[m:(D\d+:\d+)\]", r["context"]))
    if any(e not in in_pkt for e in q["evidence"]):
        return "evidence_missing"
    if "not mentioned" in (r["answer"] or "").lower():
        return "false_decline"
    if LIST.search(q["question"]):
        return "count_list"
    if q["cat"] == 2:
        return "temporal"
    return "other"


wrong = [(items[k], r) for k, r in v5.items() if not r["qwen_correct"] and k in items]
tags = Counter(tag(q, r) for q, r in wrong)
gain = Counter(tag(q, r) for q, r in wrong if full.get(q["qid"], {}).get("qwen_correct"))
n14 = sum(items[k]["cat"] != 5 for k in v5 if k in items)
rec = [all(e in set(re.findall(r"\[m:(D\d+:\d+)\]", v5[k]["context"])) for e in items[k]["evidence"])
       for k in v5 if k in items and items[k]["cat"] != 5 and items[k]["evidence"]]
out = ["# v5_add errors on LoCoMo dev (TODO 0.4)", "",
       f"v5_add wrong: {sum(q['cat'] != 5 for q, _ in wrong)} of {n14} in categories 1-4, "
       f"{sum(q['cat'] == 5 for q, _ in wrong)} of {len(v5) - n14} adversarial. "
       f"All gold evidence in the packet: {100 * sum(rec) / len(rec):.1f}% of 1-4 questions.", "",
       "| tag | v5_add wrong | of these, full context right |", "|---|---|---|"]
out += [f"| {t} | {c} | {gain[t]} |" for t, c in tags.most_common()]
out += ["", "## Examples (first 3 per tag)", ""]
for t in tags:
    for q, r in [(q, r) for q, r in wrong if tag(q, r) == t][:3]:
        out.append(f"- **{t}** `{q['qid']}` cat {q['cat']}: {q['question']} | gold: {q['gold']} | v5: {(r['answer'] or '')[:120]}")
text = "\n".join(out) + "\n"
(Path(__file__).parent / "v6_dev_errors.md").write_text(text)
print(text)

"""Parse DeepSeek's judge replies with the open judges' own parsers and compare with Qwen and Llama on the 162 items."""
import json, re, sys
from collections import defaultdict
sys.path.insert(0, "../../code")
from dmbm.beam import parse_score, is_yes
items = {it["id"]: it for it in json.load(open(sys.argv[1]))}
out = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
rows = []
for i, it in items.items():
    r = out.get(i); o = (r or {}).get("out")
    if it["bench"] == "beam":
        v = parse_score(o)
    elif it["bench"] == "lme":
        v = float(is_yes(o)) if o is not None else None
    elif r is None:  # LoCoMo adversarial "not mentioned": correct by rule, no judge call
        v = 1.0
    elif r["kind"] == "loco_decline":
        v = float(bool(re.search(r'"declines"\s*:\s*true', o or "")))
    else:
        m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', o or "") or re.search(r"\b(CORRECT|WRONG)\b", o or "")
        v = (1.0 if m.group(1) == "CORRECT" else 0.0) if m else None
    rows.append({"id": i, "bench": it["bench"], "type": it["type"], "ds": v, "qwen": it["judge_qwen"], "llama": it["judge_llama"]})
json.dump(rows, open(sys.argv[3], "w"), indent=0)
unp = [r["id"] for r in rows if r["ds"] is None]
print(f"items {len(rows)}; DeepSeek unparsed {len(unp)} {unp[:3]}")
def agree(a, b, R): return sum(r[a] == r[b] for r in R) / len(R)
print("| set | n | DS=Qwen | DS=Llama | Qwen=Llama | where Qwen/Llama split: DS sides with Qwen | mean DS | mean Qwen | mean Llama |\n|---|---|---|---|---|---|---|---|---|")
groups = defaultdict(list)
for r in rows:
    if r["ds"] is None: continue
    groups["all"].append(r); groups[r["bench"]].append(r)
    if r["bench"] == "beam": groups["beam:" + r["type"]].append(r)
for g, R in groups.items():
    sp = [r for r in R if r["qwen"] != r["llama"]]
    side = f"{sum(r['ds'] == r['qwen'] for r in sp)}/{len(sp)}" if sp else "-"
    m = lambda k: 100 * sum(r[k] for r in R) / len(R)
    print(f"| {g} | {len(R)} | {100*agree('ds','qwen',R):.0f}% | {100*agree('ds','llama',R):.0f}% | {100*agree('qwen','llama',R):.0f}% | {side} | {m('ds'):.0f} | {m('qwen'):.0f} | {m('llama'):.0f} |")

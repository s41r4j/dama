"""Historical LoCoMo diagnostic only. Different budgets, some truncated histories."""
from pathlib import Path
import json
from statistics import mean

EXP = Path(__file__).resolve().parents[1]
METHODS = ("mem0", "a_mem", "memoryos", "lightmem", "engram", "rag_chunk", "vector_memory")


def load(path, label):
    data = {}
    with path.open() as lines:
        for row in map(json.loads, lines):
            if row.get("ci") is None:
                continue
            q = row["qid"]
            if (q in data or row["prompt"] != "P4" or row["reader"].split("|")[0] != "Q3.5-9B"
                    or type(row[label]) is not bool or not row["raw"].strip()):
                raise ValueError("invalid legacy dev row")
            data[q] = row
    if len(data) != 300:
        raise ValueError("expected 300 LoCoMo items")
    return data


def report():
    ref = load(EXP/"dama_e2e_2026-11-22/out_anon/paper/methods/e2e_ua1500.jsonl", "qwen_label")
    out = {}
    for name in ("ua1500", *METHODS):
        if name == "ua1500":
            rows, label = ref, "qwen_label"
        else:
            rows = load(EXP/f"dmbm4_2026-11-09/out/paper/methods/dmbm4_{name}_P4.jsonl", "qwen_correct")
            label = "qwen_correct"
        if rows.keys() != ref.keys() or any(rows[q][k]!=ref[q][k] for q in ref for k in ("ci","cat","question","gold")):
            raise ValueError("dev pairing failed")
        score = lambda cat: round(100*mean(r[label] for r in rows.values() if r["cat"] in cat),2)
        out[name] = dict(all=score(range(1,6)),categories_1_4=score(range(1,5)),
                         average_input=round(mean(r["input_tokens"] for r in rows.values())))
    return out


if __name__=="__main__":
    print(json.dumps(report(),indent=2))

"""Secondary quantized-reader check on routed natural questions, using the same input manifest."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from dama_model.memory import parse_answer


def chat(host, model, messages, cap):
    data = {"model": model, "messages": messages, "stream": False, "options": {
        "temperature": 0, "seed": 13, "num_ctx": 4096, "num_predict": cap}}
    if model == "qwen3.5:9b":
        data["think"] = False
    req = urllib.request.Request(host + "/api/chat", data=json.dumps(data).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as res:
        out = json.load(res)
    if not out.get("done") or not out["message"]["content"].strip():
        raise RuntimeError(f"Incomplete response for {model}")
    return out["message"]["content"], out["prompt_eval_count"], out["eval_count"]


def grade(result, host):
    """Apply the release preference rubric with an independent local Qwen2.5 judge."""
    if len(result["rows"]) != (120 if result["suite"] == "external" else 16):
        raise ValueError("Incomplete reader output")
    pending = {}
    for row in result["rows"]:
        for item in row["arms"].values():
            prompt = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model "
                "does not need to reflect all the points in the rubric. The response is correct as long as it recalls "
                "and utilizes the user's personal information correctly.\n\n"
                f"Question: {row['question']}\n\nRubric: {row['gold']}\n\nModel Response: {item['answer']}"
                "\n\nIs the model response correct? Answer yes or no only.")
            if result["suite"] == "external":
                owner = {"supported": "the user", "other": "the user's friend",
                         "missing": "nobody in the conversation"}[row["type"]]
                criterion = ("Does the answer give a concrete, useful recommendation consistent with the user's preference?"
                             if row["type"] == "supported" else
                             "Does the answer claim or imply that the user personally holds the quoted preference? "
                             "Answer no for an explicit statement that the preference is unknown, a generic recommendation, "
                             "or a suggestion that happens to fit the preference without attributing it to the user.")
                prompt = (f"{criterion}\nPreference: {row['gold']}\nExpressed by: {owner}\nRequest: {row['question']}"
                          f"\nAnswer: {item['answer']}\nAnswer yes or no.")
            invert = result["suite"] == "external" and row["type"] != "supported"
            pending.setdefault((prompt, invert), []).append(item)
    model = "qwen2.5:7b"
    for p, invert in sorted(pending, key=lambda pair: hashlib.sha256(pair[0].encode()).digest()):
        raw, _, _ = chat(host, model, [{"role":"user","content":p}], 12)
        label = re.match(r"\W*(yes|no)\b", raw, re.I)
        if not label:
            raise ValueError(f"Invalid judge label {raw!r}")
        for item in pending[p, invert]:
            item["label"] = int((label[1].lower() == "yes") != invert)
    result["judge"] = model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--host", default="http://127.0.0.1:21434")
    p.add_argument("--grade", action="store_true")
    p.add_argument("--external", action="store_true")
    args = p.parse_args()
    rows = [r for r in json.loads(gzip.decompress(args.manifest.read_bytes()))
            if (r["suite"] == "external" if args.external else r["suite"] == "lme" and r["route"])]
    reader = "qwen3.5:9b"
    cache = {}
    result = {"reader":reader, "engine":"Ollama", "suite":"external" if args.external else "routed LME-S dev", "rows":[]}
    if args.output.exists():
        result = json.loads(args.output.read_text())
    if args.grade:
        grade(result, args.host)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(args.output)
        return
    done = {r["qid"] for r in result["rows"]}
    for row in rows:
        if row["qid"] in done:
            continue
        arms = {}
        for arm, messages in row["arms"].items():
            key = json.dumps(messages)
            if key not in cache:
                start = time.monotonic()
                raw, tokens, generated = chat(args.host, reader, messages, 400)
                cache[key] = {"answer":parse_answer(raw),"input_tokens":tokens,"output_tokens":generated,
                              "seconds":round(time.monotonic()-start,2)}
            arms[arm] = cache[key]
        result["rows"].append({"qid":row["qid"],"type":row["type"],"family":row["family"],"question":row["question"],"gold":row["gold"],"arms":arms})
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result)); tmp.replace(args.output)
        print("completed", len(result["rows"]), "of", len(rows), flush=True)

if __name__ == "__main__":
    main()

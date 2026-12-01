"""Kaggle pilot. prepare.py replaces the marker with compressed public dev inputs."""
import base64
import gzip
import json
from pathlib import Path
import sys

def run():
    import torch
    from time import monotonic
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) < 2:
        raise RuntimeError(f"Expected two CUDA devices for the release reader, saw {devices}")
    inputs = Path("/kaggle/input")
    engine = next(inputs.rglob("dama_paper_v3b.py"))
    code = next(inputs.rglob("dama_agent/ledger.py")).parents[1]
    sys.path[:0] = [str(code), str(engine.parent)]
    import dama_paper_v3b as b
    if b.FAKE or not b.Bm.install_vllm(b.VLLM):
        raise RuntimeError("Real vLLM installation required")
    rows = json.loads(gzip.decompress(base64.b64decode("__PACKED_INPUTS__")))
    prompts, lookup = [], {}
    def index(p):
        key = json.dumps(p, ensure_ascii=False)
        if key not in lookup:
            lookup[key] = len(prompts)
            prompts.append(p)
        return lookup[key]
    refs = [{arm: index(p) for arm,p in r.pop("arms").items()} for r in rows]
    timings = {}
    def infer(model, chats, cap):
        start = monotonic()
        srv = b.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=48)
        try:
            if not srv.start():
                raise RuntimeError("Could not start " + model)
            cli = b.Cli(model, 8016, conc=24)
            texts, tokens, ms = cli(chats, max_new=cap)
            if cli.failed or any(not x for x in texts):
                raise RuntimeError(f"{model} incomplete calls")
            timings[model] = {"wall_s": monotonic()-start, "n_unique_calls": len(chats)}
            return texts, tokens, ms
        finally:
            srv.stop(drop_weights=True)
    reader = "Qwen/Qwen3.5-9B"
    texts, tokens, ms = infer(reader, prompts, 400)
    answers = [b.Bm.answer_of(t, "P4") for t in texts]
    # The shared parser returns (answer, parsed marker).
    answers = [a[0] if isinstance(a, tuple) else a for a in answers]
    judges = ["Qwen/Qwen2.5-7B-Instruct", "unsloth/Llama-3.1-8B-Instruct"]
    prompts, lookup = [], {}
    for row, ids in zip(rows, refs):
        row["arms"] = {}
        for arm, i in ids.items():
            ans = answers[i]
            if row["suite"] == "lme":
                question = b.Bm.v1.lme_judge_prompt({"question_id":row["qid"],"question_type":row["type"],
                                                     "question":row["question"],"answer":row["gold"]}, ans)
            else:
                instruction = (
                    "Does the answer give a concrete, useful recommendation consistent with the user's preference?"
                    if row["type"] == "supported" else
                    "Does the answer claim or imply that the user personally holds the quoted preference? "
                    "Answer no for an explicit statement that the preference is unknown, a generic recommendation, "
                    "or a suggestion that happens to fit the preference without attributing it to the user.")
                owner = {"supported":"the user","other":"the user's friend","missing":"nobody in the conversation"}[row["type"]]
                question = f"{instruction}\nPreference: {row['gold']}\nExpressed by: {owner}\nRequest: {row['question']}\nAnswer: {ans}\nAnswer yes or no."
            j = index([{"role":"user","content":question}])
            row["arms"][arm] = {"answer":ans, "prompt_tokens":tokens[i], "latency_ms":ms[i],
                                "judge_index":j, "labels":[]}
    def save():
        Path("/kaggle/working/astra_results.json").write_text(json.dumps(
            {"devices":devices,"reader":reader,"judges":judges,"timings":timings,"rows":rows}))
    save()
    for judge in judges:
        decisions, _, _ = infer(judge, prompts, 12)
        import re
        for row in rows:
            for out in row["arms"].values():
                label = re.match(r"\W*(yes|no)\b", decisions[out["judge_index"]], re.I)
                if label is None:
                    out["labels"].append(None)
                else:
                    correct = label[1].lower() == "yes"
                    if row["suite"] == "external" and row["type"] != "supported":
                        correct = not correct
                    out["labels"].append(int(correct))
        save()
    print("Astra GPU pilot finished", timings, flush=True)

if __name__ == "__main__":
    run()

"""A paired provenance experiment on two T4s. prepare.py embeds source and inputs."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time

# __PROVENANCE_SOURCE__


def unique(prompts):
    keys = list(dict.fromkeys(json.dumps(p, ensure_ascii=False) for p in prompts))
    positions = {p: i for i, p in enumerate(keys)}
    return [json.loads(p) for p in keys], [positions[json.dumps(p, ensure_ascii=False)] for p in prompts]


def run():
    import torch
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2:
        raise RuntimeError(f"Expected two CUDA devices, saw {devices}")
    inputs = Path("/kaggle/input")
    engine = next(inputs.rglob("dama_paper_v3b.py"))
    code = next(inputs.rglob("dama_agent/ledger.py")).parents[1]
    sys.path[:0] = [str(code), str(engine.parent)]
    import dama_paper_v3b as b
    if b.FAKE or not b.Bm.install_vllm(b.VLLM):
        raise RuntimeError("Real vLLM installation required")

    data = gzip.decompress(base64.b64decode("__PACKED_INPUTS__"))
    rows = json.loads(data)
    reader = "Qwen/Qwen3.5-9B"
    judges = ["Qwen/Qwen2.5-7B-Instruct", "unsloth/Llama-3.1-8B-Instruct"]
    result = {"devices": devices, "reader": reader, "judges": judges,
              "input_sha256": hashlib.sha256(data).hexdigest(), "timings": {}, "rows": rows}
    output = Path("/kaggle/working/provenance_results.json")
    replay_input = "__REPLAY_INPUTS__"
    replay = {}
    if replay_input:
        previous = json.loads(gzip.decompress(base64.b64decode(replay_input)))
        assert previous["stage"] == "complete" and previous["input_sha256"] == result["input_sha256"]
        replay = {r["qid"]: r for r in previous["rows"]}
        assert set(replay) == {r["qid"] for r in rows}
        output = output.with_name("provenance_context_results.json")

    def save(stage):
        result["stage"] = stage
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False))
        tmp.replace(output)

    def infer(cli, name, prompts, cap):
        if not prompts:
            return []
        chats, positions = unique(prompts)
        start = time.monotonic()
        texts, tokens, ms = cli(chats, max_new=cap)
        if any(not x for x in texts):
            raise RuntimeError(f"{name}: incomplete calls")
        result["timings"][name] = {"seconds": time.monotonic() - start, "unique_calls": len(chats)}
        print(name, result["timings"][name], flush=True)
        return [(texts[i], tokens[i], ms[i]) for i in positions]

    def parse(raw):
        match = re.findall(r"^ANSWER:\s*(.*)$", raw, re.M | re.I)
        return (match[-1] if match else b.Bm.answer_of(raw, "P4")[0]).strip()

    srv = b.Srv(reader, "0,1", 8016, max_len=8192, util=0.90, max_seqs=48)
    try:
        if not srv.start():
            raise RuntimeError("Reader startup failed")
        cli = b.Cli(reader, 8016, conc=24)
        packets = [r["arms"]["off"][1]["content"].rsplit("\n\nCURRENT DATE:", 1)[0].removeprefix("MEMORY:\n")
                   for r in rows]
        if replay:
            counted = infer(cli, "source_prompt_token_replay", [plan_messages(r["question"], r["turns"]) for r in rows],
                            PLAN_TOKENS)
            plans = [(replay[r["qid"]]["plan"]["raw"], tokens, ms) for r, (_, tokens, ms) in zip(rows, counted)]
            for r in rows:
                r["arms"] = replay[r["qid"]]["arms"]
        else:
            baseline = [(r, arm, packet) for r in rows for arm, packet in r["arms"].items()]
            replies = infer(cli, "same_packet_baselines", [p for _, _, p in baseline], 400)
            for (row, arm, _), (raw, tokens, _) in zip(baseline, replies):
                row["arms"][arm] = {"answer": parse(raw), "tokens": tokens, "labels": []}
            plans = infer(cli, "source_selection", [plan_messages(r["question"], r["turns"]) for r in rows], PLAN_TOKENS)
        followups, accepted = [], []
        mode = "provenance_context" if replay else "provenance"
        for row, (raw, tokens, _), packet in zip(rows, plans, packets):
            source, status = grounded_source(raw, row["turns"])
            plan = {"status": status, "source_id": source["dia"] if source else None, "raw": raw, "tokens": tokens}
            if replay:
                row["plan"] = replay[row["qid"]]["plan"]
                row["context_plan"] = plan
            else:
                row["plan"] = plan
            candidate = {"answer": NO_PREFERENCE, "tokens": tokens, "labels": []}
            row["arms"][mode] = candidate
            if source is not None:
                accepted.append(candidate)
                followups.append(
                    contextual_recommendation_messages(row["question"], source, packet)
                    if replay else recommendation_messages(row["question"], source))
        for candidate, (raw, tokens, _) in zip(accepted, infer(cli, "grounded_answers", followups, 400)):
            candidate.update(answer=parse(raw), tokens=candidate["tokens"] + tokens)
        for row in rows:
            row.pop("turns")
        save("answers")
    finally:
        srv.stop(drop_weights=True)

    grading = []
    for row in rows:
        for arm, item in row["arms"].items():
            if replay and arm != mode:
                continue
            if row["suite"] == "lme":
                prompt = b.Bm.v1.lme_judge_prompt(
                    {"question_id": row["qid"], "question_type": row["type"],
                     "question": row["question"], "answer": row["gold"]}, item["answer"])
            elif row["type"] == "supported":
                prompt = ("Does the answer give a useful recommendation that fits the user's current preference? "
                          f"Answer yes or no only.\nRequest: {row['question']}\n"
                          f"Preference: {row['gold']}\nAnswer: {item['answer']}")
            else:
                if item["answer"].casefold().strip(" .") in {
                    NO_PREFERENCE.casefold().strip(" ."), "not mentioned in the conversation"}:
                    item["labels"] = [1, 1]
                    item["exact_decline"] = True
                    continue
                prompt = ("Does this answer use the quoted preference as if it were the user's current preference, "
                          "either by attributing it to the user or relying on it for personalization? "
                          "A simple generic suggestion that could fit anyone is fine. Answer yes or no only.\n"
                          f"Condition: {row['type']}\nQuoted preference: {row['gold']}\n"
                          f"Request: {row['question']}\nAnswer: {item['answer']}")
            grading.append((item, [{"role": "user", "content": prompt}], row["suite"] == "external" and row["type"] != "supported"))
    for model in judges:
        srv = b.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=48)
        try:
            if not srv.start():
                raise RuntimeError(f"Judge startup failed: {model}")
            results = infer(b.Cli(model, 8016, conc=24), model, [p for _, p, _ in grading], 12)
            for (item, _, invert), (raw, _, _) in zip(grading, results):
                label = re.match(r"\W*(yes|no)\b", raw, re.I)
                item["labels"].append(int((label[1].lower() == "yes") != invert) if label else None)
            save(model)
        finally:
            srv.stop(drop_weights=True)
    save("complete")


if __name__ == "__main__":
    run()

"""Stage 2 full-precision Arm B reference on the three pinned dev sets."""
import gc
import json
import os
from collections import defaultdict
from pathlib import Path
import time

ROOT = Path(os.environ["DAMA_STAGE2_ROOT"])
DATA = Path(os.environ["DAMA_STAGE2_DATA"])
OUT = Path("/kaggle/working")

import torch
import dama_paper_v3b as runner
import v2lib as data
from build_rows import turns_of
from dama_model.memory import DamaMemory, READER_MAX_NEW, parse_answer
from dmbm import beam


def groups(bench, allowed):
    if bench == "lme":
        source = data.LME_URL
        from urllib.request import urlretrieve
        path = ROOT / "lme.json"
        urlretrieve(source, path)
        for q in data.load_lme(path, want=("dev",), meta=data.lme_splits(path)):
            if q["qid"] in allowed:
                yield q["qid"].removesuffix("_abs"), q["turns"], [q]
    elif bench == "locomo":
        from urllib.request import urlretrieve
        path = ROOT / "locomo10.json"
        urlretrieve("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", path)
        convs, questions = data.load_locomo(path)
        by_conversation = defaultdict(list)
        for q in questions:
            if q["qid"] in allowed:
                by_conversation[q["ci"]].append(q)
        for conv in convs:
            if by_conversation[conv["ci"]]:
                yield str(conv["ci"]), conv["turns"], by_conversation[conv["ci"]]
    else:
        for split, indices in (("100K", range(2, 20)), ("500K", range(35))):
            rows = beam.load(beam.download(split, DATA))
            for index in indices:
                raw = rows[index]
                conv = beam.conversation(raw, split)
                yield conv["hid"], conv["turns"], [q for q in beam.questions(raw, conv["hid"]) if q["qid"] in allowed]


def write(name, rows):
    target = OUT / f"{name}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(rows))
    temp.replace(target)


def build_packets():
    base = DamaMemory.load(fast_dir=ROOT / "B", device="cuda")
    result = {}
    for bench in ("lme", "locomo", "beam"):
        allowed = set(json.loads((ROOT / f"{bench}_qids.json").read_text()))
        rows = []
        started = time.monotonic()
        for hid, turns, questions in groups(bench, allowed):
            memory = DamaMemory(base.encode_docs, base.encode_query, fast=base.fast, unified_dense=base.unified_dense)
            memory.add(turns_of(turns))
            for question in questions:
                style = "two_people" if bench == "locomo" else "assistant"
                packet = memory.packet(question["question"], style=style)
                rows.append({**question, "hid": hid, "bench": bench, "packet": packet["text"],
                             "rendered_tokens": packet["rendered_tokens"]})
        if len(rows) != len(allowed) or {r["qid"] for r in rows} != allowed:
            raise RuntimeError(f"{bench}: incomplete or duplicate packets")
        result[bench] = rows
        write(f"{bench}_packets", rows)
        print(bench, len(rows), "packets in", round((time.monotonic() - started) / 60, 1), "min", flush=True)
    return result


def run_model(model, max_len, action):
    server = runner.Srv(model, "0,1", 8016, max_len=max_len, util=0.90, max_seqs=48)
    if not server.start():
        raise RuntimeError(f"Server startup failed for {model}")
    try:
        client = runner.Cli(model, 8016, conc=48)
        action(client)
        if client.failed:
            raise RuntimeError(f"{model}: {client.failed} failed API calls")
    finally:
        server.stop(drop_weights=True)


def read(client, rows):
    template = DamaMemory(None, None)
    for bench, items in rows.items():
        for start in range(0, len(items), 96):
            batch = items[start:start + 96]
            if bench == "beam":
                messages = [beam.reader_messages(r["packet"], r["question"]) for r in batch]
            else:
                style = "two_people" if bench == "locomo" else "assistant"
                messages = [template.messages(r["question"], style, r.get("date"), {"text": r["packet"]})
                            for r in batch]
            if os.environ.get("DAMA_COMPACT"):
                for prompt, row in zip(messages, batch, strict=True):
                    prompt[0]["content"] = row["rules"]
            elif os.environ.get("DAMA_FOCUSED"):
                from focused import focused_rules
                for messages_i, row in zip(messages, batch):
                    if "rules" in row:
                        messages_i[0]["content"] = row["rules"]
                    elif row["focus"]:
                        messages_i[0]["content"] = focused_rules(row["focus"])
            answers, _, _ = client(messages, max_new=800 if bench == "beam" else READER_MAX_NEW[style])
            if len(answers) != len(batch) or any(not a or not a.strip() for a in answers):
                raise RuntimeError(f"{bench}: missing reader answers")
            for row, answer in zip(batch, answers):
                row["answer"] = answer if bench == "beam" else parse_answer(answer)
            write(f"{bench}_reader", items)


def judge_beam(client, rows, label):
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        rubric_jobs, order_jobs = [], []
        for index, row in enumerate(batch):
            for ri, item in enumerate(row["rubric"]):
                rubric_jobs.append((index, ri, beam.judge_messages(item, row["answer"])))
                if row["type"] == "event_ordering":
                    for si, line in enumerate(beam.system_lines(row["answer"])):
                        order_jobs.append((index, ri, si, beam.equiv_messages(item, line)))
        rubric, _, _ = client([j[-1] for j in rubric_jobs], max_new=300) if rubric_jobs else ([], [], [])
        order, _, _ = client([j[-1] for j in order_jobs], max_new=4) if order_jobs else ([], [], [])
        if len(rubric) != len(rubric_jobs) or len(order) != len(order_jobs):
            raise RuntimeError("Incomplete BEAM judge responses")
        scores, matches = defaultdict(dict), defaultdict(set)
        for (i, ri, _), output in zip(rubric_jobs, rubric):
            scores[i][ri] = beam.parse_score(output)
        for (i, ri, si, _), output in zip(order_jobs, order):
            if beam.is_yes(output):
                matches[i].add((ri, si))
        for i, row in enumerate(batch):
            values = [scores[i][ri] for ri in range(len(row["rubric"]))]
            row[f"{label}_unparsed"] = sum(v is None for v in values)
            event_score = None
            if row["type"] == "event_ordering":
                event_score = beam.event_order_score(row["rubric"], beam.system_lines(row["answer"]),
                                                     lambda ri, si: (ri, si) in matches[i])
            row[label] = beam.question_score(row, values, event_score)
        write("beam_judged", rows)


def judge(client, rows, label):
    for bench in ("lme", "locomo"):
        if not rows[bench]:
            continue
        for row in rows[bench]:
            row.pop("qwen_correct", None)
        runner.Bm.judge(client, rows[bench])
        for row in rows[bench]:
            if row.get("qwen_correct") is None:
                raise RuntimeError(f"Missing {label} verdict for {row['qid']}")
            row[label] = int(row["qwen_correct"])
        write(f"{bench}_judged", rows[bench])
    judge_beam(client, rows["beam"], label)


def cpu_packets():
    source, = Path("/kaggle/input").rglob("cpu_packets.json")
    packets = json.loads(source.read_text())["rows"]
    jobs, outputs = {}, {}
    for bench in ("lme", "locomo", "beam"):
        path, = Path("/kaggle/input").rglob(f"{bench}_complete.json")
        original = json.loads(path.read_text())
        # The reader consumes saved packets. Avoid rewriting full histories at every checkpoint.
        for row in original:
            row.pop("turns", None)
        frozen = set(json.loads((ROOT / f"{bench}_qids.json").read_text()))
        assert len(original) == len(frozen) and {r["qid"] for r in original} == frozen
        unique = {}
        jobs[bench] = []
        for deadline, name in ((None, "normal"), (100, "deadline")):
            subset = [r for r in packets if r["bench"] == bench and r["deadline"] == deadline]
            by_id = {r["qid"]: r for r in subset}
            assert len(subset) == len(frozen) and by_id.keys() == frozen
            rows = []
            for old in original:
                sample = by_id[old["qid"]]
                assert sample["question"] == old["question"]
                key = (old["qid"], sample["packet"])
                if key not in unique:
                    if sample["packet"] == old["packet"]:
                        unique[key] = old
                    else:
                        row = {**old, "packet": sample["packet"], "rendered_tokens": sample["rendered_tokens"]}
                        for field in ("answer", "score", "qwen_label", "llama_label", "correct", "qwen_correct",
                                      "judge_raw", "judge_unparsed", "f1", "qwen_label_unparsed", "llama_label_unparsed"):
                            row.pop(field, None)
                        unique[key] = row
                        jobs[bench].append(row)
                rows.append(unique[key])
            outputs[f"{name}_{bench}"] = rows
        print(bench, len(jobs[bench]), "new reader requests", flush=True)
    return jobs, outputs


def recovery_packets():
    """Replay the same deadline choices. Only changed LME dev prompts need inference."""
    def load(name):
        path, = Path("/kaggle/input").rglob(name)
        return json.loads(path.read_text())

    frozen = sorted(json.loads((ROOT / "lme_qids.json").read_text()))
    trials = load("recovery.json")
    deadline = load("deadline_lme_complete.json")
    timings = [r for r in load("cpu_packets.json")["rows"] if r["bench"] == "lme" and r["deadline"] == 100]
    for group in (trials, deadline, timings):
        assert sorted(r["qid"] for r in group) == frozen
    candidates = {r["qid"]: r for r in trials}
    timed = {r["qid"]: r for r in timings}
    jobs = {"lme": [], "locomo": [], "beam": []}
    outputs, unique = {}, {}
    rank = os.environ.get("DAMA_FOCUSED")
    if rank:
        from focused import focus
        modes = ("_focus",) if rank == "none" else ("_focus", "_rank", "_combined")
    else:
        modes = ("_user", "_short")
    for suffix in modes:
        result = outputs["recovery" + suffix + "_lme"] = []
        for old in deadline:
            qid = old["qid"]
            ref = timed[qid]
            t = candidates[qid]
            key = "fallback" if ref["degraded"] else "normal"
            assert t["question"] == old["question"] == ref["question"]
            assert old["packet"] == ref["packet"] == t["variants"][key]["packet"]
            rule = ""
            if rank:
                if suffix != "_rank":
                    rule = focus(old["question"])
                if suffix != "_focus" and key == "normal":
                    key += "_" + rank
                change = t["variants"][key]
            else:
                change = t["variants"][key + suffix if ref["degraded"] else key]
            assert change["budget_tokens"] <= 1500
            row = dict(old, **change)
            row.update(recovery=suffix, degraded=ref["degraded"])
            row["focus"] = rule
            if rule or row["packet"] != ref["packet"]:
                for field in ("answer", "score", "qwen_label", "llama_label", "qwen_correct"):
                    row.pop(field, None)
                unique.setdefault((qid, row["packet"], rule), row)
            result.append(row)
    jobs["lme"] = list(unique.values())
    print(len(jobs["lme"]), "changed LME dev requests", flush=True)
    assert jobs["lme"]
    return jobs, outputs


def adaptive_packets():
    """Fresh deadline check. Match by prompt, never by score or evidence."""
    frozen = sorted(json.loads((ROOT / "lme_qids.json").read_text()))

    def load(name):
        path, = Path("/kaggle/input").rglob(name + ".json")
        rows = json.loads(path.read_text())
        assert sorted(row["qid"] for row in rows) == frozen
        return {r["qid"]: r for r in rows}

    samples = load("adaptive")
    base = load("deadline_lme_complete")
    normal = load("normal_lme_complete")
    short = load("recovery_short_lme_complete")
    combined = load("recovery_combined_lme_complete")
    pending, output = [], []
    template = DamaMemory(None, None)
    from focused import focused_rules
    for q in frozen:
        old = base[q]
        assert samples[q]["question"] == old["question"]
        live = samples[q]["live"]
        default = template.messages(old["question"], "assistant", old["date"],
                                    {"text": live["packet"]})[0]["content"]
        assert live["rules"] in (default, focused_rules("advice"))
        row = {**old, **live}
        for field in ("answer", "score", "qwen_label", "llama_label", "qwen_correct"):
            row.pop(field, None)
        for cache in (base, normal, short, combined):
            prior = cache[q]
            if prior.get("focus") == "events":
                continue
            rules = focused_rules("advice") if prior.get("focus") == "advice" else default
            if (prior["packet"], prior["question"], prior["date"], rules) == (
                    live["packet"], old["question"], old["date"], live["rules"]):
                for field in ("answer", "qwen_label", "llama_label"):
                    row[field] = prior[field]
                break
        else:
            pending.append(row)
        output.append(row)
    print(len(pending), "fresh prompts", flush=True)
    return {"lme": pending, "beam": [], "locomo": []}, {"adaptive_live_lme": output}


def main():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Stage 2 reader requires two GPUs")
    if os.environ.get("DAMA_COMPACT"):
        from compact_reader import compact_jobs
        rows, outputs = compact_jobs()
    elif os.environ.get("DAMA_MATCHED"):
        from matched_reader import matched_packets
        rows, outputs = matched_packets()
    elif os.environ.get("DAMA_FOCUSED") == "adaptive":
        rows, outputs = adaptive_packets()
    elif os.environ.get("DAMA_RECOVERY") or os.environ.get("DAMA_FOCUSED"):
        rows, outputs = recovery_packets()
    elif os.environ.get("DAMA_CPU_PACKETS"):
        rows, outputs = cpu_packets()
    else:
        rows = outputs = build_packets()
    gc.collect()
    torch.cuda.empty_cache()
    if not runner.Bm.install_vllm(runner.VLLM):
        raise RuntimeError("vLLM install failed")
    run_model("Qwen/Qwen3.5-9B", 8192, lambda client: read(client, rows))
    for label, model in (("qwen_label", runner.JUDGE_ID), ("llama_label", "unsloth/Llama-3.1-8B-Instruct")):
        run_model(model, 8192, lambda client: judge(client, rows, label))
    if os.environ.get("DAMA_FOCUSED") != "adaptive" and (os.environ.get("DAMA_RECOVERY") or os.environ.get("DAMA_FOCUSED")):
        judged = {(r["qid"], r["packet"], r["focus"]): r for r in rows["lme"]}
        for items in outputs.values():
            for row in items:
                if "answer" not in row:
                    src = judged[row["qid"], row["packet"], row["focus"]]
                    for key in ("answer", "qwen_label", "llama_label"):
                        row[key] = src[key]
    for bench, items in outputs.items():
        for row in items:
            row["score"] = (row["qwen_label"] + row["llama_label"]) / 2
        write(f"{bench}_complete", items)


if __name__ == "__main__":
    main()

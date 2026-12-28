"""Private dev probes. Optional paired P4 reads have no gold labels or holdout data."""
import os
import json
from itertools import groupby
from pathlib import Path
import time


def retry_writer(create, counters):
    """Wrap the counted sync SDK in the isolated MemoryOS worker only."""
    from threading import Lock
    lock = Lock()

    def wrapped(*args, **kw):
        result = create(*args, **kw)
        if result.choices[0].finish_reason != "length":
            return result
        limit = kw["max_tokens"]
        with lock:
            counters["attempts"] += 1
            counters["limits"].append(limit)
        retry = create(*args, **dict(kw, max_tokens=min(4096, max(64, 3 * limit))))
        choice = retry.choices[0]
        if choice.finish_reason == "stop" and (choice.message.content or "").strip():
            with lock:
                counters["recovered"] += 1
        return retry
    return wrapped


def prefix_packet(head, items, limit=1500):
    """Retain profile and the longest complete native prefix, without splitting pages."""
    from dmbm.systems.base import lines, ntok
    for n in range(len(items), 0, -1):
        packet = head + lines(items[:n])
        if ntok(packet) <= limit:
            return packet, n
    raise ValueError("No complete record fits with the profile")


def run(name, base_url, out):
    if Path("compare.json").exists():
        data = json.loads(Path("compare.json").read_text())
        assert name in ("mem0", "lightmem", "memoryos", "graphiti_zep") and data["qid"] == "0a995998"
        probe(name, base_url, out, data)
    elif Path("pair.json").exists():
        pair = json.loads(Path("pair.json").read_text())
        assert name == "engram" and [x["qid"] for x in pair] == ["01493427", "0a995998"]
        for data in pair:
            probe(name, base_url, out, data)
    else:
        probe(name, base_url, out, json.loads(Path("dev.json").read_text()))


def probe(name, base_url, out, data):
    from dmbm.schema import Session, Turn
    from dmbm.systems import base,thirdparty,graph_light
    base.USAGE.clear()
    assert data["split"]=="dev"
    expected={"01493427":(47,487),"0a995998":(44,484)}[data["qid"]]
    sessions=[]
    for sid,group in groupby(data["turns"],lambda t:t["session"]):
        group=list(group)
        sessions.append(Session(sid,group[0]["date"],[Turn(t["speaker"],t["text"],t["dia"]) for t in group]))
    assert (len(sessions),sum(len(s.turns) for s in sessions))==expected
    from engram_batch import BatchedEngram, ExtendedEngram
    class BudgetMemoryOS(thirdparty.MemoryOS):
        def render_context(self, head, items):
            self.context_parts = (head, items)
            return super().render_context(head, items)

    obj={"memoryos":BudgetMemoryOS, "engram":ExtendedEngram if os.environ.get("DAMA_EXTENDED")=="1" else BatchedEngram,"mem0":thirdparty.Mem0,"lightmem":graph_light.LightMem,"graphiti_zep":graph_light.Graphiti}[name](
        llm_url=base_url+"/v1",workdir=str(Path.cwd()/name))
    recovery = name == "memoryos" and os.environ.get("DAMA_RETRY_WRITER") == "1"
    if recovery:
        from openai.resources.chat import completions
        counters = dict(attempts=0, recovered=0, limits=[])
        original = completions.Completions.create
        completions.Completions.create = retry_writer(original, counters)
    started=time.monotonic()
    try:
        obj.ingest(data["qid"],sessions)
        elapsed=time.monotonic()-started
        if name == "engram":
            obj.measure_budget = 1500
        packet=obj.context(data["qid"],data["question"],data["date"])
        if recovery:
            completions.Completions.create = original
        report=dict(done=obj.done,truncated=obj.truncated,seconds=elapsed,usage=dict(base.USAGE),
                    nonempty=bool(packet.strip() and packet!=base.NOT_FOUND),tokens=base.ntok(packet))
        if name=="engram":
            report.update(obj.stats)
        stem = name
        if "messages" in data:
            assert report["done"] == len(sessions) and not report["truncated"] and report["nonempty"]
            if name == "engram":
                assert not report["malformed"] and not report["invalid_routes"]
                assert all(key.endswith("/stop/parsed") for key in report["outcomes"])
                assert 0 < report["matched_records"] <= 25
                matched = obj.matched_packet
                client = obj.client
            else:
                from openai import OpenAI
                client = OpenAI(api_key="local", base_url=base_url+"/v1")
                matched = packet
                if recovery:
                    head, items = obj.context_parts
                    report.update(retries=counters, profile_tokens=base.ntok(head),
                                  native_records=len(items),
                                  first_record_tokens=base.ntok(head + base.lines(items[:1])))
                if name != "memoryos":
                    report["matched_tokens"] = report["tokens"]
                (out/(name+"_ingestion.json")).write_text(json.dumps(report))
                stops = report["usage"].get("length_stops", 0)
                if recovery:
                    assert stops == counters["attempts"] == counters["recovered"]
                else:
                    assert not stops
                if name == "memoryos":
                    matched, n = prefix_packet(*obj.context_parts)
                    report.update(matched_tokens=base.ntok(matched), matched_records=n,
                                  native_records=len(obj.context_parts[1]))
                elif name == "graphiti_zep" and report["tokens"] > 1500:
                    raw_lines = [ln for ln in packet.splitlines() if ln.strip()]
                    for k in range(len(raw_lines), 0, -1):
                        cand = "\n".join(raw_lines[:k])
                        if base.ntok(cand) <= 1500:
                            matched = cand
                            report.update(matched_tokens=base.ntok(cand), matched_records=k, native_records=len(raw_lines))
                            break
                    else:
                        raise ValueError("No Graphiti edge fits within 1500 tokens")
            if recovery:
                (out/"memoryos_budget.json").write_text(json.dumps(report))
            assert base._TT.name == "o200k_base"
            assert 0 < base.ntok(matched) == report["matched_tokens"] <= 1500
            messages = data["messages"]
            assert messages[1]["content"].count("__PACKET__") == 1
            messages[1]["content"] = messages[1]["content"].replace("__PACKET__", matched)
            reply = client.chat.completions.create(
                model=obj.llm_model, messages=messages, temperature=0, max_tokens=data["max_new"],
                extra_body={"chat_template_kwargs":{"enable_thinking":False}})
            choice = reply.choices[0]
            assert choice.finish_reason == "stop" and choice.message.content.strip()
            report.update(qid=data["qid"], raw=choice.message.content, packet=matched)
            stem += "_" + data["qid"]
        (out/(stem+".json")).write_text(json.dumps(report))
    finally:
        if recovery:
            completions.Completions.create = original
        obj.close(data["qid"])

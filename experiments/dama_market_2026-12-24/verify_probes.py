"""Check local private writer outputs without displaying synthetic completions."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = {"a_mem", "memoryos", "engram", "lightmem", "mem0", "graphiti_zep"}
SECOND = {"lightmem", "mem0", "graphiti_zep"}


def verify(folder, methods, traced):
    if json.loads((folder/"status.json").read_text()) != {name: 0 for name in methods}:
        raise ValueError("missing or failed process")
    for name in sorted(methods):
        r = json.loads((folder/f"{name}.json").read_text())
        if r["truncated"] or r["done"] != 2 or r["usage"].get("length_stops",0):
            raise ValueError(f"{name} did not finish cleanly")
        n = r["usage"].get("llm_calls",0)
        if traced:
            calls = list(map(json.loads,(folder/f"{name}_calls.jsonl").read_text().splitlines()))
            if len(calls) != n or not all(c["finish"]=="stop" for c in calls):
                raise ValueError(f"{name} incomplete writer responses")
            if not any("pepper" in c["output"].casefold() for c in calls):
                raise ValueError(f"{name} no written fact")
            if "pepper" not in r["synthetic_packet"].casefold() or not r["found"]:
                raise ValueError(f"{name} did not return the fact")
        print(folder.name, name, n, r["found"])


if __name__ == "__main__":
    verify(HERE/"out_writer",FIRST,False)
    verify(HERE/"out_trace",SECOND,True)


def verify_bounded(folder):
    status=json.loads((folder/"status.json").read_text())
    r=json.loads((folder/"a_mem.json").read_text())
    if (status!={"a_mem":0} or r["done"]!=3 or r["truncated"] or not r["found"]
            or r["bounded"]!={"evolution":23,"malformed":0}
            or r["usage"]["llm_calls"]!=23 or r["usage"].get("length_stops",0)
            or "Error in memory evolution" in (folder/"a_mem.log").read_text()):
        raise ValueError("incomplete bounded evolution")
    print("A-Mem bounded verified", r["seconds"])


if __name__=="__main__":
    verify_bounded(HERE/"out_bounded")

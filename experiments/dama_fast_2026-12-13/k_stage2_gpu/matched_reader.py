"""Read only prechecked uncached dev prompts from the two matched CPU jobs."""
import hashlib
import json
from pathlib import Path


def fingerprint(bench, row):
    return hashlib.sha256(json.dumps([bench, row["qid"], row["question"], row.get("date"),
                                      row["packet"], row["rules"]], ensure_ascii=True).encode()).hexdigest()


def select(inputs, root, expected, default_rules, filename="matched.json"):
    result = {"lme": [], "locomo": [], "beam": []}
    found = set()
    for path in inputs.rglob(filename):
        for r in json.loads(path.read_text())["rows"]:
            bench = r.get("bench","lme")
            key = (bench,r["qid"],r["policy"])
            if key not in expected:
                continue
            if default_rules is not None:
                assert r["rules"]==default_rules[bench]
            assert r["budget_tokens"]<=1500
            if bench not in found:
                source, = inputs.rglob(f"deadline_{bench}_complete.json")
                rows = json.loads(source.read_text())
                assert sorted(x["qid"] for x in rows)==sorted(json.loads((root/f"{bench}_qids.json").read_text()))
                found.add(bench)
                result[bench] = {x["qid"]: x for x in rows}
            base = result[bench][r["qid"]]
            assert base["question"]==r["question"]
            row = dict(base, packet=r["packet"], rules=r["rules"], rendered_tokens=r["rendered_tokens"])
            for field in ("answer","score","qwen_label","llama_label","correct","qwen_correct",
                          "judge_raw","judge_unparsed","f1","qwen_label_unparsed","llama_label_unparsed"):
                row.pop(field,None)
            digest = fingerprint(bench,row)
            assert digest==expected.pop(key)
            yield bench,row
    assert not expected, "Missing requested development inputs"


def matched_packets():
    from dama_model.memory import READER_RULES
    from dmbm.beam import READER_SYSTEM
    root = Path(__file__).resolve().parent
    expected = {(b,q,p): h for b,q,p,h in json.loads((root/"pending.json").read_text())}
    assert expected
    rules = dict(lme=READER_RULES["assistant"],locomo=READER_RULES["two_people"],beam=READER_SYSTEM)
    jobs = {b:[] for b in rules}
    for b,r in select(Path("/kaggle/input"),root,expected,rules):
        jobs[b].append(r)
    print("uncached counts", {b:len(v) for b,v in jobs.items()}, flush=True)
    return jobs, {"matched_"+b:v for b,v in jobs.items() if v}

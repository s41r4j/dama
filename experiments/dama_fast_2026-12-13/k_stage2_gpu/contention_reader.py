"""Join the exact dev inputs from independent CPU kernels by source and digest."""
import json
from pathlib import Path
from matched_reader import fingerprint


def assemble(inputs,root,manifest):
    sources={}
    for name,source in (("expiry.json",None),("contention.json","concurrent"),("reverse.json","reverse")):
        for file in inputs.rglob(name):
            data=json.loads(file.read_text())
            i=data["replica"] if source is None else source
            assert i not in sources
            sources[i]={(r["bench"],r["qid"],r["policy"]):r for r in data["rows"]}
            assert len(sources[i])==len(data["rows"])==(2096 if source is None else 2460)
    assert set(sources)=={0,1,"concurrent","reverse"}
    if any(str(item[0]).startswith("factorial_") for item in manifest):
        for n in (0,1):
            name=f"factorial_{n}"
            path,=inputs.rglob(name+".json")
            data=json.loads(path.read_text())
            assert data["replica"]==n
            sources[name]={(r["bench"],r["qid"],r["policy"]+":"+r["block"].split("-")[-1]):r
                           for r in data["rows"]}
            assert len(sources[name])==len(data["rows"])==4800
    jobs={b:[] for b in ("lme","locomo","beam")}
    base={}
    for b in jobs:
        path,=inputs.rglob(f"deadline_{b}_complete.json")
        rows=json.loads(path.read_text())
        assert sorted(r["qid"] for r in rows)==sorted(json.loads((root/f"{b}_qids.json").read_text()))
        base[b]={r["qid"]:r for r in rows}
        assert len(base[b])==len(rows)
    seen=set()
    for i,b,q,p,digest in manifest:
        r=sources[i][b,q,p]
        assert r["question"]==base[b][q]["question"] and r["rules"]
        assert 0<r["rendered_tokens"]<=1500 and 0<r["budget_tokens"]<=1500
        row=dict(base[b][q],packet=r["packet"],rules=r["rules"],rendered_tokens=r["rendered_tokens"])
        for field in ("answer","score","qwen_label","llama_label","correct","qwen_correct",
                      "judge_raw","judge_unparsed","f1","qwen_label_unparsed","llama_label_unparsed"):
            row.pop(field,None)
        assert fingerprint(b,row)==digest and digest not in seen
        seen.add(digest)
        jobs[b].append(row)
    assert seen and all(jobs.values())
    return jobs


def compact_jobs():
    root=Path(__file__).resolve().parent
    jobs=assemble(Path("/kaggle/input"),root,json.loads((root/"compact_keys.json").read_text()))
    return jobs,{"contention_"+b:v for b,v in jobs.items()}

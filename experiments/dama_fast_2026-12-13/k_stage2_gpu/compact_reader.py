"""Build changed dev prompts from the two immutable matched CPU outputs."""
import json
from pathlib import Path
from matched_reader import fingerprint

HEADER = "MEMORY LINES (exact words, by date):\n"


def compact_text(r):
    # Saved rows have no line offsets. Reject ambiguous boundaries, including quoted ones.
    text = r["packet"]
    assert text.startswith(HEADER)
    body = "\n" + text[len(HEADER):]
    start = 0
    parts = []
    for tid in r["ids"]:
        marker = f"\n[m:{tid}] "
        assert body.count(marker)==1
        offset = body.index(marker, start)
        parts.append(body[start:offset])
        start = offset + len(marker)
    assert parts and not parts[0]
    return HEADER + "\n".join(parts[1:] + [body[start:]])


def assemble(paths, sources, frozen, count=None):
    base = {}
    for b,source in sources.items():
        rows = json.loads(source.read_text())
        assert sorted(r["qid"] for r in rows)==sorted(json.loads((frozen/f"{b}_qids.json").read_text()))
        base[b] = {r["qid"]:r for r in rows}
    jobs = {b:[] for b in base}
    mapping = {}
    unique = set()
    for path in paths:
        for r in json.loads(path.read_text())["rows"]:
            if r["rendered_tokens"] <= 1500:
                continue
            b,q = r.get("bench","lme"), r["qid"]
            old = base[b][q]
            assert old["question"]==r["question"]
            text = compact_text(r)
            row = dict(old,packet=text,rules=r["rules"])
            if count:
                row["rendered_tokens"]=count(text)
                assert row["rendered_tokens"]<=1500
            else:
                row.pop("rendered_tokens",None)
            for field in ("answer","score","qwen_label","llama_label","correct","qwen_correct",
                          "judge_raw","judge_unparsed","f1","qwen_label_unparsed","llama_label_unparsed"):
                row.pop(field,None)
            digest = fingerprint(b,row)
            key = (b,q,r["policy"])
            assert key not in mapping
            mapping[key] = digest
            if digest not in unique:
                unique.add(digest)
                jobs[b].append(row)
    assert len(mapping)==814
    return jobs, mapping


def compact_jobs():
    from dama_model.memory import ntok
    root=Path(__file__).resolve().parent
    inputs=Path("/kaggle/input")
    sources={}
    for b in ("lme","locomo","beam"):
        sources[b],=inputs.rglob(f"deadline_{b}_complete.json")
    jobs,mapping=assemble(inputs.rglob("matched.json"),sources,root,ntok)
    assert sorted(mapping.values())==json.loads((root/"compact_keys.json").read_text())
    return jobs, {"compact_"+b:v for b,v in jobs.items()}


if __name__=="__main__":
    fast=Path(__file__).resolve().parents[1]
    dest=fast/"k_compact_reader_23"
    dest.mkdir(exist_ok=True)
    jobs,mapping=assemble([fast/f/"matched.json" for f in ("out_matched_22","out_cross_22")],
        {b:fast/"out_kaggle_stage2"/f"deadline_{b}_complete.json" for b in ("lme","locomo","beam")},
        fast/"out_colab_stage1b")
    (dest/"compact_keys.json").write_text(json.dumps(sorted(mapping.values())))
    print(len(mapping),len(set(mapping.values())),{b:len(v) for b,v in jobs.items()})

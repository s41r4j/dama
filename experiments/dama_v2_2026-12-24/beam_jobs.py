"""Build new inputs only from pinned BEAM dev data and the private packet output."""
import hashlib
import json
from pathlib import Path


def compact_jobs():
    from dmbm import beam
    from dama_model.memory import render_packet_lines, compact_packet_ids, ntok
    inputs=Path("/kaggle/input")
    source,=inputs.rglob("packets.json")
    selections={r["qid"]:r for r in json.loads(source.read_text())}
    manifest=json.loads(Path(__file__).with_name("compact_keys.json").read_text())
    todo={(q,a):h for q,a,h in manifest}
    assert len(todo)==len(manifest) and len(selections)==530
    jobs=[]
    for split,start,stop in [("100K",2,20),("500K",0,35)]:
        path,=inputs.rglob(f"beam_{split}.parquet")
        assert beam.sha256(path)==beam.FILES[split][1]
        for raw in beam.load(path)[start:stop]:
            conv=beam.conversation(raw,split)
            by={t["dia"]:t for t in conv["turns"]}
            for q in beam.questions(raw,conv["hid"]):
                for a in ("base","swap_diverse"):
                    key=q["qid"],a
                    if key not in todo:
                        continue
                    arm=selections[q["qid"]]["arms"][a]
                    ids=arm["ids"]
                    lines=[]
                    text,cost=render_packet_lines(by,ids,rendered_lines=lines)
                    text,n=compact_packet_ids(lines,ids,1500,text,ntok(text))
                    assert n==arm["rendered"]<=1500 and cost==arm["used"]<=1500
                    assert hashlib.sha256(text.encode()).hexdigest()==arm["sha"]==todo.pop(key)
                    jobs.append(dict(q,bench="beam",packet=text,rules=beam.READER_SYSTEM,rendered_tokens=n))
    assert not todo
    print("verified",len(jobs),"new inputs",flush=True)
    return dict(lme=[],locomo=[],beam=jobs),{"v2":jobs}

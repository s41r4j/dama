"""Replay both matched outputs, parsing only known, unique line boundaries."""
import json
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from dama_model.memory import compact_packet_ids, ntok, PACKET_HEAD

output = {}
seen = set()
for path in Path("/kaggle/input").rglob("matched.json"):
    for row in json.loads(path.read_text())["rows"]:
        ids = row["ids"]
        text = row["packet"]
        baseline = ntok(text)
        assert text.startswith(PACKET_HEAD) and baseline == row["rendered_tokens"]
        body = text[len(PACKET_HEAD):]
        markers = [f"[m:{i}] " for i in ids]
        framed = "\n"+body
        assert all(framed.count("\n"+m)==1 for m in markers)
        offsets = [framed.index("\n"+m) for m in markers]
        assert offsets == sorted(offsets)
        lines = [body[a:b-1] for a,b in zip(offsets,offsets[1:]+[len(body)+1])]
        assert "\n".join(lines)==body
        start = perf_counter()
        compact, count = compact_packet_ids(lines, ids, 1500, text, baseline)
        ms = (perf_counter()-start)*1000
        assert count == ntok(compact) and count <= baseline
        if compact != text:
            assert baseline>1500
            assert compact==PACKET_HEAD+"\n".join(l[len(m):] for l,m in zip(lines,markers))
        bench = row.get("bench","lme")
        group = row["hid"].split(":")[0] if bench=="beam" else bench
        key = (row["policy"],bench,row["qid"])
        assert key not in seen
        seen.add(key)
        for name in ("all",group):
            output.setdefault(row["policy"]+"_"+name,[]).append((baseline,count,ms))
report={}
for name,rows in output.items():
    changed=[t for b,c,t in rows if b!=c]
    report[name]=dict(n=len(rows),before=sum(b>1500 for b,c,t in rows),after=sum(c>1500 for b,c,t in rows),
        changed=len(changed),saved=sum(b-c for b,c,t in rows),max_tokens=max(c for b,c,t in rows),
        changed_p95_ms=quantiles(changed,n=100,method="inclusive")[94] if len(changed)>1 else None)
assert report["off_all"]["n"]==report["adaptive_all"]["n"]==1048
Path("/kaggle/working/compact.json").write_text(json.dumps(report,indent=2))

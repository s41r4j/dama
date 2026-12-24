"""Generate two private CPU replications, reversing order within each stratum."""
import ast,base64,json
from pathlib import Path
src=Path("k_reserve_23")
for replica in (0,1):
    dest=Path(f"k_line_count_{replica}")
    dest.mkdir()
    meta=json.loads((src/"kernel-metadata.json").read_text())
    meta.update(id=f"anonymousus3r/dama-line-count-{replica}",title=f"DAMA Line Count {replica}")
    assert meta["is_private"] and not meta["enable_gpu"]
    s=(src/meta["code_file"]).read_text()
    memory=Path("../../code/dama_model/memory.py").read_bytes()
    i=s.index("MEMORY_SOURCE =")
    s=s[:i]+"MEMORY_SOURCE = "+repr(base64.b64encode(memory).decode())+s[s.index("\n",i):]
    def sub(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('    rows, preparation = [], []','''    from collections import Counter
    from dama_model.memory import ntok, PACKET_HEAD, compact_packet_ids
    import platform
    strata=Counter()
    rows, preparation = [], []''')
    sub('            policies = ("10ms", "5ms")','''            policies = ("base", "counted")
        group=e["hid"].split(":")[0] if bench=="beam" else bench
        strata[group]+=1''')
    sub('policies[::-1] if i % 2','policies[::-1] if (strata[group]+'+str(replica)+') % 2')
    sub('render_reserve_ms=int(policy[:-2])','render_reserve_ms=10')
    sub('lines = m.prepare_annotations()', '''lines = m.prepare_annotations(count_tokens=policy=="counted")
                    assert len(m._annotation_counts)==(lines if policy=="counted" else 0)''')
    sub('                for qid, q, evidence in questions:', '''                first=len(rows)
                for qid, q, evidence in questions:''')
    sub('            finally:\n                m.close()',r'''                # Outside the timed loop, compare all packets to the full tokenizer.
                for row in rows[first:]:
                    raw_lines=[m._annotations[d] for d in row["ids"]]
                    text=PACKET_HEAD+"\n".join(raw_lines)
                    exact=compact_packet_ids(raw_lines,row["ids"],m.budget,text,ntok(text))
                    assert exact==(row["packet"],row["rendered_tokens"]), (bench,policy,i)
                    assert exact[1]<=1500
            finally:
                m.close()''')
    sub('target = "reserve.json"','target = "line_count.json"')
    sub('dict(rows=rows,preparation=preparation,','dict(replica='+str(replica)+',host=platform.node(),rows=rows,preparation=preparation,')
    ast.parse(s)
    (dest/meta["code_file"]).write_text(s)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))

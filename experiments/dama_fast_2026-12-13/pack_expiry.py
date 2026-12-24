"""Generate balanced private CPU runs with a common selector-worker timing probe."""
import ast,base64,json
from pathlib import Path
for n in (0,1):
    src=Path(f"k_line_count_{n}")
    dest=Path(f"k_expiry_{n}")
    dest.mkdir()
    meta=json.loads((src/"kernel-metadata.json").read_text())
    meta.update(id=f"anonymousus3r/dama-expiry-{n}",title=f"DAMA Expiry {n}")
    assert meta["is_private"] and not meta["enable_gpu"]
    s=(src/meta["code_file"]).read_text()
    for name in ("fast","memory"):
        i=s.index(name.upper()+"_SOURCE =")
        blob=Path(f"../../code/dama_model/{name}.py").read_bytes()
        ast.parse(blob)
        s=s[:i]+name.upper()+"_SOURCE = "+repr(base64.b64encode(blob).decode())+s[s.index("\n",i):]
    def sub(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('("base", "counted")','("base", "expiry")')
    sub('render_reserve_ms=10, advice_mode','render_reserve_ms=10, stop_expired=policy=="expiry", advice_mode')
    sub('lines = m.prepare_annotations(count_tokens=policy=="counted")','lines = m.prepare_annotations()')
    sub('assert len(m._annotation_counts)==(lines if policy=="counted" else 0)','assert not m._annotation_counts')
    sub('                first=len(rows)','''                first=len(rows)
                # Bind a unique trace at submission so late work cannot be
                # charged to the next question. Both arms use the same probe.
                original=m._score
                import concurrent.futures
                workers=[]
                pool=m._deadline_pool
                class Probe:
                    def submit(self,fn,fut,score,batch,store):
                        trace=current
                        def measured(*args):
                            trace["start"]=time.perf_counter()
                            try:
                                return score(*args)
                            except concurrent.futures.TimeoutError:
                                trace["expired"]=True
                                raise
                            finally:
                                trace["end"]=time.perf_counter()
                        workers.append(pool.submit(fn,fut,measured,batch,store))
                m._deadline_pool=Probe()''')
    sub('                    pk = m.packet(q, style)','''                    current={"begin":start}
                    pk = m.packet(q, style)
                    current["returned"]=time.perf_counter()''')
    sub('question=q, ms=elapsed','trace=current, question=q, ms=elapsed')
    sub('                # Outside the timed loop','''                for worker in workers:
                    worker.result(timeout=30)
                # Outside the timed loop''')
    sub('target = "line_count.json"','target = "expiry.json"')
    ast.parse(s)
    (dest/meta["code_file"]).write_text(s)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))

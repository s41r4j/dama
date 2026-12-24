"""Build private two-stream dev comparison from the verified expiry package."""
import ast, json
from pathlib import Path
src=Path("k_expiry_0")
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="anonymousus3r/dama-contention-dec24",title="DAMA Contention Dec24")
assert meta["is_private"] and not meta["enable_gpu"]
s=(src/meta["code_file"]).read_text()
a=s.index("    random.Random(20261222)")
b=s.index('"""Compare CPU inference',a)
s=s[:a]+'''
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from itertools import permutations
    import platform, threading
    import dama_model.memory as mem
    from dama_model.memory import ntok, PACKET_HEAD, compact_packet_ids
    cb=model.fast.colbert
    spin=cb._q_sess
    cb.use_onnx(work/"ort"/f"colbert_{cb.kind}_{cb.fingerprint()[:12]}_int8.onnx",
                threads=2, quantize="int8", spin=False)
    quiet=cb._q_sess
    tls=threading.local()
    clock=time.perf_counter
    class Probe:
        def __init__(self,pool,key):
            self.pool,self.key=pool,key
        def submit(self,fn,*args):
            t=tls.trace
            k=self.key
            t[k+"queued"]=clock()
            def run():
                t[k+"start"]=clock()
                try:
                    return fn(*args)
                finally:
                    t[k+"end"]=clock()
            f=self.pool.submit(run)
            tls.jobs.append((k,t,f))
            return f
    mem._QUERY_EXECUTOR=Probe(mem._QUERY_EXECUTOR,"q")
    def prepare(e):
        bench=e["bench"]
        if bench=="beam":
            folder=beam_path.parent/"beam_indexes"/e["directory"]
            raw,qs=groups.pop(e["hid"])
            turns=turns_of(raw)
        else:
            folder=root/"dev_indexes"/e["directory"]
            turns,qs=json.loads((folder/"inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns,sort_keys=True).encode()).hexdigest()==e["turns_sha256"]
        assert [x[0] for x in qs]==e["qids"]
        m=DamaMemory(model.encode_docs,model.encode_query,fast=model.fast,parallel_queries=True,
                     render_reserve_ms=10,advice_mode="adaptive",compact_ids=True)
        m.add(turns)
        DamaHub._restore_indexes(m,folder,e)
        assert not m._needs_build()
        m.prepare_annotations()
        m._deadline_pool=Probe(m._deadline_pool,"s")
        return m,qs,e
    def stream(lane,scope,gate,policy,position,block):
        m,qs,e=scope
        bench=e["bench"]
        style="two_people" if bench=="locomo" else "assistant"
        tls.jobs=[]
        tls.trace={}
        m.stop_expired=policy!="base"
        m.deadline_ms=None
        m.packet("When did the conversation begin?",style)
        m.deadline_ms=100
        result=[]
        gate.wait(timeout=60)
        for qid,q,evidence in qs:
            t=tls.trace={}
            t["begin"]=clock()
            pk=m.packet(q,style)
            t["returned"]=clock()
            assert pk["tokens"]<=1500 and pk["ms"]["index"]==0
            ids={d.rsplit(":",1)[0] if bench=="beam" else base_id(d) for d in pk["ids"]}
            result.append(dict(bench=bench,hid=e["hid"],qid=qid,question=q,block=block,lane=lane,
                policy=policy,position=position,trace=t,ms=1000*(t["returned"]-t["begin"]),
                packet=pk["text"],ids=pk["ids"],degraded=pk["degraded"],stages=pk["ms"],
                rendered_tokens=pk["rendered_tokens"],budget_tokens=pk["tokens"],
                evidence_all=set(map(str,evidence))<=ids if evidence else None,
                rules=READER_SYSTEM if bench=="beam" else m.messages(q,style,packet=pk)[0]["content"]))
        for k,t,f in tls.jobs:
            if f.cancelled():
                t[k+"cancelled"]=True
            else:
                f.result(timeout=30)
        return result
    strata=defaultdict(list)
    for e in entries:
        if e["bench"]!="lme":
            strata[e["hid"].split(":")[0] if e["bench"]=="beam" else "locomo"].append(e)
    orders=list(permutations(("base","expiry","yield")))
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for group,es in sorted(strata.items()):
            es.sort(key=lambda e:(len(e["qids"]),e["hid"]))
            for i in range(0,len(es)-1,2):
                block=f"{group}-{i//2}"
                scopes=[prepare(e) for e in es[i:i+2]]
                for pos,p in enumerate(orders[(i//2)%6]):
                    cb._q_sess=quiet if p=="yield" else spin
                    gate=threading.Barrier(2)
                    jobs=[pool.submit(stream,j,x,gate,p,pos,block) for j,x in enumerate(scopes)]
                    batches=[job.result() for job in jobs]
                    for (m,_,_),batch in zip(scopes,batches):
                        for r in batch:
                            lines=[m._annotations[d] for d in r["ids"]]
                            text=PACKET_HEAD+"\\n".join(lines)
                            assert compact_packet_ids(lines,r["ids"],1500,text,ntok(text))==(r["packet"],r["rendered_tokens"])
                            assert r["rendered_tokens"]<=1500
                        rows.extend(batch)
                for m,_,_ in scopes:
                    m.close()
                print(block,len(rows),flush=True)
    assert len(rows)==3*820
    (OUT/"contention.json").write_text(json.dumps(dict(rows=rows,model=manifest["model"],
        host=platform.node(),affinity=len(os.sched_getaffinity(0)),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))

'''+s[b:]
ast.parse(s)
dest=Path("k_contention")
dest.mkdir()
(dest/meta["code_file"]).write_text(s)
(dest/"kernel-metadata.json").write_text(json.dumps(meta))

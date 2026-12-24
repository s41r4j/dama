"""Real CPU Arm B indexes with 16 distinct questions, skew, writes and deadlines."""
def sweep(mode, work, data, root):
    import numpy as np
    import torch
    import resource
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory, base_id

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work/"B", device="cpu", onnx_dir=work/"ort",
                            onnx_quant="int8", bge_threads=1, colbert_spin=False)
    manifest=json.loads((root/"dev_index_manifest.json").read_text())
    assert model.fast.fingerprint()==manifest["model"]
    config=dict(encoder_batch_size=1, parallel_queries=True, token_workers=2,
                pool_workers=1, cache_annotations=True, cache_size=0,
                render_reserve_ms=10, compact_ids=True)
    report=dict(affinity=len(os.sched_getaffinity(0)), config=config, results=[])
    def save():
        report["peak_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (OUT/"hot.json").write_text(json.dumps(report,indent=2))
    def signature(p):
        return p["ids"],p["text"],p["tokens"],p["rendered_tokens"]

    with DamaHub(model.encode_docs, model.encode_query, fast=model.fast, **config) as hub:
        questions={}
        refs={}
        evidence={}
        for entry in manifest["histories"]:
            if entry["bench"]!="locomo":
                continue
            name=entry["hid"]
            folder=root/"dev_indexes"/entry["directory"]
            turns, qs=json.loads((folder/"inputs.json").read_text())
            assert hashlib.sha256(json.dumps(turns,sort_keys=True).encode()).hexdigest()==entry["turns_sha256"]
            assert [q[0] for q in qs]==entry["qids"]
            hub.add(name,turns,index_now=False)
            m=hub._scopes[name]
            hub._restore_indexes(m,folder,entry)
            assert not m._needs_build()
            hub.prepare_annotations(name)
            for _,q,gold in qs:
                evidence.setdefault((name,q),set(map(str,gold)))
            questions[name]=list(dict.fromkeys(q for _,q,_ in qs))[:32]
            assert len(questions[name])==32
            for q in questions[name]:
                refs[name,q]=signature(m.packet(q))
        assert len(questions)==4
        hot,*other=sorted(questions)
        agents=[hub.agent(str(i),read=questions) for i in range(16)]
        writer=hub.agent("writer",write=[hot])
        def measure(kind,n,rounds,shift=0):
            times=[]
            mismatch=late=empty=degraded=over=0
            annotated=covered=lexical=0
            for rnd in range(rounds):
                selected=[]
                for i in range(n):
                    scope=other[(i-12)%3] if kind=="skew" and i>=12 else hot
                    q=questions[scope][(shift+rnd*5+i)%32]
                    selected.append((scope,q))
                results,_=burst([lambda j=j,s=s,q=q: agents[j].packet(s,q)
                                 for j,(s,q) in enumerate(selected)])
                for (pk,ms),key in zip(results,selected):
                    times.append(ms)
                    late+=ms>100
                    degraded+=pk["degraded"]
                    empty+=not pk["ids"]
                    over+=pk["rendered_tokens"]>1500
                    mismatch+=signature(pk)!=refs[key]
                    lexical+=pk.get("degraded_reason")=="lexical"
                    if evidence[key]:
                        annotated+=1
                        covered+=evidence[key]<={base_id(t) for t in pk["ids"]}
                    assert set(pk["ids"])<=hub._scopes[key[0]]._turn_by_id.keys()
            report["results"].append(dict(kind=kind,n=n,deadline=hub.deadline_ms,reads=len(times),
                p95=float(np.percentile(times,95)),late=late,degraded=degraded,empty=empty,
                over=over,changed=mismatch,lexical=lexical,reserve=hub.lexical_reserve_ms,
                annotated=annotated,covered=covered))
            save()
        for n in (1,4,16):
            measure("hot",n,32 if n==1 else 6)
        measure("skew",16,6)
        # New synthetic turn on an actual restored scope. IDs are reused only after delete.
        probes=[f"Which colour was chosen for the zephyr locker badge? Detail {i}" for i in range(16)]
        def snapshots():
            return [signature(hub._scopes[hot].packet(q)) for q in probes]
        before=snapshots()
        initial=before
        for value in ("violet","orange"):
            for op in ("add","delete"):
                def change():
                    if op=="delete":
                        assert writer.delete(hot,["probe:1"])==1
                    else:
                        writer.add(hot,[dict(id="probe:1",session="probe",date="23 December 2026",
                            speaker="user",text=f"The zephyr locker badge colour is {value}.")])
                calls=[lambda i=i: agents[i].packet(hot,probes[i]) for i in range(16)]
                results,_=burst(calls+[change])
                after=snapshots()
                post,_=burst(calls)
                report.setdefault("writes",[]).append(dict(op=op,write_ms=results[-1][1],
                    affected=sum(a!=b for a,b in zip(before,after)),
                    invalid=sum(signature(p) not in (before[i],after[i]) for i,(p,_) in enumerate(results[:16])),
                    post_invalid=sum(signature(p)!=after[i] for i,(p,_) in enumerate(post)),
                    restored=after==initial if op=="delete" else None))
                before=after
                save()
        hub.deadline_ms=100
        for shift,variants in ((0,(0,40)),(16,(40,0))):
            for reserve in variants:
                hub.lexical_reserve_ms=reserve
                for n in (1,4,16):
                    measure("hot",n,16 if n==1 else 4,shift)
                measure("skew",16,4,shift)

"""Independent history warmups, paired 100 ms reads with balanced policy order."""
def sweep(mode, work, data, root):
    import random
    import resource
    import torch
    from dama_model.memory import DamaMemory, base_id
    from dama_model.hub import DamaHub
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work/"B", device="cpu", onnx_dir=work/"ort",
                            onnx_quant="int8", bge_threads=1, colbert_spin=True)
    manifest = json.loads((root/"dev_index_manifest.json").read_text())
    assert model.fast.fingerprint() == manifest["model"]
    pinned = FROZEN if isinstance(FROZEN, dict) else {"lme": FROZEN}
    entries = [e for e in manifest["histories"] if e["bench"] in pinned]
    if "beam" in pinned:
        from build_rows import turns_of
        from eval_stage1b import benchmark
        from dmbm.beam import READER_SYSTEM
        beam_path, = Path("/kaggle/input").rglob("beam_index_manifest.json")
        beam = json.loads(beam_path.read_text())
        assert beam["model"] == manifest["model"]
        entries.extend(dict(e, bench="beam") for e in beam["histories"])
        groups = {hid: (raw, qs) for hid, raw, qs in benchmark("beam", data)}
    random.Random(20261222).shuffle(entries)
    rows, preparation = [], []
    for i, e in enumerate(entries):
        bench = e["bench"]
        style = "two_people" if bench == "locomo" else "assistant"
        if bench == "beam":
            folder = beam_path.parent/"beam_indexes"/e["directory"]
            raw, questions = groups.pop(e["hid"])
            turns = turns_of(raw)
        else:
            folder = root/"dev_indexes"/e["directory"]
            turns, questions = json.loads((folder/"inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        assert [q[0] for q in questions] == e["qids"]
        policies = ("adaptive",) if COMPACT_LIVE else ("off", "adaptive")
        if PREPARED:
            policies = ("live", "prepared")
        for position, policy in enumerate(policies[::-1] if i % 2 else policies):
            m = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast,
                           parallel_queries=True, render_reserve_ms=10, advice_mode="adaptive" if PREPARED else policy, compact_ids=COMPACT_LIVE)
            try:
                start = time.perf_counter()
                m.add(turns)
                DamaHub._restore_indexes(m, folder, e)
                assert not m._needs_build()
                restore = 1000 * (time.perf_counter()-start)
                if policy == "prepared":
                    start = time.perf_counter()
                    lines = m.prepare_annotations()
                    prep_ms = 1000 * (time.perf_counter()-start)
                    preparation.append(dict(bench=bench, hid=e["hid"], lines=lines, prep_ms=prep_ms,
                        payload_bytes=sum(len(line.encode()) for line in m._annotations.values())))
                warm = "When did the conversation begin?"
                assert all(q != warm for _, q, _ in questions)
                m.packet(warm, style)
                m.deadline_ms = 100
                for qid, q, evidence in questions:
                    start = time.perf_counter()
                    pk = m.packet(q, style)
                    elapsed = 1000 * (time.perf_counter()-start)
                    assert pk["tokens"] <= 1500 and pk["ms"]["index"] == 0
                    gold = set(map(str, evidence))
                    packed = {tid.rsplit(":",1)[0] if bench=="beam" else base_id(tid) for tid in pk["ids"]}
                    rows.append(dict(bench=bench, qid=qid, hid=e["hid"], policy=policy, position=position,
                        question=q, ms=elapsed, restore_ms=restore, stages=pk["ms"],
                        degraded=pk["degraded"], packet=pk["text"], ids=pk["ids"],
                        rendered_tokens=pk["rendered_tokens"], budget_tokens=pk["tokens"],
                        evidence_all=gold <= packed if gold else None,
                        rules=READER_SYSTEM if bench=="beam" else m.messages(q,style,packet=pk)[0]["content"]))
            finally:
                m.close()
        if i % 40 == 0:
            print(i, len(rows), flush=True)
    for policy in policies:
        for bench, ids in pinned.items():
            assert sorted(r["qid"] for r in rows if r["policy"] == policy and r["bench"] == bench) == sorted(ids)
    target = "compact_live.json" if COMPACT_LIVE else "matched.json"
    if PREPARED:
        target = "prepared.json"
    (OUT/target).write_text(json.dumps(dict(rows=rows,preparation=preparation, model=manifest["model"], compact_ids=COMPACT_LIVE,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, affinity=len(os.sched_getaffinity(0)))))

def sweep(mode, work, data, root):
    import torch
    from dama_model.memory import DamaMemory, base_id, render, PACKET_HEAD, ntok
    from dama_model.hub import DamaHub
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work/"B", device="cpu", onnx_dir=work/"ort",
                            onnx_quant="int8", bge_threads=1, colbert_spin=True)
    manifest = json.loads((root/"dev_index_manifest.json").read_text())
    assert model.fast.fingerprint() == manifest["model"]
    source, = Path("/kaggle/input").rglob("cpu_packets.json")
    timed = {r["qid"]:r for r in json.loads(source.read_text())["rows"] if r["bench"]=="lme" and r["deadline"]==100}
    results = []
    for e in manifest["histories"]:
        if e["bench"] != "lme":
            continue
        folder = root/"dev_indexes"/e["directory"]
        turns, questions = json.loads((folder/"inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        m = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast, parallel_queries=True, render_reserve_ms=10, advice_mode="adaptive")
        m.add(turns)
        DamaHub._restore_indexes(m, folder, e)
        assert not m._needs_build()
        for qid, q, evidence in questions:
            ref = timed[qid]
            assert ref["question"] == q
            samples = {}
            for mode, deadline in (("replay", 0 if ref["degraded"] else None), ("live", 100)):
                m.deadline_ms = deadline
                start = time.perf_counter()
                pk = m.packet(q, "assistant")
                elapsed = 1000 * (time.perf_counter() - start)
                assert pk["tokens"] <= 1500 and pk["ms"]["index"] == 0
                if mode == "replay":
                    assert pk["degraded"] == ref["degraded"]
                samples[mode] = dict(ms=elapsed, degraded=pk["degraded"], packet=pk["text"],
                    rendered_tokens=pk["rendered_tokens"], budget_tokens=pk["tokens"],
                    rules=m.messages(q,"assistant",packet=pk)[0]["content"])
            results.append(dict(qid=qid, question=q, **samples))
        m.close()
    assert sorted(r["qid"] for r in results) == sorted(FROZEN)
    (OUT/"adaptive.json").write_text(json.dumps(results))

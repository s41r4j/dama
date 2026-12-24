"""Dev-only packing screen. Never use evidence or benchmark labels to rank lines."""
def variants(x, scores, turns):
    import numpy as np
    from dama_model.metrics import pack, pack_diverse
    cost = x["cost"]
    user = np.array([t["speaker"].lower() == "user" for t in turns])
    cheap = np.sqrt(100 / np.maximum(40, cost))
    for name, s in (("normal", scores), ("fallback", x["rrf"])):
        s = np.asarray(s, dtype=float)
        yield name, pack(s, cost, 1500)
        for key, weight in (("short", cheap), ("user", 1 + user * .5),
                            ("both", cheap * (1 + user * .5))):
            yield name + "_" + key, pack(s * weight, cost, 1500)
        yield name + "_dates", pack_diverse(s, cost, [t["date"] for t in turns], 1500)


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
    results = []
    for e in manifest["histories"]:
        if e["bench"] != "lme":
            continue
        folder = root/"dev_indexes"/e["directory"]
        turns, questions = json.loads((folder/"inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        m = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast)
        m.add(turns)
        DamaHub._restore_indexes(m, folder, e)
        assert not m._needs_build()
        for qid, q, evidence in questions:
            rows, ms = m._prepare([q])
            probs, win = m._score(rows)
            x = rows[0]
            pool = [m._turns[i] for i in x["idx"]]
            packets = {}
            for key, indices in variants(x, probs[0], pool):
                chosen = [pool[i] for i in sorted(indices)]
                text = PACKET_HEAD + "\n".join(render(t, True) for t in chosen)
                ids = {base_id(t["dia"]) for t in chosen}
                budget = sum(x["cost"][i] for i in indices)
                assert budget <= 1500
                packets[key] = dict(packet=text, rendered_tokens=ntok(text), budget_tokens=budget,
                                    evidence_all=set(map(str, evidence)) <= ids if evidence else None)
            results.append(dict(qid=qid, question=q, variants=packets))
        m.close()
        if len(results) % 50 == 0:
            print(len(results), flush=True)
    assert sorted(r["qid"] for r in results) == sorted(FROZEN)
    (OUT/"recovery.json").write_text(json.dumps(results))

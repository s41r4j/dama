"""Experimental BEAM candidate selection. No labels used at retrieval time."""
from collections import Counter, defaultdict


class MessagePool:
    def __init__(self, turns):
        from dama_model.hybrid import SparseIndex
        self.ids = [t['dia'].rsplit(':',1)[0] for t in turns]
        self.chunks = defaultdict(list)
        for i, key in enumerate(self.ids):
            self.chunks[key].append(i)
        self.keys = list(self.chunks)
        self.index = SparseIndex()
        self.index.add(" ".join(turns[i]['text'] for i in group) for group in self.chunks.values())

    def rank(self, question, line_scores):
        import numpy as np
        scores = self.index.bm25(question)
        for j in np.argsort(-scores, kind="stable"):
            if scores[j] <= 0:
                break
            yield max(self.chunks[self.keys[j]], key=lambda i: line_scores[i])


def exchange(original, ranked, messages, costs, reserve=1400):
    """Replace the lowest-ranked duplicate chunks without losing a represented message."""
    counts = Counter(messages[i] for i in original)
    spare = []
    for i in original:
        if counts[messages[i]] > 1:
            spare.append(i)
    removed, added = set(), []
    credit = spent = 0
    for i in ranked:
        mid = messages[i]
        if mid in counts or spent + costs[i] > reserve:
            continue
        while credit < costs[i] and spare:
            j = spare.pop()
            key = messages[j]
            if counts[key] > 1:
                removed.add(j)
                counts[key] -= 1
                credit += costs[j]
        if credit < costs[i]:
            continue
        counts[mid] = 1
        added.append(i)
        spent += costs[i]
        credit -= costs[i]
    for i in original:
        if i in removed and costs[i] <= credit:
            removed.remove(i)
            credit -= costs[i]
    return [i for i in original if i not in removed] + added


def sweep(mode, work, data, root):
    import numpy as np
    import torch
    from dama_model.memory import DamaMemory
    from dama_model.hub import DamaHub
    from build_rows import turns_of
    from eval_stage1b import benchmark
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = DamaMemory.load(fast_dir=work/"B", device="cpu", onnx_dir=work/"ort",
                            onnx_quant="int8", bge_threads=1, colbert_spin=True)
    manifest = json.loads((root/"beam_index_manifest.json").read_text())
    assert model.fast.fingerprint() == manifest["model"]
    groups = {hid: (raw, qs) for hid,raw,qs in benchmark("beam",data)}
    results = []
    for e in manifest["histories"]:
        raw, qs = groups.pop(e["hid"])
        turns = turns_of(raw)
        assert hashlib.sha256(json.dumps(turns,sort_keys=True).encode()).hexdigest()==e["turns_sha256"]
        assert [x[0] for x in qs]==e["qids"]
        m = DamaMemory(model.encode_docs,model.encode_query,fast=model.fast)
        m.add(turns)
        DamaHub._restore_indexes(m, root/"beam_indexes"/e["directory"],e)
        assert not m._needs_build()
        pool = MessagePool(turns)
        cost = [min(int(x),200) for x in m._reader.ntok]
        for qid,q,ev in qs:
            (x,), _ = m._prepare([q],include_items=False)
            orig = [int(x["idx"][j]) for j in np.argsort(-x["rrf"].astype("float32"),kind="stable") if x["cap"][j]]
            bm = m._reader.sparse.bm25(q)
            lines = [int(i) for i in np.argsort(-bm,kind="stable") if bm[i]>0]
            arms = {"base":orig,"line":exchange(orig,lines,pool.ids,cost),
                    "message":exchange(orig,pool.rank(q,bm),pool.ids,cost)}
            gold = set(map(str,ev))
            rec = dict(qid=qid,hid=e["hid"],gold=len(gold))
            for name,idx in arms.items():
                mids = {pool.ids[i] for i in idx}
                used = sum(cost[i] for i in idx)
                assert used <= sum(cost[i] for i in orig) <= 14000
                assert {pool.ids[i] for i in orig} <= mids and len(idx)==len(set(idx))
                rec[name] = dict(hits=len(mids & gold),tokens=used, distinct=len(mids),
                    removed=len(set(orig)-set(idx)),added=len(set(idx)-set(orig)))
            results.append(rec)
        m.close()
        print("completed",len(results),flush=True)
    assert not groups and len(results)==530
    (OUT/"message.json").write_text(json.dumps(results))

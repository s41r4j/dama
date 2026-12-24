from message_pool import exchange
"""Follow-up on 530 pinned questions with the existing INT8 FastSelector."""
def packets(m, q, pool, cost):
    import hashlib
    from dataclasses import replace
    import numpy as np
    from dama_model.metrics import pack, pack_diverse
    from dama_model.memory import render_packet_lines, compact_packet_ids, ntok
    dense = m.encode_query([q])
    (x,), _ = m._prepare([q],qv=dense,include_items=False)
    r = m._reader
    orig = [int(x["idx"][j]) for j in np.argsort(-x["rrf"].astype("float32"),kind="stable") if x["cap"][j]]
    bm = r.sparse.bm25(q)
    ranked = [int(i) for i in np.argsort(-bm,kind="stable") if bm[i]>0]
    swapped = set(exchange(orig,ranked,pool.ids,cost))
    assert sum(cost[i] for i in swapped)<=sum(cost[i] for i in orig)<=14000
    # Compute features for new lines in a wider lexical pool. Keep original
    # features on unchanged lines. Preserve uncapped candidates for both arms.
    extra = swapped - set(orig)
    feat = dict(zip(x["idx"],x["feats"]))
    if extra:
        idx, values, _ = r.pool(q,dense[0],replace(r.cfg,bm25_k=len(bm)))
        feat.update((i,f) for i,f in zip(idx,values) if i in extra)
    ids = sorted((set(x["idx"])-set(orig)) | swapped)
    assert swapped <= set(ids)
    y = dict(q=q,idx=np.array(ids),cost=[int(r.ntok[i]) for i in ids],
             cap=np.array([i in swapped for i in ids]),feats=np.stack([feat[i] for i in ids]))
    records = {}
    for name, row in (("base",x),("swap",y)):
        (scores,), _ = m._score([row])
        mids = [pool.ids[i] for i in row["idx"]]
        for diverse in (False,True):
            order = (pack_diverse(scores,row["cost"],mids,1500,max_per_group=1)
                     if diverse else pack(scores,row["cost"],1500))
            chosen=[m._turns[row["idx"][j]]["dia"] for j in sorted(order)]
            lines=[]
            text, used=render_packet_lines(m._turn_by_id,chosen,rendered_lines=lines)
            text, n=compact_packet_ids(lines,chosen,1500,text,ntok(text))
            assert used<=1500
            records[name+("_diverse" if diverse else "")]=dict(ids=chosen,used=used,rendered=n,
                sha=hashlib.sha256(text.encode()).hexdigest())
    return records

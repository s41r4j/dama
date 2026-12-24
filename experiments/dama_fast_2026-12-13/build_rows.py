"""Pool rows for DAMA-fast: the shipped DamaMemory pool (bge-small, BM25, entity; 13 features; 14K read cap) plus
ColBERT-small MaxSim profiles. Sets: lme_dev (LongMemEval-S dev 218, the gate; labels only for scoring), m1 / m6 (the
generated training data that synth_ua was trained on). Output: cache/<set>.pkl = {"rows": [...], "line_means": {hid: (n, 96)}}.

usage: python build_rows.py SET [--device mps] [--limit N]     (env: DAMA_FAST_CACHE, DAMA_COLBERT_DIR, DAMA_LMEM_S)
On Kaggle the code and the generated data come from /kaggle/input (dama-code dataset, M1/M6 generation kernels).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from contextvars import ContextVar
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_K = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
ROOT = Path(min(_K, key=len)).parents[1] if _K else HERE.parents[1]
CODE = ROOT / "code" if (ROOT / "code").exists() else ROOT
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(ROOT / "experiments" / "v2_2026-10-28")); sys.path.insert(0, str(HERE))
CACHE = Path(os.environ.get("DAMA_FAST_CACHE", HERE / "cache"))
from dama_model.contract import strip_id                                 # noqa: E402
from dama_model.memory import DamaMemory, base_id, unique_turn_ids      # noqa: E402
import fastlib as F                                                     # noqa: E402

GEN = ROOT / "research_notes/Fable_5.2_researcher/experiments"
_deadline = ContextVar("row_build_deadline", default=None)
SETS = {"m1": GEN / "dama_m1_2026-11-11/out_gen/paper/m1", "m6": GEN / "dama_m6_2026-11-14/out_gen/paper/m6"}
for _s in ("m1", "m6"):
    _h = sorted(glob.glob(f"/kaggle/input/**/{_s}/histories.jsonl", recursive=True), key=len)
    if _h:
        SETS[_s] = Path(_h[0]).parent


def turns_of(ts):     # Rule R, as in the sealed run
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def groups(name, limit, extra_sets=None):
    """[(hid, turns, [(qid, question, evidence, kind)])]"""
    if name == "lme_dev":
        import v2lib as L
        s_path = Path(os.environ.get("DAMA_LMEM_S", "/tmp/longmemeval_s_cleaned.json"))
        if not s_path.exists():
            import urllib.request
            urllib.request.urlretrieve(L.LME_URL, s_path)
        meta = L.lme_splits(s_path)
        items = L.load_lme(s_path, want=("dev",), meta=meta)
        items = sorted(items, key=lambda it: it["qid"])
        assert len(items) == 218, len(items)
        out = [(it["qid"], it["turns"], [(it["qid"], it["question"], list(it["evidence"]), it["type"])]) for it in items]
    else:
        directories = {**SETS, **json.loads(os.environ.get("DAMA_EXTRA_SETS", "{}")), **(extra_sets or {})}
        directory = Path(directories[name])
        with (directory / "histories.jsonl").open() as f:
            hist = {h["hid"]: h for h in map(json.loads, f)}
        by = {}
        with (directory / "qa.jsonl").open() as f:
            for x in map(json.loads, f):
                by.setdefault(x["hid"], []).append((x["qid"], x["question"], x["evidence"], x["kind"]))
        out = [(h, hist[h]["turns"], qs) for h, qs in sorted(by.items())]
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set"); ap.add_argument("--device", default="mps"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retrieval", choices=("bge", "unified"), default="bge")
    ap.add_argument("--pool-factor", type=int)
    ap.add_argument("--adaptive-dense-k", action="store_true")
    ap.add_argument("--extra-sets", type=json.loads, help="JSON mapping of set names to dataset directories")
    a = ap.parse_args()
    build(a.set, a.device, a.limit, retrieval=a.retrieval, pool_factor=a.pool_factor,
          adaptive_dense_k=a.adaptive_dense_k, extra_sets=a.extra_sets)


class _ColbertOnlyFast:
    def __init__(self, cb, pad_to=None):
        self.colbert = cb
        self.pad_to = pad_to

    def encode_lines(self, texts):
        return self.colbert.docs(texts, pad_to=self.pad_to)


def build(set_name, device, limit=0, cb=None, *, retrieval="bge", pool_factor=None,
          adaptive_dense_k=False, extra_sets=None):
    """Rows for one set, saved to CACHE/<set>.pkl (and returned). cb: a ColBERT (default: DAMA_COLBERT_DIR or the Hub)."""
    if retrieval not in ("bge", "unified"):
        raise ValueError(f"Unsupported retrieval: {retrieval!r}")
    is_tpu = (str(device) == "tpu") or str(device).startswith("xla")
    if is_tpu:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device() if str(device) == "tpu" else device
    else:
        dev = device
    cb = cb or F.ColBERT(dev, os.environ.get("DAMA_COLBERT_DIR") or None, kind=os.environ.get("DAMA_COLBERT_KIND") or None)
    if pool_factor is not None:
        cb.pool_factor = int(pool_factor)
    pad_to = (64, 160, 300) if is_tpu else None
    unified = retrieval == "unified"
    if unified:
        encode_docs, encode_query = cb.embed_docs, cb.embed_queries
        memory_options = {"fast": _ColbertOnlyFast(cb, pad_to=pad_to), "unified_dense": True}
    else:
        from sentence_transformers import SentenceTransformer
        from dama_model.memory import BGE_PREFIX, EMBED_ID
        emb = SentenceTransformer(EMBED_ID, device="cpu" if is_tpu else dev)

        def encode_docs(xs):
            return emb.encode(list(xs), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)

        def encode_query(xs):
            return emb.encode([BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True)

        memory_options = {}
    rows, means, t0 = [], {}, time.time()
    G = groups(set_name, limit, extra_sets)
    deadline = _deadline.get()
    for gi, (hid, turns, qs) in enumerate(G):
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError(f"Rows for {set_name} stopped at {gi} of {len(G)} histories: time budget exceeded")
        m = DamaMemory(encode_docs, encode_query, None, adaptive_dense_k=adaptive_dense_k, **memory_options)
        m.add(turns_of(turns))
        m._build()
        dias = [t["dia"] for t in m.turns]
        questions = [q for _, q, _, _ in qs]
        prep_rows, _ = m._prepare(questions)
        if prep_rows is None or len(prep_rows) != len(qs):
            raise ValueError(f"Could not prepare all questions for {set_name}/{hid}")
        if unified:
            store = m._fast_store
            means[hid] = store.means
            cq = np.stack([pr["_cq"] for pr in prep_rows]) if "_cq" in prep_rows[0] else cb.queries(questions)
        else:
            texts = m._reader.texts
            if set_name == "lme_dev":  # Encode only the lines held by at least one pool.
                need = sorted({int(i) for pr in prep_rows for i in pr["idx"]})
            else:
                need = list(range(len(texts)))
            vecs = dict(zip(need, cb.docs([strip_id(texts[i]) for i in need], pad_to=pad_to)))
            lm = np.zeros((len(texts), cb.dim), dtype=np.float16)
            for i, v in vecs.items():
                if len(v):
                    lm[i] = v.astype(np.float32).mean(0)
            means[hid] = lm
            cq = cb.queries(questions)
        for (qid, q, ev, kind), pr, cqv in zip(qs, prep_rows, cq):
            idx = pr["idx"]
            ms = store.maxsim(cqv, idx) if unified else F.maxsim(cqv, [vecs[int(i)] for i in idx])
            evs = set(ev)
            labels = [int(base_id(dias[int(i)]) in evs or dias[int(i)] in evs) for i in idx]
            got = {base_id(dias[int(i)]) for i in idx} | {dias[int(i)] for i in idx}
            rows.append({"qid": qid, "hid": hid, "kind": kind, "question": q, "idx": idx.astype(np.int32),
                         "dia": [dias[int(i)] for i in idx], "evidence": list(ev),
                         "feats": pr["feats"], "cost": pr["cost"], "cap": pr["cap"],
                         "labels": labels, "missing": len([e for e in evs if e not in got]),
                         "ms": ms.astype(np.float16),
                         "qmean": cqv.mean(0).astype(np.float16)})
        if str(dev) == "mps":
            import torch
            torch.mps.empty_cache()
        if gi % 20 == 0:
            print(f"{set_name} {gi + 1}/{len(G)} groups, {len(rows)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)
    if deadline is not None and time.monotonic() >= deadline:
        raise RuntimeError(f"Rows for {set_name} exceeded the time budget")
    meta = {"schema": 2, "set": set_name, "retrieval": retrieval,
            "pool_factor": int(getattr(cb, "pool_factor", 1) or 1), "adaptive_dense_k": bool(adaptive_dense_k),
            "colbert_sha": cb.fingerprint() if hasattr(cb, "fingerprint") else None,
            "kind": cb.kind, "dim": int(cb.dim), "n_rows": len(rows)}
    result = {"rows": rows, "line_means": means, "meta": meta}
    CACHE.mkdir(parents=True, exist_ok=True)
    part = CACHE / f"{set_name}.part.pkl"
    with part.open("wb") as f:
        pickle.dump(result, f, protocol=5)
    part.replace(CACHE / f"{set_name}.pkl")
    print(f"done {set_name}: {len(rows)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)
    return result


if __name__ == "__main__":
    main()

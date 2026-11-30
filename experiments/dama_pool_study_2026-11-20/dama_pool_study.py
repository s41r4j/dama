"""Where does BEAM evidence leave the candidate pool? (2026-11-20, exploratory, BEAM dev only, no LLM)

Run B (BEAM-500K) found 29 of 100 evidence points lost before the selector: the union pool (dense top 256 + BM25 top 32 +
entity top 16, v2lib.POOL) holds 70.8% of the evidence messages, the 14K-token read cap 66.9%. This kernel rebuilds the
same pools (same embedder, key texts, reader and evidence rule as dama_beam.dama_lines / evidence_in) and measures,
per pool setting, the evidence share in the pool and in the lines the selector would read (contract.read_cap, 14K).
Nothing is chosen for a frozen run from this; a pool change would be a dev run of its own with a same-run control.

Output: pool_study.json (per question and setting), POOL_STUDY.md. Written after every conversation (time guard).
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

SMOKE = False
PASS = 2     # 1: pool settings (both splits); 2: read-cap order and size on the large pools (500K only, 0.5 GPU h left)
SPEC = [("500K", list(range(0, 35)))] + ([] if PASS == 2 else [("100K", list(range(2, 20)))])
LIMIT_MIN = 6 if SMOKE else (35 if PASS == 1 else 21)          # anonymousus3r had 0.93 GPU h left; a kernel cut by the quota loses its output
HERE = Path(globals().get("__file__", "dama_pool_study.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
import dama_m0 as M
T = M.T
v0, L = T.v0, T.L
import numpy as np
from dama_agent.hybrid import HybridConfig
from dama_model.contract import read_cap
from dmbm import beam as BE

T0 = time.time()
OUT = v0.OUT
SETTINGS = {   # name: (dense_k, bm25_k, entity_k); "base" is v2lib.POOL, what runs A / B used
    "base": (256, 32, 16), "bm25_128": (256, 128, 16), "entity_64": (256, 32, 64), "dense_512": (512, 32, 16),
    "dense_1024": (1024, 32, 16), "all_x2": (512, 64, 32), "all_x4": (1024, 128, 64),
    "dense_only_256": (256, 0, 0), "bm25_only_32": (0, 32, 0), "bm25_only_128": (0, 128, 0)}
# pass 2: name -> (pool setting, read order: feature column 2 = rrf (current) / 0 = dense cosine, read cap tokens)
READS = {"base": ("base", 2, 14000), "base_dense14k": ("base", 0, 14000), "x4_rrf14k": ("all_x4", 2, 14000),
         "x4_dense14k": ("all_x4", 0, 14000), "x4_rrf20k": ("all_x4", 2, 20000), "x4_rrf28k": ("all_x4", 2, 28000),
         "x4_dense28k": ("all_x4", 0, 28000), "d1024_dense14k": ("dense_1024", 0, 14000)}
if PASS == 2:
    SETTINGS = {k: SETTINGS[k] for k in ("base", "dense_1024", "all_x4")}


def ev_share(conv, idx, q):
    have = {conv["turns"][int(i)]["mid"] for i in idx}
    return round(sum(m in have for m in q["evidence"]) / len(q["evidence"]), 4)


def main():
    import subprocess
    if Path("/kaggle").exists():                                # the Kaggle image lacks rank_bm25 (memory: kaggle-t4-vllm-readers)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rank_bm25"], capture_output=True, timeout=600)
    import torch
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bge = SentenceTransformer(v0.EMBED_ID, device=dev)
    enc = lambda xs: bge.encode([L.BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True, batch_size=128)
    data_dir = Path("/kaggle/tmp" if Path("/kaggle").exists() else OUT / "beam_data"); data_dir.mkdir(parents=True, exist_ok=True)
    rows, done, stopped = [], [], None
    for split, pos in SPEC:
        data = BE.load(BE.download(split, data_dir))
        for p in (pos[:1] if SMOKE else pos):
            if (time.time() - T0) / 60 > LIMIT_MIN:
                stopped = f"time guard at {split}:{p}"; break
            c = BE.conversation(data[p], split)
            qs = [q for q in BE.questions(data[p], c["hid"]) if q["evidence"]]
            if SMOKE:                                                # CPU dry run: a slice of the conversation
                c["turns"] = c["turns"][:300]
            turns = c["turns"]
            t = time.time()
            vec = bge.encode(L.key_texts(turns), batch_size=256 if dev == "cuda" else 16, normalize_embeddings=True, convert_to_numpy=True)
            r = L.build_reader(turns, vec, enc)
            emb_s = time.time() - t
            qv = enc([q["question"] for q in qs])
            dense_all = vec @ qv.T                                   # (turns, questions)
            for k, (q, v) in enumerate(zip(qs, qv)):
                row = {"qid": q["qid"], "type": q["type"], "split": split, "n_turns": len(turns), "n_evidence": len(q["evidence"])}
                ev_idx = [i for i, t_ in enumerate(turns) if t_["mid"] in set(q["evidence"])]
                order = np.argsort(-dense_all[:, k], kind="stable")
                rank = np.empty(len(turns), dtype=np.int64); rank[order] = np.arange(len(turns))
                row["evidence_dense_rank_best"] = int(min(rank[ev_idx])) if ev_idx else None
                pools = {}
                for name, (dk, bk, ek) in SETTINGS.items():
                    cfg = HybridConfig(**{**r.cfg.__dict__, "dense_k": dk, "bm25_k": bk, "entity_k": ek, "features": "v1"})
                    idx, feats, _ = r.pool(q["question"], v, cfg)
                    pools[name] = (idx, feats)
                    if not len(idx):
                        row[name] = {"pool_lines": 0, "pool": 0.0, "read": 0.0}; continue
                    cap = read_cap(feats[:, 2], [int(r.ntok[int(i)]) for i in idx])
                    row[name] = {"pool_lines": int(len(idx)), "pool": ev_share(c, idx, q), "read": ev_share(c, idx[cap], q)}
                if PASS == 2:
                    for name, (pn, col, tokens) in READS.items():
                        idx, feats = pools[pn]
                        cap = read_cap(feats[:, col], [int(r.ntok[int(i)]) for i in idx], pool_cap=tokens) if len(idx) else []
                        row["read_" + name] = {"lines": int(np.sum(cap)), "read": ev_share(c, idx[cap], q) if len(idx) else 0.0}
                rows.append(row)
            done.append({"hid": c["hid"], "turns": len(turns), "questions": len(qs), "embed_s": round(emb_s, 1)})
            v0.log(f"{c['hid']}: {len(turns)} turns, {len(qs)} questions, embed {emb_s:.0f} s, {(time.time() - T0) / 60:.1f} min")
            write(rows, done, stopped)
        if stopped:
            break
    write(rows, done, stopped)


def write(rows, done, stopped):
    (OUT / f"pool_study_pass{PASS}.json").write_text(json.dumps({"settings": SETTINGS, "conversations": done, "stopped": stopped, "rows": rows}))
    md = [f"# BEAM pool study ({len(rows)} evidence questions, {len(done)} conversations; stopped: {stopped})", "",
          "Mean share of evidence messages (pool / lines the selector reads at the 14K cap) and mean pool size.", ""]
    for split in ("500K", "100K"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        md += [f"## BEAM-{split} ({len(rs)} questions)", "", "| setting (dense, bm25, entity) | pool lines | pool | read |", "|---|---|---|---|"]
        for name, s in SETTINGS.items():
            md.append(f"| {name} {s} | {np.mean([r[name]['pool_lines'] for r in rs]):.0f} | {100 * np.mean([r[name]['pool'] for r in rs]):.1f}% | "
                      f"{100 * np.mean([r[name]['read'] for r in rs]):.1f}% |")
        if PASS == 2:
            md += ["", "Read step (which pool lines the selector reads): pool, order, token cap -> lines read, evidence read", "",
                   "| read variant (pool, order, cap) | lines read | evidence read |", "|---|---|---|"]
            for name, (pn, col, tokens) in READS.items():
                md.append(f"| {name} ({pn}, {'rrf' if col == 2 else 'dense'}, {tokens}) | {np.mean([r['read_' + name]['lines'] for r in rs]):.0f} | "
                          f"{100 * np.mean([r['read_' + name]['read'] for r in rs]):.1f}% |")
        ranks = [r["evidence_dense_rank_best"] for r in rs if r["evidence_dense_rank_best"] is not None]
        md += ["", f"Best dense rank of any evidence message: median {np.median(ranks):.0f}, share within 256: "
               f"{100 * np.mean([x < 256 for x in ranks]):.1f}%, within 1024: {100 * np.mean([x < 1024 for x in ranks]):.1f}%", ""]
        by = {}
        for r in rs:
            by.setdefault(r["type"], []).append(r["base"]["pool"])
        md += ["Base pool evidence share by type: " + ", ".join(f"{k} {100 * np.mean(v):.0f}% (n {len(v)})" for k, v in sorted(by.items())), ""]
    (OUT / f"POOL_STUDY_PASS{PASS}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()

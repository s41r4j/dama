"""Offline packing simulation on BEAM dev (CPU, ssa): role-aware packing (plan 09 step B) and a packet-size gate (C).

Rebuilds run C's base pool and 14K read cap per question (as dama_beam.line_packets), maps run C's saved synth_ua
scores onto the read lines, checks that packing them at 1,500 tokens reproduces run C's saved `ua1500_nosum` lines,
then measures the evidence share (BEAM messages with at least one line in the packet) and tokens of other policies
on the same scores. Questions whose control packet is not reproduced are reported and left out.
Usage: SPLIT=100K|500K python bc_sim.py  (env: BC_SAVED=<dir with beam_<tag>_packets.jsonl and m0/score_...>)
"""
import json
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("DAMA_BEAM_ROLE", "lines")
os.environ.setdefault("DAMA_BEAM_ARMS", "ua1500_nosum")
SPLIT = os.environ["SPLIT"]
os.environ["DAMA_BEAM_SPEC"] = {"100K": "100K:2-19", "500K": "500K:0-34"}[SPLIT]
os.environ["DAMA_BEAM_TAG"] = "bcsim" + SPLIT
sys.path.insert(0, "experiments/dama_beam_2026-11-14")
import dama_beam as DB
import numpy as np
from dama_agent.hybrid import HybridConfig
from dama_model.contract import read_cap
from dama_model.metrics import pack
from sentence_transformers import SentenceTransformer

M, L, BE, v0 = DB.M, DB.L, DB.BE, DB.v0
SAVED = os.environ["BC_SAVED"]
tag = {"100K": "c100", "500K": "c500"}[SPLIT]
saved_lines = {r["qid"]: r["lines"]["ua1500_nosum"] for r in map(json.loads, open(f"{SAVED}/beam_{tag}_packets.jsonl"))}
scores = {r["id"]: r["scores"] for r in map(json.loads, open(f"{SAVED}/m0/score_synth_ua_base14000/scores.jsonl"))}
OUTF = f"/root/bc/sim_{SPLIT}.jsonl"

convs, qs = DB.load_data()
bge = SentenceTransformer(v0.EMBED_ID, device="cpu")
enc = lambda xs: bge.encode([L.BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
dk, bk, ek = DB.POOLS["base"]
t0 = time.time()
out = open(OUTF, "w")
for c in convs:
    turns = c["turns"]
    vec = bge.encode(L.key_texts(turns), batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    r = L.build_reader(turns, vec, enc)
    r.cfg = HybridConfig(**{**r.cfg.__dict__, "dense_k": dk, "bm25_k": bk, "entity_k": ek})
    cost_all = [L.ntok(x) + 1 for x in DB.render_lines(c)]
    mine = [q for q in qs if q["hid"] == c["hid"]]
    for q, v in zip(mine, enc([q["question"] for q in mine])):
        row = M.pool_row(r, turns, q["question"], v, [])
        cap = read_cap(row["rrf"], row["cost"], pool_cap=14000)
        keep = np.flatnonzero(cap)
        s = scores.get(q["qid"])
        rec = {"qid": q["qid"], "type": q["type"], "evidence": q["evidence"], "ok": False}
        if s is not None and len(s) == len(keep):
            lo, hi = float(row["rrf"].min()), float(row["rrf"].max())
            full = -1.0 + (row["rrf"] - lo) / (hi - lo + 1e-9) * 1e-3
            full[keep] = np.asarray(s)
            ctl = sorted(int(row["idx"][i]) for i in pack(full, row["cost"], 1500))
            rec["ok"] = ctl == saved_lines.get(q["qid"])
            rec.update({"idx": [int(x) for x in row["idx"]], "cap": [int(x) for x in cap], "sel": [round(float(x), 6) for x in full],
                        "cost": [int(x) for x in row["cost"]], "role": [turns[int(i)]["speaker"] for i in row["idx"]],
                        "mid": [int(turns[int(i)]["mid"]) for i in row["idx"]]})
        else:
            rec["why"] = "no scores" if s is None else f"cap {len(keep)} vs scores {len(s)}"
        out.write(json.dumps(rec) + "\n")
    out.flush()
    print(f"{c['hid']}: {len(turns)} turns, {len(mine)} q, {(time.time() - t0) / 60:.1f} min", flush=True)
out.close()
print("done", flush=True)

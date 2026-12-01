"""Parity: dama_model.memory.DamaMemory must rebuild the packets the e2e run 3 reader saw (arm ua1500, LoCoMo dev).

Usage: python parity.py LOCOMO_JSON E2E_UA1500_ROWS SELECTOR_DIR [N_QUESTIONS]
Env: PARITY_QIDS=a,b,c (only these questions); PARITY_QENC=onnx (questions embedded by the ONNX fp32 export of
bge-small, as runs 2-3 did through dama_paper_v2's setup, instead of sentence-transformers).
Prints, per question, whether the packet text is identical, and the line-id overlap when it is not.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
sys.path.insert(0, str(HERE.parent / "v2_2026-10-28"))
import v2lib as L                                     # noqa: E402  (loader only: the same turns the runs used)
from dama_model.memory import DamaMemory              # noqa: E402

loc, rows_path, sel_dir = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
convs, qs = L.load_locomo(loc)
Q = {q["qid"]: q for q in qs}
rows = [json.loads(l) for l in open(rows_path)]
want = [x for x in os.environ.get("PARITY_QIDS", "").split(",") if x]
rows = [r for r in rows if r["qid"] in want] if want else [r for r in rows if r["bench"] == "locomo"][:n]
m0 = DamaMemory.load(sel_dir, device="cpu")
if os.environ.get("PARITY_QENC") == "onnx":
    from dama_agent.fastmodels import OnnxEncoder
    from dama_model.memory import BGE_PREFIX, EMBED_ID
    enc = OnnxEncoder.export(EMBED_ID, Path(os.environ.get("PARITY_ONNX_DIR", "/tmp/parity_onnx")) / "bge", prefix=BGE_PREFIX,
                             sample=[Q[r["qid"]]["question"] for r in rows], quantize=False)
    m0.encode_query = enc.encode
    print("query encoder: onnx", enc.variant, flush=True)
same = 0
mems = {}
for r in rows:
    q = Q[r["qid"]]
    ci = q["ci"]
    if ci not in mems:
        mem = DamaMemory(m0.encode_docs, m0.encode_query, m0.selector)
        mem.add([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in convs[ci]["turns"]])
        mems[ci] = mem
    pk = mems[ci].packet(q["question"])
    ok = pk["text"] == r["context"]
    same += ok
    old = [l.split("]", 1)[0][3:] for l in r["context"].split("\n")[1:]]
    ov = len(set(old) & set(pk["ids"])) / max(1, len(set(old) | set(pk["ids"])))
    print(f"{r['qid']:14s} identical={ok}  lines new={len(pk['ids'])} old={len(old)} jaccard={ov:.3f} evidence_p={pk['evidence_p']:.3f}", flush=True)
print(f"identical {same} of {len(rows)}")

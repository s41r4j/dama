"""DAMA-M test confirmation M3 (2026-11-12): the frozen selector on ALL LoCoMo test questions (conversations 4-9).

Private Kaggle notebook (T4 x2). Reader Qwen3.5-9B, prompt P4 for every arm, judge Qwen2.5-7B, as in the final test of
2026-11-10. Nothing is fitted or chosen on test:
- the selector is `synth` from run M1: trained on generated data only (Conversation Chronicles + teacher questions);
  it has never seen a LoCoMo or LongMemEval line, dev or test;
- the packet rule (selector lines within 500 tokens + 1,000 tokens of session summaries) was chosen on dev by M2's
  pre-registered rule; the 1,500-token variant is the declared secondary arm;
- the A0 prior of the control arm is fitted on dev, as in every earlier run.

Arms (reading order; the time limit is checked inside every arm):
  m_sel500_sum    DAMA-M, primary: selector lines within 500 tokens + summaries
  m_sel1500_sum   DAMA-M, secondary: selector lines within 1,500 tokens + summaries
  v5_add          control: all A0 lines (3,000 tokens) + the same summaries
Full context is not re-read: its rows from the final test (same questions, reader, prompt, judge) are paired offline
(merge_m3.py). Rules: README.md (written before the run). This is the second use of the LoCoMo test set.
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m3.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_final_2026-11-10/dama_final.py")))
sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
import dama_final as F           # split_items, judge_and_score; imports dama_test1 (T) and dama_v6
import dama_m0 as M              # pool_row, job runner, selector files
T = F.T
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np
from dama_model.metrics import pack

SMOKE = T.SMOKE
T.TAG = "m3"
T.SET_NAME = "TEST, all questions"
v0.TIME_LIMIT_H = 1.0 if SMOKE else 5.6
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.5
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
SEL = {"m_sel500": 500, "m_sel1500": 1500}
ARMS = [("m_sel500_sum", 48), ("m_sel1500_sum", 48), ("v5_add", 48)]
PROMPT = "P4"


def model_dir():
    local = os.environ.get("DAMA_M3_MODEL")
    hits = [local] if local else sorted(glob.glob("/kaggle/input/**/m0/synth/model/selector.json", recursive=True), key=len)
    if not hits or not Path(hits[0]).exists():
        raise FileNotFoundError("the synth selector is not attached (kernel_sources: the M1 training run)")
    p = Path(hits[0])
    return p if p.is_dir() else p.parent


def main():
    log("environment", v0.environment())
    T.pip_install()
    mdir = model_dir()
    R["settings"]["selector"] = {"model": str(mdir), "config": json.loads((mdir / "selector.json").read_text())}
    Cm.stage_setup()                                     # dev only: data, encoders, dev readers
    if "v2c_setup" in STATE["errors"]:
        return T.write_report()
    V.stage_select_prior()                               # the control arm's A0 prior, fitted on dev
    convs, items, _ = F.split_items()
    T.sample_items = lambda: (convs, items)
    T.setup_test()                                       # readers and query vectors for the test conversations
    R["settings"]["test"]["conversations"] = sorted({q["ci"] for q in items})
    a0, rows = {}, []
    for q in items:
        a0[q["qid"]] = Cm.ctx(q, neighbours=0)["dia"]
        r, turns = V.reader_of(q)
        rows.append({"id": q["qid"], **M.pool_row(r, turns, q["question"], V.qvec_of(q), q["evidence"])})
    from dmbm import sources
    its, hist = sources.locomo([c for c in convs if c["ci"] in {q["ci"] for q in items}], items)
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    # --- the selector scores every test pool (no training: --epochs 0)
    M.M0.mkdir(parents=True, exist_ok=True)
    M.sel_file(rows, M.M0 / "test_pools.jsonl", False)
    t = time.time()
    rc = M.run_jobs([("score", M.train_args("score", None, M.M0 / "test_pools.jsonl", epochs=0, init=mdir))])
    n = M.read_scores("score", rows, key="sel", plus=None)
    (M.M0 / "test_pools.jsonl").unlink()
    R["settings"]["selector"].update({"rc": rc.get("score"), "scored": n, "minutes": round((time.time() - t) / 60, 1)})
    if n != len(rows):
        raise RuntimeError(f"selector scored {n} of {len(rows)} questions")
    by = {r["id"]: r for r in rows}
    lines = {k: {} for k in SEL}
    for q in items:
        r = by[q["qid"]]
        pos = {t["dia"]: k for k, t in enumerate(V.reader_of(q)[1])}
        for k, b in SEL.items():
            lines[k][q["qid"]] = sorted([r["dia"][i] for i in pack(r["sel"], r["cost"], b)], key=pos.get)
    ev = {q["qid"]: set(q["evidence"]) for q in items if q["cat"] != 5 and q["evidence"]}
    R["settings"]["all_evidence_in_lines"] = {"v5_add": round(float(np.mean([ev[k] <= set(a0[k]) for k in ev])), 4),
                                              **{a: round(float(np.mean([ev[k] <= set(lines[a][k]) for k in ev])), 4) for a in SEL}}
    log("selector:", R["settings"]["selector"], "evidence in lines:", R["settings"]["all_evidence_in_lines"])
    T.save_r()
    ROWS, P = {}, {}
    if Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                t = time.time()
                _, S = T.summaries(f"http://127.0.0.1:{V5.PORT}/v1", its, hist)
                R["settings"]["summary_minutes"] = round((time.time() - t) / 60, 1)
                P["v5_add"] = T.v5_packets(items, a0, S)["dama_v5_add"]
                for k in SEL:
                    P[f"{k}_sum"] = T.v5_packets(items, lines[k], S)["dama_v5_add"]
                with open(OUT / "m3_packets.jsonl", "w") as f:
                    for q in items:
                        f.write(json.dumps({"qid": q["qid"], "lines_500": lines["m_sel500"][q["qid"]], "lines_1500": lines["m_sel1500"][q["qid"]],
                                            "context_500": P["m_sel500_sum"][q["qid"]]}) + "\n")
                from dmbm.systems.base import ntok
                R["settings"]["packet_tokens"] = {k: round(float(np.mean([ntok(x) for x in v.values()]))) for k, v in P.items()}
                log("packets:", R["settings"]["packet_tokens"])
                T.save_r()
                for arm, conc in ARMS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm}|{PROMPT} skipped: time limit"); continue
                    rs = V5.read_arm(arm, PROMPT, conc, items, P)
                    if rs:
                        ROWS[f"{arm}|{PROMPT}"] = rs
                        V.write_rows(f"m3_{arm}_{PROMPT}", rs)
                    T.save_r()
            finally:
                srv.stop()
    F.judge_and_score(ROWS, "m3")
    base = ROWS.get(f"v5_add|{PROMPT}")
    for k, rs in ROWS.items():
        if base and rs is not base and rs and "qwen_correct" in rs[0] and "qwen_correct" in base[0]:
            R["paired"][f"{k} vs v5_add|{PROMPT}"] = {"all_1_5": V5.paired(base, rs, lambda r: True), "locomo_1_4": V5.paired(base, rs),
                                                         "adversarial": V5.paired(base, rs, lambda r: r["cat"] == 5)}
    T.save_r()
    T.write_report()
    log(f"m3 done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

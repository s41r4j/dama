"""DAMA-M reader test M2 (2026-11-11): do the selector's smaller packets keep the answers? LoCoMo dev only.

Private Kaggle notebook (T4 x2). The 300 dev items of every run since DMBM run 1; reader Qwen3.5-9B, prompt P4 for
every arm, judge Qwen2.5-7B, as in v5 / v6.

The selector lines come from probe M0's out-of-fold scores (m0_sel.jsonl next to this file): each dev question was
scored by a selector that never saw its conversation. No selector runs here.

Arms (memory lines + session summaries, built with test1's v5_packets):
  v5_add           control: all A0 lines (3,000 tokens, GBM prior) + 1,000 tokens of summaries
  sel1500_sum      selector's best lines within 1,500 tokens + 1,000 tokens of summaries
  sel1000_sum      ... within 1,000 tokens + summaries
  sel500_sum       ... within 500 tokens + summaries
  sel1500          selector lines within 1,500 tokens, no summaries
  sel500           selector lines within 500 tokens, no summaries
Keep rule: README.md (written before the run).
"""
from __future__ import annotations
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m2.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_v6_2026-11-08/dama_v6.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_v6_2026-11-08"))
import dama_v6 as V6             # dev_items; imports dama_test1 (T) and the chain
T = V6.T
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np
from dama_model.metrics import pack

SMOKE = T.SMOKE
T.TAG = "m2"
T.SET_NAME = "DEV"
v0.TIME_LIMIT_H = 1.0 if SMOKE else 3.2
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.4
log, OUT, D, STATE, R, H = v0.log, v0.OUT, v0.D, v0.STATE, V5.R, T.H
SEL = {"sel1500": 1500, "sel1000": 1000, "sel500": 500}
ARMS = ["v5_add", "sel1500_sum", "sel1000_sum", "sel500_sum", "sel1500", "sel500"]
PROMPT = "P4"


def sel_scores():
    hits = sorted(glob.glob("/kaggle/input/**/experiments/dama_m2_2026-11-11/m0_sel.jsonl", recursive=True), key=len)
    path = hits[0] if hits else HERE / "m0_sel.jsonl"
    return {r["id"]: r for r in map(json.loads, open(path))}


def sel_lines(row, budget, pos):
    """The selector's best lines within `budget` tokens, in conversation order."""
    ids = [row["dia"][i] for i in pack(row["sel_oof"], row["cost"], budget)]
    return sorted(ids, key=pos.get)


def lines_only(q, ids):
    turns = {t["dia"]: t for t in V.reader_of(q)[1]}
    return "MEMORY LINES (exact words, by date):\n" + "\n".join(L.render(turns[d], True) for d in ids)


def main():
    log("environment", v0.environment())
    T.pip_install()
    sel = sel_scores()
    Cm.stage_setup()                                     # dev only
    if "v2c_setup" in STATE["errors"]:
        return T.write_report()
    V.stage_select_prior()
    items, _ = V6.dev_items()
    missing = [q["qid"] for q in items if q["qid"] not in sel]
    if missing:
        raise ValueError(f"{len(missing)} dev items have no selector scores")
    a0, lines = {}, {k: {} for k in SEL}
    for q in items:
        a0[q["qid"]] = Cm.ctx(q, neighbours=0)["dia"]
        pos = {t["dia"]: k for k, t in enumerate(V.reader_of(q)[1])}
        for k, b in SEL.items():
            lines[k][q["qid"]] = sel_lines(sel[q["qid"]], b, pos)
    ev = {q["qid"]: set(q["evidence"]) for q in items if q["cat"] != 5 and q["evidence"]}
    R["settings"]["all_evidence_in_lines"] = {"v5_add": round(float(np.mean([ev[k] <= set(a0[k]) for k in ev])), 4),
                                              **{a: round(float(np.mean([ev[k] <= set(lines[a][k]) for k in ev])), 4) for a in SEL}}
    R["settings"]["mean_lines"] = {"v5_add": round(float(np.mean([len(v) for v in a0.values()])), 1),
                                   **{a: round(float(np.mean([len(v) for v in lines[a].values()])), 1) for a in SEL}}
    log("lines:", R["settings"]["all_evidence_in_lines"], R["settings"]["mean_lines"])
    from dmbm import sources
    its, hist = sources.locomo([c for c in D["convs"] if c["ci"] in {q["ci"] for q in items}], items)
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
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
                for k in ("sel1500", "sel500"):
                    P[k] = {q["qid"]: lines_only(q, lines[k][q["qid"]]) for q in items}
                from dmbm.systems.base import ntok
                R["settings"]["packet_tokens"] = {k: round(float(np.mean([ntok(x) for x in v.values()]))) for k, v in P.items()}
                log("packets:", R["settings"]["packet_tokens"])
                T.save_r()
                for arm in ARMS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm}|{PROMPT} skipped: time limit"); continue
                    rows = V5.read_arm(arm, PROMPT, 48, items, P)
                    if rows:
                        ROWS[f"{arm}|{PROMPT}"] = rows
                        V.write_rows(f"m2_{arm}_{PROMPT}", rows)
                    T.save_r()
            finally:
                srv.stop()
    j = B3.Srv(V5.JUDGE_ID, "0,1", V5.PORT)
    if ROWS and j.start():
        try:
            jc = B3.Cli(V5.JUDGE_ID, V5.PORT, conc=64)
            for k, rs in ROWS.items():
                Bm.judge(jc, rs)
                V.write_rows(f"m2_{k.replace('|', '_')}", rs)
        finally:
            j.stop()
    for k, rs in ROWS.items():
        if rs and "qwen_correct" in rs[0]:
            R["scores"][k] = V5.score(rs)
    base = ROWS.get(f"v5_add|{PROMPT}")
    for k, rs in ROWS.items():
        if base and rs is not base and rs and "qwen_correct" in rs[0] and "qwen_correct" in base[0]:
            R["paired"][f"{k} vs v5_add|{PROMPT}"] = {"locomo_1_4": V5.paired(base, rs), "adversarial": V5.paired(base, rs, lambda r: r["cat"] == 5),
                                                         "all_300": V5.paired(base, rs, lambda r: True)}
    T.save_r()
    T.write_report()
    log(f"m2 done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

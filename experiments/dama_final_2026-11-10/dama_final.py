"""DAMA final LoCoMo test (2026-11-10, TODO phase 3): frozen v6 (= v6b x P5, chosen on dev in
experiments/dama_v6_2026-11-08) on ALL LoCoMo test questions (conversations 4-9, 1,229 questions).
Private Kaggle notebooks on the second account (T4 x2). Reader Qwen3.5-9B, judge Qwen2.5-7B, as in test1.

Nothing here is fitted on test: the A0 prior is fitted on dev (V.stage_select_prior), the v6 rules (per-person split,
list budget, structured summaries, P5) are frozen from dev.

Every arm reads all 1,229 questions in this run (no rows reused from test1/test2a/test2b).

Parts (one Kaggle kernel each; see the wrappers in k_*/):
  dama     : v6 x P5, dama_v5_add x P4, dama_A0 x P4, summary_memory x P4, rag_hybrid_rerank x P4
  full0/1/2: full_context x P4 (the raw LLM) on every third question each (~50 s per question at concurrency 6)
Keep rules: README (written before the run).
"""
from __future__ import annotations
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_final.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_test1_2026-11-07/dama_test1.py")))
sys.path.insert(0, str(_dir("dama_v6_2026-11-08/dama_v6.py")))
import dama_test1 as T           # setup_test, cheap_packets, summaries, v5_packets, write_report
import dama_v6 as V6             # P5 (registered in Bm.PROMPTS on import), STRUCT_PROMPT, v6_lines
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np

SMOKE = T.SMOKE
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
T.SET_NAME = "TEST, all questions"
v0.TIME_LIMIT_H = 1.0 if SMOKE else 10.5         # Kaggle stops a session at 12 h
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.5
NEW_ARMS = [("dama_v5_add", 48), ("dama_A0", 48), ("summary_memory", 48), ("rag_hybrid_rerank", 48)]
N_SHARDS = 3


def split_items():
    """All test questions; 'old' = the seeded 300 of test1 (rows exist), 'new' = the rest."""
    convs, sample = T.sample_items()
    old = {q["qid"] for q in sample}
    test = [q for q in L.load_locomo(OUT / "locomo10.json")[1] if q["split"] == "test"]
    if SMOKE:
        test = [q for q in test if q["ci"] in (4, 5)]
        test = [q for q in test if q["qid"] in old][:6] + [q for q in test if q["qid"] not in old][:10]
    new = sorted((q for q in test if q["qid"] not in old), key=lambda q: q["qid"])
    R["settings"]["final"] = {"all": len(test), "old_300": sum(q["qid"] in old for q in test), "new": len(new),
                              "cat": {c: sum(q["cat"] == c for q in test) for c in range(1, 6)}}
    log("final test set:", R["settings"]["final"])
    return convs, test, new


def judge_and_score(ROWS, tag):
    j = B3.Srv(V5.JUDGE_ID, "0,1", V5.PORT)
    if ROWS and j.start():
        try:
            jc = B3.Cli(V5.JUDGE_ID, V5.PORT, conc=64)
            for k, rs in ROWS.items():
                Bm.judge(jc, rs)
                V.write_rows(f"{tag}_{k.replace('|', '_')}", rs)
        finally:
            j.stop()
    for k, rs in ROWS.items():
        if rs and "qwen_correct" in rs[0]:
            R["scores"][k] = V5.score(rs)


def main_dama():
    T.TAG = "final_dama"
    log("environment", v0.environment())
    T.pip_install()
    Cm.stage_setup()                                     # dev only: data, encoders, dev readers
    if "v2c_setup" in STATE["errors"]:
        return T.write_report()
    V.stage_select_prior()                               # the A0 prior, fitted on dev
    convs, items, new = split_items()
    T.sample_items = lambda: (convs, items)              # setup_test builds readers + query vectors for every test question
    T.setup_test()
    R["settings"]["test"]["conversations"] = sorted({q["ci"] for q in items})
    P, a0, its, hist = T.cheap_packets(convs, items)     # A0, full context, hybrid RAG
    P.pop("full_context", None)
    v6, info = {}, {}
    for q in items:
        v6[q["qid"]], info[q["qid"]] = V6.v6_lines(q)
    R["settings"]["v6"] = {"split": sum(i["split"] for i in info.values()),
                           "list_budget": sum(i["budget"] == V6.LIST_BUDGET for i in info.values())}
    log("v6 lines:", R["settings"]["v6"])
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    ROWS = {}
    if Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                url = f"http://127.0.0.1:{V5.PORT}/v1"
                t = time.time()
                P["summary_memory"], S_free = T.summaries(url, its, hist)
                from dmbm.systems import rag as RG
                old = RG.SUMMARY_PROMPT
                RG.SUMMARY_PROMPT = V6.STRUCT_PROMPT
                try:
                    _, S_struct = T.summaries(url, its, hist)
                finally:
                    RG.SUMMARY_PROMPT = old
                R["settings"]["summary_minutes"] = round((time.time() - t) / 60, 1)
                P["dama_v5_add"] = T.v5_packets(items, a0, S_free)["dama_v5_add"]
                P["dama_v6"] = T.v5_packets(items, v6, S_struct)["dama_v5_add"]
                with open(OUT / "final_v6_packets.jsonl", "w") as f:
                    for q in items:
                        f.write(json.dumps({"qid": q["qid"], "lines": v6[q["qid"]], "info": info[q["qid"]],
                                            "context": P["dama_v6"][q["qid"]]}) + "\n")
                from dmbm.systems.base import ntok
                R["settings"]["packet_tokens"] = {k: round(float(np.mean([ntok(x or "") for x in v.values()]))) for k, v in P.items() if v}
                R["settings"]["packets_n"] = {k: len(v) for k, v in P.items()}
                log("packets:", R["settings"]["packet_tokens"], R["settings"]["packets_n"])
                T.save_r()
                for arm, prompt, conc in [("dama_v6", "P5", 48)] + [(a, "P4", c) for a, c in NEW_ARMS]:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm}|{prompt} skipped: time limit"); continue
                    rows = V5.read_arm(arm, prompt, conc, items, P)
                    if rows:
                        ROWS[f"{arm}|{prompt}"] = rows
                        V.write_rows(f"final_{arm}_{prompt}", rows)
                    T.save_r()
            finally:
                srv.stop()
    judge_and_score(ROWS, "final")
    b = ROWS.get("dama_v6|P5")
    for k, rs in ROWS.items():
        if b and rs is not b and rs and "qwen_correct" in rs[0] and "qwen_correct" in b[0]:
            R["paired"][f"dama_v6|P5 vs {k}"] = {"all_1_5": V5.paired(rs, b, lambda r: True),
                                                       "locomo_1_4": V5.paired(rs, b), "adversarial": V5.paired(rs, b, lambda r: r["cat"] == 5)}
    T.save_r()
    T.write_report()
    log(f"final dama done; errors: {STATE['errors'] or 'none'}")


def main_full(shard):
    """Full context (the raw LLM, whole conversation, P4) on every N_SHARDS-th test question."""
    T.TAG = f"final_full{shard}"
    log("environment", v0.environment())
    v0.stage_data()
    convs, items, new = split_items()
    todo = sorted(items, key=lambda q: q["qid"])[shard::N_SHARDS]
    by = {c["ci"]: c for c in convs}
    P = {"full_context": {q["qid"]: L.render_many(by[q["ci"]]["turns"], True) for q in todo}}
    R["settings"]["test"] = {"conversations": sorted({q["ci"] for q in todo}), "shard": f"{shard}/{N_SHARDS}", "todo": len(todo)}
    log("full context todo:", R["settings"]["test"])
    ROWS = {}
    if todo and Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                rows = V5.read_arm("full_context", "P4", 6, todo, P)
                if rows:
                    ROWS["full_context|P4"] = rows
                    V.write_rows(f"final_full{shard}_full_context_P4", rows)
                T.save_r()
            finally:
                srv.stop()
    judge_and_score(ROWS, f"final_full{shard}")
    T.save_r()
    T.write_report()
    log(f"final full{shard} done; errors: {STATE['errors'] or 'none'}")

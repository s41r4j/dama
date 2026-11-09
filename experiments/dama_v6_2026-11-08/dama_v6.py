"""DAMA v6 dev run (2026-11-08, TODO phase 1). Private Kaggle notebook `s41r4j/dama-v6` (T4 x2). LoCoMo dev only
(DMBM run 1's 300 items, conversations 0-3); reader Qwen3.5-9B, judge Qwen2.5-7B, as in v5 and test1.

Why (TODO 0.4, v6_dev_errors.md): v5_add misses 41 of 250 dev questions in 1-4: bad gold 11, evidence missing 10,
other 11, count/list 3, temporal 3, false decline 3; 13 of 50 adversarial wrong, several of them correct corrections
("Joanna did not ...; Nate did") that the decline judge does not accept. v2c showed a cross-encoder rerank LOWERS
evidence recall (95.1 -> 89.5) and a 4.5k budget for every question adds +0.8, so v6 targets the misses instead:

- P5 = P4 with a stricter decline form: a wrong-person question ends with the exact decline line; the correction may
  go in NOTES only.
- v6a lines: "both / X and Y" questions naming both speakers are split into one sub-query per person (each at half
  the budget) next to the full question (half the budget), union of the lines; list / count questions get 4,500
  tokens of lines instead of 3,000. Everything else is A0 unchanged. No LLM on the read path.
- v6b = v6a lines + structured session summaries ("event | date | person" lines, same one 9B call per session and
  same 220-token cap, written after the session) instead of v5's free-text summaries.

Arms (all packets built here, on the GPU box, as in test1): v5_add x P4 (control, summaries regenerated here),
v5_add x P5, v6a x P5, v6b x P5. Keep rules: README (written before the run).
"""
from __future__ import annotations
import glob
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_v6.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T           # summaries, v5_packets, pip_install; imports v5 (P4, read_arm, score, paired) and the engine
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np

SMOKE = T.SMOKE
T.TAG = "v6"
T.SET_NAME = "DEV"
v0.TIME_LIMIT_H = 1.0 if SMOKE else 3.0
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.4
log, OUT, D, STATE, R, H = v0.log, v0.OUT, v0.D, v0.STATE, V5.R, T.H
ARMS = [("v5_add", "P4"), ("v5_add", "P5"), ("v6a", "P5"), ("v6b", "P5")]
LIST = re.compile(r"\b(how many|which|what (kinds?|types?|activities|things|books|items|events|places)|list|both|every|all the)\b", re.I)
LIST_BUDGET = 4500

P5_RULE_OLD = "- If the question names one person but the memories show that the other person did or said it, the final line is exactly: ANSWER: Not mentioned in the conversation. Do the same if nothing in the memory is about the question's topic."
P5_RULE_NEW = ("- If the question names one person but the memories show that the other person did or said it, the final line is exactly: "
               "ANSWER: Not mentioned in the conversation. Put who really did it in NOTES only, never in the ANSWER line. "
               "Do the same if nothing in the memory is about the question's topic.")
if P5_RULE_OLD not in V5.LOCO_P4:
    raise ValueError("P4 text changed; P5 cannot be derived")
Bm.PROMPTS["P5"] = {"locomo": (V5.LOCO_P4.replace(P5_RULE_OLD, P5_RULE_NEW), 600), "lme": Bm.PROMPTS["P1"]["lme"]}

STRUCT_PROMPT = """List what happened in this conversation session, for a long-term memory. One line per event, fact, plan or change, in the form: person | what (with names, places and numbers) | when (the session date, or the date it refers to). Keep every concrete fact about both people. At most 12 lines.
SESSION DATE: {date}
{text}
EVENTS:"""


def dev_items():
    v4 = T._exp_dir("dama_v4_2026-11-02/dama_v4.py") / "packets"
    items = [json.loads(l) for l in open(v4 / "items.jsonl")]
    if SMOKE:
        keep = {q["qid"] for q in D["lq"]}
        items = [q for q in items if q["qid"] in keep][:12] + [q for q in items if q["qid"] in keep and q["cat"] == 5][:3]
    if any(q["split"] != "dev" for q in items):
        raise ValueError("non-dev item")
    a0_run1 = {}
    for p in map(json.loads, open(v4 / "packets.jsonl")):
        if p["arm"] == "dama_A0":
            a0_run1[p["qid"]] = p["context"]
    return items, a0_run1


def read_ids(q, question, budget):
    r, turns = V.reader_of(q)
    r.prior, r.scorer = D["prior"], None
    qv = V.qvec_of(q) if question == q["question"] else D["encode_query"]([question])[0]
    out = r.read_many([question], qvecs=[qv], budget_tokens=budget, features=D["feats"], rerank_n=0, neighbours=0)[0]
    return [turns[i]["dia"] for i in out["ids"]]


def split_people(q):
    """'... John and Maria both ...' -> one question per person; None if the question does not name both speakers."""
    turns = V.reader_of(q)[1]
    names = sorted({t["speaker"] for t in turns})
    text = q["question"]
    if len(names) != 2 or not all(re.search(rf"\b{re.escape(n)}\b", text) for n in names):
        return None
    a, b = (re.escape(n) for n in names)
    if not re.search(rf"\b{a}\s+and\s+{b}\b|\b{b}\s+and\s+{a}\b", text):   # the two names joined by "and"
        return None
    subs = []
    for keep, drop in (names, names[::-1]):
        s = re.sub(rf"\s*(\band\s+{re.escape(drop)}\b|\b{re.escape(drop)}\s+and\b)\s*", " ", text)
        s = re.sub(r"\bboth\b\s*", "", s)
        s = re.sub(r"\bhave\b", "has", s) if s != text else s
        subs.append(" ".join(s.split()))
    return subs if all(re.search(rf"\b{re.escape(n)}\b", s) for s, n in zip(subs, names)) else None


def v6_lines(q):
    budget = LIST_BUDGET if LIST.search(q["question"]) else L.BUDGET
    subs = split_people(q)
    if not subs:
        return read_ids(q, q["question"], budget), {"budget": budget, "split": False}
    ids = read_ids(q, q["question"], budget // 2)
    for s in subs:
        ids += [d for d in read_ids(q, s, budget // 2) if d not in ids]
    pos = {t["dia"]: k for k, t in enumerate(V.reader_of(q)[1])}
    return sorted(ids, key=pos.get), {"budget": budget, "split": True, "subs": subs}


def main():
    log("environment", v0.environment())
    T.pip_install()
    Cm.stage_setup()                                     # dev only: data, encoders, dev readers
    if "v2c_setup" in STATE["errors"]:
        return T.write_report()
    V.stage_select_prior()
    items, a0_run1 = dev_items()
    a0, v6, info = {}, {}, {}
    for q in items:
        c = Cm.ctx(q, neighbours=0)
        a0[q["qid"]] = c["dia"]
        v6[q["qid"]], info[q["qid"]] = v6_lines(q)
    same = sum(re.findall(r"\[m:(D\d+:\d+)\]", a0_run1.get(k, "")) == v for k, v in a0.items())
    R["settings"]["a0_identical_to_run1"] = f"{same}/{len(a0)}"
    R["settings"]["v6"] = {"split": sum(i["split"] for i in info.values()), "list_budget": sum(i["budget"] == LIST_BUDGET for i in info.values()),
                           "examples": [i["subs"] for i in info.values() if i["split"]][:5]}
    log("v6 lines:", R["settings"]["v6"], "A0 identical to run 1:", R["settings"]["a0_identical_to_run1"])
    convs = D["convs"]
    from dmbm import sources
    its, hist = sources.locomo([c for c in convs if c["ci"] in {q["ci"] for q in items}], items)
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    ROWS, P = {}, {}
    if Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                url = f"http://127.0.0.1:{V5.PORT}/v1"
                t = time.time()
                _, S_free = T.summaries(url, its, hist)
                from dmbm.systems import rag as RG
                old = RG.SUMMARY_PROMPT
                RG.SUMMARY_PROMPT = STRUCT_PROMPT
                try:
                    _, S_struct = T.summaries(url, its, hist)
                finally:
                    RG.SUMMARY_PROMPT = old
                R["settings"]["summary_minutes"] = round((time.time() - t) / 60, 1)
                R["settings"]["struct_example"] = next(iter(S_struct.values()), [("", "")])[0][1][:600]
                P["v5_add"] = T.v5_packets(items, a0, S_free)["dama_v5_add"]
                P["v6a"] = T.v5_packets(items, v6, S_free)["dama_v5_add"]
                P["v6b"] = T.v5_packets(items, v6, S_struct)["dama_v5_add"]
                from dmbm.systems.base import ntok
                R["settings"]["packet_tokens"] = {k: round(float(np.mean([ntok(x) for x in v.values()]))) for k, v in P.items()}
                log("packets:", R["settings"]["packet_tokens"])
                T.save_r()
                for arm, prompt in ARMS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm}|{prompt} skipped: time limit"); continue
                    rows = V5.read_arm(arm, prompt, 48, items, P)
                    if rows:
                        ROWS[f"{arm}|{prompt}"] = rows
                        V.write_rows(f"v6_{arm}_{prompt}", rows)
                    T.save_r()
            finally:
                srv.stop()
    j = B3.Srv(V5.JUDGE_ID, "0,1", V5.PORT)
    if ROWS and j.start():
        try:
            jc = B3.Cli(V5.JUDGE_ID, V5.PORT, conc=64)
            for k, rs in ROWS.items():
                Bm.judge(jc, rs)
                V.write_rows(f"v6_{k.replace('|', '_')}", rs)
        finally:
            j.stop()
    for k, rs in ROWS.items():
        if rs and "qwen_correct" in rs[0]:
            R["scores"][k] = V5.score(rs)
    base = ROWS.get("v5_add|P4")
    for k, rs in ROWS.items():
        if base and rs is not base and rs and "qwen_correct" in rs[0] and "qwen_correct" in base[0]:
            R["paired"][f"{k} vs v5_add|P4"] = {"locomo_1_4": V5.paired(base, rs), "adversarial": V5.paired(base, rs, lambda r: r["cat"] == 5)}
    T.save_r()
    T.write_report()
    log(f"v6 done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

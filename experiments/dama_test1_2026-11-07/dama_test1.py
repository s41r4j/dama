"""DAMA test confirmation 1 (2026-11-07): the v5 dev winner on LoCoMo TEST (conversations 4-9), never used before.
Private Kaggle notebook `s41r4j/dama-test1` (T4 x2). Reader Qwen3.5-9B, prompt P4, judge Qwen2.5-7B (as in v5).

Everything DAMA learned is fitted on dev only: the A0 selection prior is fitted on dev questions exactly as in v2c
(V.stage_select_prior), then applied to the test conversations. The v5 packet rule (summaries in 1,000 tokens added
to all A0 lines; s25 = 750 + 2,250) is fixed from dev.

Questions: a seeded sample of 250 test questions in categories 1-4 + 50 adversarial (same sizes as dev).

Arms (reading order; the time limit is checked inside every arm):
  dama_v5_add x P4        candidate default (dev: 83.6 / adv 74)
  full_context x P4       raw-LLM baseline (goal 1), the whole conversation, concurrency 6
  dama_A0 x P4            DAMA without summaries
  dama_v5_s25 x P4        cheaper variant (dev: 82.0 / adv 82)
  summary_memory x P4     MemoryBank-style baseline (its summaries are the ones v5 uses: written here by the 9B)
  rag_hybrid_rerank x P4  best retrieval baseline on dev

Pre-registered (README): v5_add is confirmed if paired diff vs A0 x P4 on 1-4 >= 0 and adversarial loses <= 5.
Goal 1 is shown if v5_add vs full context has a paired 95% CI above 0 on 1-4; "matches" if the CI covers 0.
"""
from __future__ import annotations
import glob
import json
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SMOKE = False
HERE = Path(globals().get("__file__", "dama_test1.py")).resolve().parent


def _exp_dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_exp_dir("dama_v5_2026-11-03/dama_v5.py")))
import dama_v5 as V5             # P4 prompt, read_arm, score, paired; imports v3b -> v2c -> v2b -> v2 -> v0
B3, Bm, V, v0 = V5.B3, V5.Bm, V5.V, V5.v0
Cm, L = B3.Cm, B3.L
import numpy as np

B3.SMOKE = Cm.SMOKE = Bm.SMOKE = V.SMOKE = v0.SMOKE = V5.SMOKE = Cm.v1.SMOKE = SMOKE
v0.TIME_LIMIT_H = 1.0 if SMOKE else 4.2
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.4
N_LOCO, N_ADV = (12, 3) if SMOKE else (250, 50)
SET_NAME = "TEST"
TAG = "test1"                                           # report / results file names (test2a, test2b reuse this file)
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
H = V.H
ARMS = [("dama_v5_add", 48), ("full_context", 6), ("dama_A0", 48), ("dama_v5_s25", 48), ("summary_memory", 48),
        ("rag_hybrid_rerank", 48)]
V5_ARMS = {"dama_v5_s25": (750, 2250), "dama_v5_add": (1000, None)}
SUM_RE = re.compile(r"^\[session summary\] ", re.S)


def sample_items():
    """The seeded test sample (identical in test1, test2a and test2b, so their rows pair)."""
    convs, allq = L.load_locomo(OUT / "locomo10.json")
    test = [q for q in allq if q["split"] == "test"]
    if SMOKE:
        test = [q for q in test if q["ci"] in (4, 5)]
    rng = random.Random(v0.SEED)
    items = rng.sample([q for q in test if q["cat"] != 5], min(N_LOCO, sum(q["cat"] != 5 for q in test)))
    items += rng.sample([q for q in test if q["cat"] == 5], min(N_ADV, sum(q["cat"] == 5 for q in test)))
    return convs, items


def main_full(done_rows_glob, conc=6):
    """Full context only, on the sampled questions that `done_rows_glob` (an earlier run's rows) does not cover;
    adversarial first. No DAMA setup is needed: the packet is the whole conversation."""
    log("environment", v0.environment())
    v0.stage_data()
    convs, items = sample_items()
    hits = sorted(glob.glob(done_rows_glob, recursive=True), key=len)
    done = {json.loads(l)["qid"] for l in open(hits[0])} if hits else set()
    todo = [q for q in items if q["qid"] not in done]
    todo = [q for q in todo if q["cat"] == 5] + [q for q in todo if q["cat"] != 5]
    by = {c["ci"]: c for c in convs}
    P = {"full_context": {q["qid"]: L.render_many(by[q["ci"]]["turns"], True) for q in todo}}
    R["settings"]["test"] = {"items": len(items), "already_read": len(done), "todo": len(todo),
                             "todo_adversarial": sum(q["cat"] == 5 for q in todo)}
    log("full context todo:", R["settings"]["test"])
    rows = []
    if todo and Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                rows = V5.read_arm("full_context", "P4", conc, todo, P)
                V.write_rows("test2b_full_context_P4", rows)
            finally:
                srv.stop()
    j = B3.Srv(V5.JUDGE_ID, "0,1", V5.PORT)
    if rows and j.start():
        try:
            Bm.judge(B3.Cli(V5.JUDGE_ID, V5.PORT, conc=64), rows)
            V.write_rows("test2b_full_context_P4", rows)
        finally:
            j.stop()
    if rows and "qwen_correct" in rows[0]:
        R["scores"]["full_context|P4 (rest)"] = V5.score(rows)
    save_r()
    write_report()
    log(f"test2b done; errors: {STATE['errors'] or 'none'}")


def setup_test():
    """Test conversations' readers (same build as dev in v2c setup) and the sampled test questions."""
    convs, items = sample_items()
    cis = sorted({q["ci"] for q in items})
    if set(cis) & set(L.DEV_CONVS):
        raise ValueError("dev conversation in the test sample")
    hist = [(("locomo", c["ci"]), c["turns"]) for c in convs if c["ci"] in cis]
    texts = [x for _, turns in hist for x in L.key_texts(turns)]
    vec = D["bge"].encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    s = 0
    for key, turns in hist:
        H[key] = {"reader": L.build_reader(turns, vec[s:s + len(turns)], D["encode_query"]), "turns": turns}
        s += len(turns)
    D["qv"].update(zip([q["qid"] for q in items], D["encode_query"]([q["question"] for q in items])))
    R["settings"]["test"] = {"items": len(items), "conversations": cis, "cat": {c: sum(q["cat"] == c for q in items) for c in range(1, 6)}}
    log("test sample:", R["settings"]["test"])
    return convs, items


def cheap_packets(convs, items):
    P = defaultdict(dict)
    a0 = {}
    for q in items:
        c = Cm.ctx(q, neighbours=0)                      # A0 = v2c C3_m0 with the dev-fitted prior
        P["dama_A0"][q["qid"]] = c["context"]
        a0[q["qid"]] = c["dia"]
    full = {ci: L.render_many(H[("locomo", ci)]["turns"], True) for ci in {q["ci"] for q in items}}
    for q in items:
        P["full_context"][q["qid"]] = full[q["ci"]]
    from dmbm import sources
    from dmbm.run import build_contexts
    from dmbm.systems import REGISTRY
    its, hist = sources.locomo([c for c in convs if c["ci"] in full], items)
    ctx, st = build_contexts(REGISTRY["rag_hybrid_rerank"](), its, hist, log=log)
    for it in its:                                       # a failed baseline must not stop the run
        c = ctx.get(it.item_id, {}).get("context")
        if c is not None:
            P["rag_hybrid_rerank"][it.item_id.split(":", 1)[1]] = c
    from dmbm.systems.base import ntok
    R["settings"]["full_context_tokens"] = {str(ci): ntok(t) for ci, t in full.items()}
    return P, a0, its, hist


def summaries(url, its, hist):
    """summary_memory over the test conversations (one 9B call per session); keeps every session summary for v5."""
    from dmbm.run import build_contexts
    from dmbm.systems import rag as RG
    lock = threading.Lock()
    e0, q0 = RG.embed, RG.qvec
    def embed(xs):                                       # one shared CPU encoder, several ingest threads
        with lock:
            return e0(xs)

    def qvec(q):
        with lock:
            return q0(q)
    RG.embed, RG.qvec = embed, qvec
    SUMS = {}

    class Keep(RG.SummaryMemory):
        def close(self, hid):
            SUMS[hid] = [(d, SUM_RE.sub("", t)) for d, t in self.mem[hid][0]]
            super().close(hid)

    def one(h):
        sysm = Keep(llm_url=url, llm_model="m")
        return build_contexts(sysm, [it for it in its if it.history_id == h], {h: hist[h]}, log=log)[0]

    out = {}
    with ThreadPoolExecutor(len(hist)) as ex:
        for c in ex.map(one, list(hist)):
            out.update(c)
    return {k.split(":", 1)[1]: v["context"] for k, v in out.items()}, SUMS


def v5_packets(items, a0, SUMS):
    """Same construction as experiments/dama_v5_2026-11-03/build_packets.py."""
    from dmbm.systems import rag as RG
    from dmbm.systems.base import ntok
    enc = lambda xs: RG.encoder().encode(xs, normalize_embeddings=True, batch_size=64)
    P = defaultdict(dict)
    by_ci = defaultdict(list)
    for q in items:
        by_ci[q["ci"]].append(q)
    for ci, qs in by_ci.items():
        turns = H[("locomo", ci)]["turns"]
        pos = {t["dia"]: t for t in turns}
        tvec = dict(zip([t["dia"] for t in turns], enc([t["text"] for t in turns])))
        sl = SUMS.get(f"locomo:{ci}", [])
        s_text = [f"[s:{k + 1}] ({L.fmt_date(d)}) {s}" for k, (d, s) in enumerate(sl)]
        scost = [ntok(x) + 1 for x in s_text]
        svec = enc([s for _, s in sl]) if sl else np.zeros((0, 384))
        qv = dict(zip([q["qid"] for q in qs], enc([RG.PREFIX + q["question"] for q in qs])))
        for q in qs:
            ids = [d for d in a0[q["qid"]] if d in pos]
            lines = {d: L.render(pos[d], True) for d in ids}
            lcost = {d: ntok(lines[d]) + 1 for d in ids}
            s_order = sorted(range(len(s_text)), key=lambda i: -float(svec[i] @ qv[q["qid"]]))
            l_order = sorted(ids, key=lambda d: -float(tvec[d] @ qv[q["qid"]]))
            for arm, (sb, lb) in V5_ARMS.items():
                si = sorted(pick(s_order, scost, sb))
                keep = set(ids) if lb is None else set(pick(l_order, lcost, lb))
                P[arm][q["qid"]] = ("SESSION SUMMARIES (overviews of whole sessions, most related to the question; check details in the "
                                    "memory lines):\n" + "\n".join(s_text[i] for i in si) + "\n\nMEMORY LINES (exact words, by date):\n"
                                    + "\n".join(lines[d] for d in ids if d in keep))
    R["settings"]["summaries_per_conv"] = {h: len(v) for h, v in SUMS.items()}
    return P


def pick(order, cost, budget):
    out, used = [], 0
    for i in order:
        if used + cost[i] <= budget:
            out.append(i); used += cost[i]
    return out


def write_report():
    f = lambda x: "—" if x[0] is None else f"{x[0]:.1f} ({x[1]})"
    out = [f"# DAMA test confirmation, {TAG} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"LoCoMo {SET_NAME} (conversations {R['settings'].get('test', {}).get('conversations', '0-3')}). Reader {V5.MODEL} (P4), judge {V5.JUDGE_ID}. Accuracy % (n).", "",
           "| arm | LoCoMo 1-4 | multi-hop | temporal | open-domain | single-hop | adversarial | all | reader input tokens | abstained 1-4 | empty |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in sorted(R["scores"].items(), key=lambda kv: -(kv[1]["locomo_1_4"][0] or 0)):
        out.append(f"| {k} | {f(s['locomo_1_4'])} | {f(s['multi_hop'])} | {f(s['temporal'])} | {f(s['open_domain'])} | "
                   f"{f(s['single_hop'])} | {f(s['adversarial'])} | {f(s['all_300'])} | {s['reader_input_tokens']} | "
                   f"{s['abstained_on_1_4']} | {s['empty']} |")
    out += ["", "## Paired differences (same questions; 95% bootstrap CI)", "```", json.dumps(R["paired"], indent=1), "```", "",
            f"- settings: `{json.dumps(R['settings'], default=str)}`", f"- arms: `{json.dumps(R['arms'])}`",
            f"- errors: `{json.dumps(STATE['errors'])}`", f"- stage minutes: `{json.dumps(STATE['stages'])}`", f"- notes: {R['notes']}"]
    text = "\n".join(out) + "\n"
    (OUT / f"RESULTS_{TAG.upper()}.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def save_r():
    (OUT / f"results_{TAG}.json").write_text(json.dumps(R, indent=1, default=str))


def pip_install():
    """The Kaggle image lacks rank_bm25 (rag_hybrid_rerank); DMBM run 1 installed it the same way."""
    import subprocess
    if B3.FAKE:
        return
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rank_bm25"], capture_output=True, text=True, timeout=600)
    log("pip:", "ok" if r.returncode == 0 else r.stderr[-500:])


def main():
    log("environment", v0.environment())
    pip_install()
    Cm.stage_setup()                                     # dev only (as v2c): data, encoders, dev readers
    if "v2c_setup" in STATE["errors"]:
        return write_report()
    V.stage_select_prior()                               # the A0 prior, fitted on dev
    convs, items = setup_test()
    P, a0, its, hist = cheap_packets(convs, items)
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    ROWS = {}
    if Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                t = time.time()
                P["summary_memory"], SUMS = summaries(f"http://127.0.0.1:{V5.PORT}/v1", its, hist)
                R["settings"]["summary_minutes"] = round((time.time() - t) / 60, 1)
                P.update(v5_packets(items, a0, SUMS))
                from dmbm.systems.base import ntok
                R["settings"]["packet_tokens"] = {k: round(float(np.mean([ntok(x or "") for x in v.values()]))) for k, v in P.items() if v}
                save_r()
                for arm, conc in ARMS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm} skipped: time limit"); continue
                    rows = V5.read_arm(arm, "P4", conc, items, P)
                    if rows:
                        ROWS[f"{arm}|P4"] = rows
                        V.write_rows(f"{TAG}_{arm}_P4", rows)
                    save_r()
            finally:
                srv.stop()
    j = B3.Srv(V5.JUDGE_ID, "0,1", V5.PORT)
    if ROWS and j.start():
        try:
            jc = B3.Cli(V5.JUDGE_ID, V5.PORT, conc=64)
            for k, rs in ROWS.items():
                Bm.judge(jc, rs)
                V.write_rows(f"{TAG}_{k.replace('|', '_')}", rs)
        finally:
            j.stop()
    for k, rs in ROWS.items():
        if rs and "qwen_correct" in rs[0]:
            R["scores"][k] = V5.score(rs)
    for base in ("dama_A0|P4", "full_context|P4"):
        b = ROWS.get(base)
        for k, rs in ROWS.items():
            if b and rs is not b and rs and "qwen_correct" in rs[0] and "qwen_correct" in b[0]:
                R["paired"][f"{k} vs {base}"] = {"locomo_1_4": V5.paired(b, rs), "adversarial": V5.paired(b, rs, lambda r: r["cat"] == 5)}
    save_r()
    write_report()
    log(f"test1 done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

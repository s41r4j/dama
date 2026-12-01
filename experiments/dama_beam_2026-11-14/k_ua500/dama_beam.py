"""DAMA on BEAM (2026-11-14): the frozen DAMA-M against the raw LLM on a benchmark no DAMA run has opened.

Private Kaggle notebook (T4 x2). Rules: README.md next to this file (written before the run). Adapter, reader prompt
and BEAM's scoring: code/dmbm/beam.py. One script, set per kernel by CONFIG (push_beam.sh rewrites that line):
  role "dama": memory lines -> union pool -> the frozen `synth` selector -> packets, read and judged:
      m_sel500_sum    DAMA-M primary (M3): selector lines within 500 tokens + 1,000 tokens of session summaries
      m_sel1500_sum   DAMA-M secondary: the same with 1,500 tokens of lines
      dense1500_sum   control: lines by dense cosine (bge-small) within 1,500 tokens + the same summaries
  role "full": full_context_32k, the most recent 32,000 tokens (Qwen tokenizer) of the history, BEAM's own
      long-context baseline (prune from the head) in DAMA's line format.
  spec: which conversations, e.g. "dev" (BEAM-100K positions 0-1, pipeline checks only), "100K:2-19", "500K:0-34".
Every arm: reader Qwen3.5-9B (thinking off, temperature 0), the same system prompt and BEAM's question wrapper, at
most 800 new tokens. Judges: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct with BEAM's rubric prompt; a question's
score is the mean of the two judges' BEAM scores. Nothing is fitted or chosen on BEAM.
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIG = {"role": "dama_ua", "spec": "500K:0-34", "limit_h": 11.3, "tag": "ua500"}

HERE = Path(globals().get("__file__", "dama_beam.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
import dama_m0 as M              # pool_row, selector job runner; imports dama_test1 (T) and its chain
T = M.T
V5, B3, Bm, v0, L = T.V5, T.B3, T.Bm, T.v0, T.L
import numpy as np
from dama_model.metrics import pack
from dmbm import beam as BE

SMOKE = bool(os.environ.get("DAMA_BEAM_SMOKE")) or T.SMOKE
for k in ("role", "spec", "limit_h", "tag"):
    if os.environ.get(f"DAMA_BEAM_{k.upper()}"):
        CONFIG[k] = type(CONFIG[k])(os.environ[f"DAMA_BEAM_{k.upper()}"])
ROLE, SPEC, TAG = CONFIG["role"], CONFIG["spec"], CONFIG["tag"]
TIME_LIMIT_H = 0.4 if SMOKE else float(CONFIG["limit_h"])
JUDGE_RESERVE_H = 0.05 if SMOKE else (0.5 if ROLE == "full" else 0.8)
log, OUT = v0.log, v0.OUT
READER, PORT = V5.MODEL, 8015
JUDGES = {"jq": "Qwen/Qwen2.5-7B-Instruct", "jl": "unsloth/Llama-3.1-8B-Instruct"}
MAX_NEW, SUM_BUDGET, FC_TOKENS = 800, 1000, 32000
ARM_SPECS = {   # (arm, line scorer, line budget); every arm gets the same summary block. Reading order = list order.
    "dama": [("m_sel500_sum", "synth", 500), ("m_sel1500_sum", "synth", 1500), ("dense1500_sum", "dense", 1500)],
    # run ua (2026-11-15, BEAM's second use): the frozen synth re-read with this run's summaries next to synth_ua (M6)
    "dama_ua": [("rr_synth500_sum", "synth", 500), ("ua500_sum", "synth_ua", 500), ("ua1500_sum", "synth_ua", 1500)]}
DAMA_ARMS = [(a, b) for a, _, b in ARM_SPECS.get(CONFIG["role"], ARM_SPECS["dama"])]
SCORERS = sorted({m for _, m, _ in ARM_SPECS.get(CONFIG["role"], ARM_SPECS["dama"])} - {"dense"})
R = {"settings": {"config": CONFIG, "reader": READER, "judges": JUDGES, "beam_revision": BE.REVISION, "line_chars": BE.LINE_CHARS,
                  "session_chars": BE.SESSION_CHARS, "max_new": MAX_NEW}, "arms": {}, "stages": {}, "notes": [], "errors": {}}
(OUT / "methods").mkdir(parents=True, exist_ok=True)
T0 = time.time()


def hours():
    return (time.time() - T0) / 3600


def left_h(reserve=JUDGE_RESERVE_H):
    return TIME_LIMIT_H - reserve - hours()


def save():
    (OUT / f"results_beam_{TAG}.json").write_text(json.dumps(R, indent=1, default=str))


def stage(name, t):
    R["stages"][name] = round((time.time() - t) / 60, 1)
    log(f"stage {name}: {R['stages'][name]} min"); save()


# ------------------------------------------------------------------------------------------------------------ data
def parse_spec(spec):
    if spec == "dev":
        return [("100K", [0, 1])]
    out = []
    for part in spec.split("+"):
        split, rng = part.split(":")
        a, b = rng.split("-")
        out.append((split, list(range(int(a), int(b) + 1))))
    return out


def load_data():
    data_dir = Path("/kaggle/tmp" if Path("/kaggle").exists() else OUT / "beam_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    convs, qs = [], []
    for split, pos in parse_spec(SPEC):
        rows = BE.load(BE.download(split, data_dir))
        for p in pos:
            c = BE.conversation(rows[p], split)
            c["pos"] = p
            convs.append(c)
            qs += BE.questions(rows[p], c["hid"])
    if SMOKE:
        convs = convs[:1]
        qs = [q for q in qs if q["hid"] == convs[0]["hid"]][:6]
    R["settings"]["data"] = {"conversations": [c["hid"] for c in convs], "questions": len(qs), "lines": sum(len(c["turns"]) for c in convs)}
    log("beam data:", R["settings"]["data"])
    return convs, qs


def render_lines(conv):
    return [L.render(t, True) for t in conv["turns"]]


# ---------------------------------------------------------------------------------------------------- dama packets
def selector_dir(name="synth"):
    """The saved selector `name` (synth: M1's training run; synth_ua: M6's), from a kernel output (.../m0/<name>/model)
    or the dataset s41r4j/dama-selectors (.../<name>/model)."""
    local = os.environ.get(f"DAMA_BEAM_SELECTOR_{name.upper()}") or os.environ.get("DAMA_BEAM_SELECTOR")
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/model/selector.json", recursive=True), key=len)
    p = Path(local) / "selector.json" if local else (Path(hits[0]) if hits else None)
    if p is None or not p.exists():
        raise FileNotFoundError(f"the {name} selector is not attached")
    return p.parent


def check_selectors():
    """Load every selector this role needs and score a toy pool (fails in the first minutes, not after the pools)."""
    from dama_model.selector import SelectorModel
    out = {}
    for name in SCORERS:
        d = selector_dir(name)
        m = SelectorModel.load(d, device="cpu")
        s = m.score("Where did I put the spare key?", ["(1 May 2023) user: I put the spare key under the blue flowerpot",
                                                       "(1 May 2023) assistant: Noted.", "(2 May 2023) user: we talked about pizza"])
        out[name] = {"dir": str(d), "toy_scores": [round(float(x), 3) for x in s]}
        del m
    log("selectors:", out)
    return out


def dama_lines(convs, qs):
    """Per question: selector lines (500 / 1,500 tokens) and dense lines (1,500), as turn indices in date order."""
    import gc
    import torch
    from sentence_transformers import SentenceTransformer
    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bge = SentenceTransformer(v0.EMBED_ID, device=dev)
    enc = lambda xs: bge.encode([L.BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True, batch_size=128)
    rows, dense, cost = [], {}, {}
    for c in convs:
        turns = c["turns"]
        vec = bge.encode(L.key_texts(turns), batch_size=256 if dev == "cuda" else 16, normalize_embeddings=True, convert_to_numpy=True)
        r = L.build_reader(turns, vec, enc)
        cost[c["hid"]] = [L.ntok(x) + 1 for x in render_lines(c)]
        mine = [q for q in qs if q["hid"] == c["hid"]]
        qv = enc([q["question"] for q in mine])
        for q, v in zip(mine, qv):
            rows.append({"id": q["qid"], **M.pool_row(r, turns, q["question"], v, [])})
            dense[q["qid"]] = sorted(int(i) for i in pack(vec @ v, cost[c["hid"]], 1500))
    del bge; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    stage("pools", t)
    t = time.time()
    M.M0.mkdir(parents=True, exist_ok=True)
    M.sel_file(rows, M.M0 / "beam_pools.jsonl", False)
    jobs = [(f"score_{m}", M.train_args(f"score_{m}", None, M.M0 / "beam_pools.jsonl", epochs=0, init=selector_dir(m))) for m in SCORERS]
    rc = M.run_jobs(jobs)                                  # one job per GPU
    R["settings"]["selector"] = {}
    for m in SCORERS:
        n = M.read_scores(f"score_{m}", rows, key=f"sel_{m}", plus=None)
        R["settings"]["selector"][m] = {"dir": str(selector_dir(m)), "rc": rc.get(f"score_{m}"), "scored": n, "of": len(rows)}
        if n != len(rows):
            raise RuntimeError(f"selector {m} scored {n} of {len(rows)} questions")
    (M.M0 / "beam_pools.jsonl").unlink()
    stage("selector", t)
    spec = ARM_SPECS.get(ROLE, ARM_SPECS["dama"])
    out = {}
    for r in rows:
        out[r["id"]] = {arm: (dense[r["id"]] if m == "dense" else sorted(int(r["idx"][i]) for i in pack(r[f"sel_{m}"], r["cost"], b)))
                        for arm, m, b in spec}
    return out


def summaries(url, convs):
    """dmbm SummaryMemory's write step, unchanged (prompt, at most 12,000 characters per session, 220 new tokens, the
    server's default sampling as in M3), over sessions cut so that the writer reads every message (beam.summary_sessions)."""
    import re
    from openai import OpenAI
    from dmbm.systems import rag as RG
    cli = OpenAI(base_url=url, api_key="local")
    jobs = [(c["hid"], k, d, text) for c in convs for k, (_, d, text) in enumerate(BE.summary_sessions(c))]

    def one(job):
        hid, k, date, ms = job
        text = "\n".join(f"{s}: {x}" for s, x in ms)[:RG.SummaryMemory.MAX_CHARS]
        for attempt in range(3):
            try:
                r = cli.chat.completions.create(model="m", max_tokens=220, timeout=900,
                                                messages=[{"role": "user", "content": RG.SUMMARY_PROMPT.format(date=date, text=text)}])
                return hid, k, date, re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S).strip()
            except Exception:
                time.sleep(5 * (attempt + 1))
        return hid, k, date, ""
    S = defaultdict(list)
    with ThreadPoolExecutor(64) as ex:
        for hid, k, date, s in ex.map(one, jobs):
            if s:
                S[hid].append((k, date, s))
    R["settings"]["summaries"] = {"sessions": len(jobs), "written": sum(len(v) for v in S.values())}
    return {h: [(d, s) for _, d, s in sorted(v)] for h, v in S.items()}


def dama_packets(convs, qs, lines, S):
    """v5_packets' construction (dama_test1): summaries by cosine to the question within 1,000 tokens, shown in session
    order, then the arm's memory lines in date order."""
    from dmbm.systems import rag as RG
    from dmbm.systems.base import ntok
    enc = lambda xs: RG.encoder().encode(xs, normalize_embeddings=True, batch_size=64)
    by = {c["hid"]: c for c in convs}
    P = defaultdict(dict)
    P["_summaries"] = {}
    for hid, c in by.items():
        sl = S.get(hid, [])
        s_text = [f"[s:{k + 1}] ({d}) {s}" for k, (d, s) in enumerate(sl)]
        scost = [ntok(x) + 1 for x in s_text]
        svec = enc([s for _, s in sl]) if sl else np.zeros((0, 384))
        mine = [q for q in qs if q["hid"] == hid]
        qv = enc([RG.PREFIX + q["question"] for q in mine]) if mine else []
        text = render_lines(c)
        for q, v in zip(mine, qv):
            si = sorted(T.pick(sorted(range(len(s_text)), key=lambda i: -float(svec[i] @ v)), scost, SUM_BUDGET))
            P["_summaries"][q["qid"]] = si
            for arm, _ in DAMA_ARMS:
                P[arm][q["qid"]] = ("SESSION SUMMARIES (overviews of whole sessions, most related to the question; check details in the "
                                    "memory lines):\n" + "\n".join(s_text[i] for i in si) + "\n\nMEMORY LINES (exact words, by date):\n"
                                    + "\n".join(text[i] for i in lines[q["qid"]][arm]))
    return P


def evidence_in(conv, idx, q):
    """Share of the question's evidence messages with at least one line in the packet (None without evidence)."""
    if not q["evidence"]:
        return None
    have = {conv["turns"][i]["mid"] for i in idx}
    return round(sum(m in have for m in q["evidence"]) / len(q["evidence"]), 4)


# ------------------------------------------------------------------------------------------------- full context
def fc_packets(convs, qs):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(READER)
    count = lambda x: len(tok.encode(x, add_special_tokens=False))
    P, kept = {}, {}
    for c in convs:
        lines = render_lines(c)
        w = BE.window(lines, FC_TOKENS, count)
        kept[c["hid"]] = {"lines": len(w), "of": len(lines)}
        ctx = "\n".join(w)
        for q in qs:
            if q["hid"] == c["hid"]:
                P[q["qid"]] = ctx
    R["settings"]["full_context"] = {"tokens": FC_TOKENS, "kept": kept}
    return {"full_context_32k": P}


# ----------------------------------------------------------------------------------------------------- read, judge
def read_arm(cli, arm, qs, P, conc, warm_first=False):
    """Reads one arm in chunks with a time check between chunks. warm_first: one question of every history first, so
    the rest of each history can reuse its cached prefix (if the server caches)."""
    order = sorted([q for q in qs if q["qid"] in P[arm]], key=lambda q: (q["hid"], q["qid"]))
    if warm_first:
        first = {}
        for q in order:
            first.setdefault(q["hid"], q)
        order = list(first.values()) + [q for q in order if first[q["hid"]] is not q]
    cli.conc = conc
    rows, t = [], time.time()
    step = max(conc * 2, 8)
    for k in range(0, len(order), step):
        if left_h() <= 0:
            R["notes"].append(f"{arm} stopped at {len(rows)} of {len(order)}: time limit"); break
        part = order[k:k + step]
        outs, ptoks, ms = cli([BE.reader_messages(P[arm][q["qid"]], q["question"]) for q in part], max_new=MAX_NEW)
        for q, o, pt, m in zip(part, outs, ptoks, ms):
            rows.append({"arm": arm, "qid": q["qid"], "hid": q["hid"], "type": q["type"], "question": q["question"], "response": o or "",
                         "empty": not (o or "").strip(), "reader_prompt_tokens": pt, "reader_ms": m, "context_tokens": L.ntok(P[arm][q["qid"]])})
    R["arms"][arm] = {"n": len(rows), "of": len(order), "minutes": round((time.time() - t) / 60, 1),
                      "empty": sum(r["empty"] for r in rows), "mean_prompt_tokens": round(float(np.mean([r["reader_prompt_tokens"] for r in rows])) if rows else 0)}
    log(f"read {arm}: {R['arms'][arm]}")
    return rows


_VLLM = {}


def vllm_ready():
    """vLLM's venv, installed once per kernel."""
    if "ok" not in _VLLM:
        _VLLM["ok"] = Bm.install_vllm(B3.VLLM)
    return _VLLM["ok"]


def read_all(P, qs, arms, conc, warm_first=False, extra=()):
    ROWS = {}
    if not vllm_ready():
        R["errors"]["vllm"] = "install failed"; return ROWS
    srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64, extra=extra)
    ok = srv.start()
    if not ok and extra:
        R["notes"].append(f"reader did not start with {list(extra)}; started without")
        srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        ok = srv.start()
    if not ok:
        R["errors"]["reader"] = "did not serve"; return ROWS
    try:
        cli = B3.Cli(READER, PORT, conc=conc)
        for arm in arms:
            if left_h() <= 0:
                R["notes"].append(f"{arm} skipped: time limit"); continue
            rows = read_arm(cli, arm, qs, P, conc, warm_first)
            if rows:
                ROWS[arm] = rows
                BE.to_jsonl(OUT / "methods" / f"beam_{TAG}_{arm}.jsonl", rows)
            save()
    finally:
        srv.stop()
    return ROWS


def judge_all(ROWS, qs, extra_first=None):
    """Both judges over every arm's rows: rubric items with BEAM's prompt; for event ordering also every
    (rubric event, response line) pair with BEAM's equivalence prompt."""
    Q = {q["qid"]: q for q in qs}
    for jk, model in JUDGES.items():
        t = time.time()
        srv = B3.Srv(model, "0,1", PORT, max_len=8192, util=0.90, max_seqs=128)
        if not srv.start():
            R["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            cli = B3.Cli(model, PORT, conc=96)
            for arm, rows in ROWS.items():
                jobs, eq = [], []
                for r in rows:
                    q = Q[r["qid"]]
                    for i, item in enumerate(q["rubric"]):
                        jobs.append((r, i, BE.judge_messages(item, r["response"])))
                    if q["type"] == "event_ordering":
                        sl = BE.system_lines(r["response"])
                        r["eo_lines"] = len(sl)
                        for ri, ref in enumerate(q["rubric"]):
                            for si, s in enumerate(sl):
                                eq.append((r, ri, si, BE.equiv_messages(ref, s)))
                outs, _, _ = cli([m for _, _, m in jobs], max_new=300)
                items = defaultdict(dict)
                for (r, i, _), o in zip(jobs, outs):
                    items[r["qid"]][i] = BE.parse_score(o)
                eqo, _, _ = cli([m for *_, m in eq], max_new=4) if eq else ([], [], [])
                same = defaultdict(set)
                for (r, ri, si, _), o in zip(eq, eqo):
                    if BE.is_yes(o):
                        same[r["qid"]].add((ri, si))
                for r in rows:
                    q = Q[r["qid"]]
                    sc = [items[r["qid"]].get(i) for i in range(len(q["rubric"]))]
                    eo = None
                    if q["type"] == "event_ordering":
                        s = same[r["qid"]]
                        eo = BE.event_order_score(q["rubric"], BE.system_lines(r["response"]), lambda ri, si: (ri, si) in s)
                    r[f"{jk}_items"], r[f"{jk}_unparsed"], r[f"{jk}_eo"] = sc, sum(x is None for x in sc), eo
                    r[f"{jk}_score"] = BE.question_score(q, sc, eo)
                    r[f"{jk}_rubric_mean"] = BE.question_score({"type": "x"}, sc)
                BE.to_jsonl(OUT / "methods" / f"beam_{TAG}_{arm}.jsonl", rows)
        finally:
            srv.stop(drop_weights=True)
        R["stages"][f"judge_{jk}"] = round((time.time() - t) / 60, 1)
        save()
    for rows in ROWS.values():
        for r in rows:
            got = [r[f"{jk}_score"] for jk in JUDGES if f"{jk}_score" in r]
            if got:
                r["score"] = float(np.mean(got))
    for arm, rows in ROWS.items():
        BE.to_jsonl(OUT / "methods" / f"beam_{TAG}_{arm}.jsonl", rows)


def report(ROWS):
    out = [f"# DAMA on BEAM, run {TAG} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"Role {ROLE}, conversations {SPEC}. Reader {READER}. Score: BEAM's (mean rubric score; event ordering tau_norm), "
           "x100. `score` = mean of the two judges.", ""]
    for arm, rows in ROWS.items():
        by_split = defaultdict(list)
        for r in rows:
            by_split[r["hid"].split(":")[0]].append(r)
        for sp, rs in sorted(by_split.items()):
            cols = []
            for key in ("score", "jq_score", "jl_score"):
                if any(key in r for r in rs):
                    s = BE.split_score([r for r in rs if key in r], key)
                    cols.append((key, s))
            if not cols:
                continue
            out += [f"## {arm} | {sp} (n = {len(rs)})", "", "| judge | overall | " + " | ".join(BE.TYPES) + " |",
                    "|---|---|" + "---|" * len(BE.TYPES)]
            for key, s in cols:
                out.append(f"| {key} | {100 * s['overall']:.1f} | " + " | ".join(f"{100 * s['per_type'].get(t, float('nan')):.1f}" for t in BE.TYPES) + " |")
            ev = [r["evidence_share"] for r in rs if r.get("evidence_share") is not None]
            out += ["", f"empty responses {sum(r['empty'] for r in rs)}; unparsed judge items "
                    f"{sum(r.get('jq_unparsed', 0) + r.get('jl_unparsed', 0) for r in rs)}; mean context tokens "
                    f"{np.mean([r['context_tokens'] for r in rs]):.0f}" + (f"; evidence messages in packet {100 * np.mean(ev):.1f}%" if ev else ""), ""]
    out += [f"- settings: `{json.dumps(R['settings'], default=str)[:3000]}`", f"- arms: `{json.dumps(R['arms'])}`",
            f"- stages (min): `{json.dumps(R['stages'])}`", f"- notes: {R['notes']}", f"- errors: `{json.dumps(R['errors'])}`", f"- hours: {hours():.2f}"]
    text = "\n".join(out) + "\n"
    (OUT / f"RESULTS_BEAM_{TAG}.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment(), "config", CONFIG)
    T.pip_install()
    convs, qs = load_data()
    by = {c["hid"]: c for c in convs}
    global JUDGE_RESERVE_H
    if not SMOKE:                       # dev run: ~1.9 s per row per judge + ~5 min to load each judge
        n_rows = len(qs) * ((len(DAMA_ARMS) if ROLE in ("dama", "both", "dama_ua") else 0) + (1 if ROLE in ("full", "both") else 0))
        JUDGE_RESERVE_H = round(0.2 + 2 * n_rows * 1.9 / 3600, 2)
    R["settings"]["judge_reserve_h"] = JUDGE_RESERVE_H
    ROWS = {}
    if ROLE in ("dama", "both", "dama_ua"):
        R["settings"]["selectors"] = check_selectors()   # fail now if a selector is missing or does not load
        lines = dama_lines(convs, qs)
        P = None
        if vllm_ready():
            t = time.time()
            srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
            if srv.start():
                try:
                    S = summaries(f"http://127.0.0.1:{PORT}/v1", convs)
                finally:
                    srv.stop()
                stage("summaries", t)
                P = dama_packets(convs, qs, lines, S)
                chosen = P.pop("_summaries")
                with open(OUT / f"beam_{TAG}_summaries.jsonl", "w") as f:      # kept so later runs can reuse them
                    for hid in sorted(S):
                        f.write(json.dumps({"hid": hid, "summaries": S[hid]}) + "\n")
                with open(OUT / f"beam_{TAG}_packets.jsonl", "w") as f:
                    for q in qs:
                        f.write(json.dumps({"qid": q["qid"], "lines": lines[q["qid"]], "summaries": len(S.get(q["hid"], [])),
                                            "chosen_summaries": chosen.get(q["qid"], [])}) + "\n")
            else:
                R["errors"]["summaries"] = "reader did not serve"
        if P:
            ROWS.update(read_all(P, qs, [a for a, _ in DAMA_ARMS], conc=48))
            Q = {q["qid"]: q for q in qs}
            for arm, rows in ROWS.items():
                for r in rows:
                    r["evidence_share"] = evidence_in(by[r["hid"]], lines[r["qid"]][arm], Q[r["qid"]])
    if ROLE in ("full", "both"):
        P = fc_packets(convs, qs)
        ROWS.update(read_all(P, qs, ["full_context_32k"], conc=6, warm_first=True, extra=("--enable-prefix-caching",)))
    save(); report(ROWS)
    try:
        judge_all(ROWS, qs)
    except Exception as e:
        R["errors"]["judge"] = repr(e)
    save(); report(ROWS)
    log(f"beam {TAG} done in {hours():.2f} h; errors: {R['errors'] or 'none'}")


if __name__ == "__main__":
    main()

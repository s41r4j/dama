"""DAMA judge check J14 (2026-12-04): one stronger judge (Qwen2.5-14B-Instruct-AWQ) re-scores saved dev answers of the
sealed dress rehearsal (LongMemEval-S dev 218 x 5 arms; BEAM-500K:0-9 200 x 5 arms). No reading, no new answers.
Rules: README.md next to this file. Code below main_rejudge is ../dama_sealed_2026-12-03/dama_sealed_beam.py unchanged.

DAMA on BEAM (2026-11-14): the frozen DAMA-M against the raw LLM on a benchmark no DAMA run has opened.

Private Kaggle notebook (T4 x2). Rules: README.md next to this file (written before the run). Adapter, reader prompt
and BEAM's scoring: code/dmbm/beam.py. One script, set per kernel by CONFIG (push_beam.sh rewrites that line):
  role "dama": memory lines -> union pool -> the frozen `synth` selector -> packets, read and judged:
      m_sel500_sum    DAMA-M primary (M3): selector lines within 500 tokens + 1,000 tokens of session summaries
      m_sel1500_sum   DAMA-M secondary: the same with 1,500 tokens of lines
      dense1500_sum   control: lines by dense cosine (bge-small) within 1,500 tokens + the same summaries
  role "full": full_context_32k, the most recent 32,000 tokens (Qwen tokenizer) of the history, BEAM's own
      long-context baseline (prune from the head) in DAMA's line format.
  role "diag" (run A, 2026-11-16; BEAM 100K/500K are dev from the audit on): every arm on the saved lines of run
      `saved` (CONFIG), read in priority order, to locate the headroom: junk re-read, fixed summaries, lines only,
      gold lines, dense lines, summaries only (ARM_SPECS["diag"]; rules in README.md).
  spec: which conversations, e.g. "dev" (BEAM-100K positions 0-1, pipeline checks only), "100K:2-19", "500K:0-34".
"full_context_32k" is the most recent 32,000 tokens, not full context: it holds 3.8% (100K) / 1.3% (500K) of the
evidence messages (audit 2026-11-16). Session summaries: until 2026-11-16 this kernel called the server without
thinking off, and every summary was cut-off reasoning text; they now go through B3.Cli (thinking off, temperature 0)
and the kernel stops if the first ones still look like reasoning.
Every arm: reader Qwen3.5-9B (thinking off, temperature 0), the same system prompt and BEAM's question wrapper, at
most 800 new tokens. Judges: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct with BEAM's rubric prompt; a question's
score is the mean of the two judges' BEAM scores. Nothing is fitted or chosen on BEAM.
"""
from __future__ import annotations
import glob
import json
import random
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIG = {"role": "rejudge", "spec": "500K:0-9", "limit_h": 6.0, "tag": "j14", "saved": "",
          "arms": "ua1500_nosum,rrf1500_nosum,rag1500_nosum,dense1500_nosum,ce0_1500_nosum", "unseal": ""}
# Sealed run (docs/ROADMAP.md Phase 1-2, 2026-12-03): BEAM-1M may be read only with CONFIG["unseal"] == SEAL_KEY, which only
# the sealed kernels set, after the freeze tag. The dress rehearsal runs this same file on a BEAM-500K dev slice.
SEAL_KEY = "dama-v1-freeze"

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
for k in ("role", "spec", "limit_h", "tag", "saved", "arms", "unseal"):
    if os.environ.get(f"DAMA_BEAM_{k.upper()}"):
        CONFIG[k] = type(CONFIG[k])(os.environ[f"DAMA_BEAM_{k.upper()}"])
ROLE, SPEC, TAG = CONFIG["role"], CONFIG["spec"], CONFIG["tag"]
if "1M" in SPEC and CONFIG["unseal"] != SEAL_KEY:
    raise PermissionError("BEAM-1M is sealed until the freeze: set CONFIG['unseal'] only in the sealed kernels")
RAG_ID = os.environ.get("DAMA_BEAM_RAG", "Qwen/Qwen3-Embedding-0.6B")      # e2e run 3 / LongMemEval-M raw-history RAG
TIME_LIMIT_H = float(os.environ.get("DAMA_BEAM_SMOKE_LIMIT_H", 0.4)) if SMOKE else float(CONFIG["limit_h"])
JUDGE_RESERVE_H = 0.05 if SMOKE else (0.5 if ROLE == "full" else 0.8)
log, OUT = v0.log, v0.OUT
READER, PORT = V5.MODEL, 8015
JUDGES = {"jq": "Qwen/Qwen2.5-7B-Instruct", "jl": "unsloth/Llama-3.1-8B-Instruct"}
MAX_NEW, SUM_BUDGET, FC_TOKENS, GOLD_CAP = 800, 1000, 32000, 1500
ARM_SPECS = {   # (arm, line scorer, line budget); every arm gets the same summary block. Reading order = list order.
    "dama": [("m_sel500_sum", "synth", 500), ("m_sel1500_sum", "synth", 1500), ("dense1500_sum", "dense", 1500)],
    # run ua (2026-11-15, BEAM's second use): the frozen synth re-read with this run's summaries next to synth_ua (M6)
    "dama_ua": [("rr_synth500_sum", "synth", 500), ("ua500_sum", "synth_ua", 500), ("ua1500_sum", "synth_ua", 1500)],
    # run A: the selector pass only re-computes ua1500's lines (identity check) and the diagnostics; arms: DIAG_ARMS
    "diag": [("ua1500_sum", "synth_ua", 1500), ("dense1500_sum", "dense", 1500)]}
DIAG_ARMS = [   # (arm, lines: "saved:<arm>" | "gold" | "dense" | None, summaries: "junk" | "fixed" | None); priority order
    ("rr_ua1500_junk", "saved:ua1500_sum", "junk"),       # exact re-read of run `saved`: reader + judge noise floor
    ("ua1500_fixsum", "saved:ua1500_sum", "fixed"),       # minus the above: what real summaries change
    ("ua1500_nosum", "saved:ua1500_sum", None),           # fixsum minus this: what summaries add at all
    ("gold1500_fixsum", "gold", "fixed"),                 # retrieval ceiling at the same budget (evidence questions only)
    ("dense1500_fixsum", "dense", "fixed"),               # the selector-vs-dense result, re-measured with real summaries
    ("sum_only", None, "fixed"),                          # summaries alone; read last, dropped first by the time limit
    ("gold1500_nosum", "gold", None),                     # run B, lines-only branch (README "Run B")
    ("dense1500_nosum", "dense", None)]
DIAG_DEFAULT = ["rr_ua1500_junk", "ua1500_fixsum", "ua1500_nosum", "gold1500_fixsum", "dense1500_fixsum", "sum_only"]   # run A
if CONFIG["role"] == "diag":                                # CONFIG["arms"]: comma list, kept in DIAG_ARMS order
    _want = [a for a in CONFIG["arms"].split(",") if a] or DIAG_DEFAULT
    if set(_want) - {a for a, _, _ in DIAG_ARMS}:
        raise ValueError(f"unknown arms {set(_want) - {a for a, _, _ in DIAG_ARMS}}")
    DIAG_ARMS = [x for x in DIAG_ARMS if x[0] in _want]
# role "lines" (run C, 2026-11-22): lines only, every arm one change against the same-run control `ua1500_nosum`
# (run B's packet). POOLS: (dense_k, bm25_k, entity_k); "base" is v2lib.POOL, "x4" the pool study's all_x4.
POOLS = {"base": (256, 32, 16), "x4": (1024, 128, 64)}
LINE_ARMS = {   # arm: (line scorer, pool, selector read cap in tokens, packet budget, layout); reading order = this order
    "ua1500_nosum": ("synth_ua", "base", 14000, 1500, "date"),          # control (run B's packet)
    "uax4c28_1500_nosum": ("synth_ua", "x4", 28000, 1500, "date"),      # read step: 4x pool, 28K read cap
    "uax4c20_1500_nosum": ("synth_ua", "x4", 20000, 1500, "date"),      # ... 20K (fits the 1 s read budget)
    "ua1500_sess_nosum": ("synth_ua", "base", 14000, 1500, "session"),  # control's lines, grouped by session
    "dense1500_nosum": ("dense", None, None, 1500, "date"),             # baselines: dense cosine over every line
    "bm25_1500_nosum": ("bm25", None, None, 1500, "date"),              # BM25 over every line
    "rrf1500_nosum": ("rrf", "base", None, 1500, "date"),               # the hybrid pool's own fusion order
    "ce0_1500_nosum": ("ce0", "base", None, 1500, "date"),              # the untrained base reranker over the pool
    "ua3000_nosum": ("synth_ua", "base", 14000, 3000, "date"),
    "rag1500_nosum": ("rag", None, None, 1500, "date")}                 # raw-history RAG over every line (Qwen3-Embedding-0.6B)          # packet size (not a same-budget comparison)
if CONFIG["role"] == "lines":
    _want = [a for a in CONFIG["arms"].split(",") if a]
    if not _want or set(_want) - set(LINE_ARMS) or "ua1500_nosum" not in _want:
        raise ValueError(f"role lines: arms must name LINE_ARMS and include the control ua1500_nosum: {_want}")
    LINE_ARMS = {a: LINE_ARMS[a] for a in _want}                      # reading order = CONFIG["arms"] order (sealed: primary pair first)
# role "prompt" (2026-11-24, research plan 09 step E): run CONFIG["saved"]'s control packets re-read with a reader prompt
# that writes NOTES first, then ANSWER (as P4 on LoCoMo / LongMemEval); only the ANSWER part is judged. Control: the
# saved run's own `ua1500_nosum` rows (re-reads agree 92-95%, plateau diagnosis 08), so only the new arm is read here.
NOTES_ARMS = {"ua1500_notes": "ua1500_nosum"}     # arm: the saved run's line arm whose packets it re-reads
NOTES_MAX_NEW = 1200
NOTES_RULES = """First write NOTES: list the memory lines that matter for the question, each with its date. Check three things and write down what you find: instructions or preferences the user gave earlier that apply here; facts that changed over time (the latest one is current); and statements that contradict each other. For dates and durations, work them out step by step from the dates shown. Keep the notes under 200 words.
Then write one line that starts with "ANSWER:" followed by your reply to the user's message. In the reply, follow the user's earlier instructions and preferences. If memory statements contradict each other, say so, quote both and ask which one is correct. If MEMORY does not contain the answer, say that it is not there. Do not explain your notes in the reply."""


def notes_messages(context, question):
    return [{"role": "system", "content": BE.READER_SYSTEM},
            {"role": "user", "content": f"MEMORY:\n{context}\n\n{NOTES_RULES}\n\nQuestion: {question}"}]


def answer_part(text):
    """The reply after the last "ANSWER:" (the whole text if the marker is missing): what the judges see."""
    text = text or ""
    k = text.rfind("ANSWER:")
    return text[k + len("ANSWER:"):].strip() if k >= 0 else text.strip()


DAMA_ARMS = ([(a, 0) for a, _, _ in DIAG_ARMS] if CONFIG["role"] == "diag" else
             [(a, 1500) for a in NOTES_ARMS] if CONFIG["role"] == "prompt" else
             [("msift1500", 1500)] if CONFIG["role"] == "msift" else
             [(a, v[3]) for a, v in LINE_ARMS.items()] if CONFIG["role"] == "lines" else
             [(a, b) for a, _, b in ARM_SPECS.get(CONFIG["role"], ARM_SPECS["dama"])])
SCORERS = (sorted({v[0] for v in LINE_ARMS.values()} & {"synth", "synth_ua"}) if CONFIG["role"] == "lines" else
           sorted({m for _, m, _ in ARM_SPECS.get(CONFIG["role"], ARM_SPECS["dama"])} - {"dense"}))
R = {"settings": {"config": CONFIG, "reader": READER, "judges": JUDGES, "beam_revision": BE.REVISION, "line_chars": BE.LINE_CHARS,
                  "session_chars": BE.SESSION_CHARS, "max_new": MAX_NEW, "gold_cap": GOLD_CAP}, "arms": {}, "stages": {}, "notes": [],
     "errors": {}, "checks": {}}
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
        qs = [q for q in qs if q["hid"] == convs[0]["hid"]][::int(os.environ.get("DAMA_BEAM_SMOKE_STRIDE", 1))][:int(os.environ.get("DAMA_BEAM_SMOKE_Q", 6))]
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
    win = {}
    for m in SCORERS:
        n = M.read_scores(f"score_{m}", rows, key=f"sel_{m}", plus=None)
        R["settings"]["selector"][m] = {"dir": str(selector_dir(m)), "rc": rc.get(f"score_{m}"), "scored": n, "of": len(rows)}
        if n != len(rows):
            raise RuntimeError(f"selector {m} scored {n} of {len(rows)} questions")
        win[m] = {s["id"]: s.get("win_max") for s in map(json.loads, open(M.M0 / f"score_{m}" / "scores.jsonl"))}
    (M.M0 / "beam_pools.jsonl").unlink()
    stage("selector", t)
    spec = ARM_SPECS.get(ROLE, ARM_SPECS["dama"])
    out, Q, by = {}, {q["qid"]: q for q in qs}, {c["hid"]: c for c in convs}
    for r in rows:
        out[r["id"]] = {arm: (dense[r["id"]] if m == "dense" else sorted(int(r["idx"][i]) for i in pack(r[f"sel_{m}"], r["cost"], b)))
                        for arm, m, b in spec}
        q, conv, cap = Q[r["id"]], by[Q[r["id"]]["hid"]], np.flatnonzero(r["cap"])
        d = {"pool_lines": len(r["idx"]), "pool_evidence": evidence_in(conv, r["idx"], q),
             "read_evidence": evidence_in(conv, [r["idx"][j] for j in cap], q)}
        for m in SCORERS:
            sc = np.sort(np.asarray(r[f"sel_{m}"])[cap])[::-1]
            d[m] = {"max": round(float(sc[0]), 5) if len(sc) else None, "top5": round(float(sc[:5].mean()), 5) if len(sc) else None,
                    "win_max": win[m].get(r["id"])}
        DIAG[r["id"]] = d
    return out


DIAG = {}                    # qid -> pool / selector diagnostics, written to the packets file


def summaries(convs):
    """dmbm SummaryMemory's write step (its prompt, at most 12,000 characters per session, 220 new tokens) over sessions
    cut so that the writer reads every message (beam.summary_sessions). Through B3.Cli: thinking off, temperature 0
    (SummaryMemory gets the same from dmbm's count_llm patch; this kernel's first versions bypassed it). The first
    GUARD_N summaries are checked before the rest are written: the run stops if more than 5% look like reasoning."""
    import re
    from dmbm.systems import rag as RG
    cli = B3.Cli(READER, PORT, conc=64)
    jobs = [(c["hid"], k, d, text) for c in convs for k, (_, d, text) in enumerate(BE.summary_sessions(c))]
    msgs = [[{"role": "user", "content": RG.SUMMARY_PROMPT.format(date=d, text="\n".join(f"{s}: {x}" for s, x in ms)[:RG.SummaryMemory.MAX_CHARS])}]
            for _, _, d, ms in jobs]
    clean = lambda part: [re.sub(r"<think>.*?</think>", "", o or "", flags=re.S).strip() for o in part]
    GUARD_N = min(48, len(jobs))
    outs = clean(cli(msgs[:GUARD_N], max_new=220)[0])
    bad, empty = sum(map(BE.is_thinking_trace, outs)), sum(not o for o in outs)
    R["checks"]["summary_guard"] = {"checked": len(outs), "thinking_traces": bad, "broad_reasoning_like": sum(map(BE.looks_like_reasoning, outs)),
                                    "empty": empty, "samples": [o[:400] for o in outs[:3]]}
    log("summary guard:", R["checks"]["summary_guard"]); save()
    if bad > 0.05 * len(outs) or empty > 0.05 * len(outs):
        raise RuntimeError(f"summaries look wrong ({bad} thinking traces, {empty} empty of {len(outs)}); see checks.summary_guard")
    for k in range(GUARD_N, len(jobs), 512):
        outs += clean(cli(msgs[k:k + 512], max_new=220)[0])
    S = defaultdict(list)
    for (hid, k, date, _), s in zip(jobs, outs):
        if s:
            S[hid].append((k, date, s))
    written, bad = sum(len(v) for v in S.values()), sum(map(BE.is_thinking_trace, outs))
    R["settings"]["summaries"] = {"sessions": len(jobs), "written": written, "via": "B3.Cli", "thinking_traces": bad,
                                  "broad_reasoning_like": sum(map(BE.looks_like_reasoning, outs)), "failed_requests": getattr(cli, "failed", None)}
    if written < 0.98 * len(jobs) or bad > 0.02 * len(jobs):           # B3.Cli returns "" after 3 failed attempts
        S0 = {h: [(d, x) for _, d, x in sorted(v)] for h, v in S.items()}
        write_summaries(S0); save()                                     # kept for inspection before stopping
        raise RuntimeError(f"summary stage: {written} of {len(jobs)} written, {bad} thinking traces")
    return {h: [(d, s) for _, d, s in sorted(v)] for h, v in S.items()}


SUM_HEAD = "SESSION SUMMARIES (overviews of whole sessions, most related to the question; check details in the memory lines):\n"
LINE_HEAD = "MEMORY LINES (exact words, by date):\n"


def choose_summaries(convs, qs, S):
    """v5_packets' rule (dama_test1): per question, session summaries by cosine to the question within 1,000 tokens,
    shown in session order. -> {qid: [summary index]}"""
    from dmbm.systems import rag as RG
    from dmbm.systems.base import ntok
    enc = lambda xs: RG.encoder().encode(xs, normalize_embeddings=True, batch_size=64)
    out = {}
    for c in convs:
        sl = S.get(c["hid"], [])
        scost = [ntok(x) + 1 for x in sum_texts(sl)]
        svec = enc([s for _, s in sl]) if sl else np.zeros((0, 384))
        mine = [q for q in qs if q["hid"] == c["hid"]]
        qv = enc([RG.PREFIX + q["question"] for q in mine]) if mine else []
        for q, v in zip(mine, qv):
            out[q["qid"]] = sorted(T.pick(sorted(range(len(sl)), key=lambda i: -float(svec[i] @ v)), scost, SUM_BUDGET))
    return out


def sum_texts(sl):
    return [f"[s:{k + 1}] ({d}) {s}" for k, (d, s) in enumerate(sl)]


def packet(sums, lines):
    """sums / lines: lists of rendered strings, or None for "this part is left out". With both: the M3 packet."""
    if sums is not None and lines is not None:
        return SUM_HEAD + "\n".join(sums) + "\n\n" + LINE_HEAD + "\n".join(lines)
    return SUM_HEAD + "\n".join(sums) if sums is not None else LINE_HEAD + "\n".join(lines or [])


def dama_packets(convs, qs, lines, S):
    """The M3 construction for every arm of roles dama / dama_ua: chosen summaries, then the arm's lines in date order."""
    chosen = choose_summaries(convs, qs, S)
    text = {c["hid"]: render_lines(c) for c in convs}
    P = defaultdict(dict)
    for q in qs:
        st = sum_texts(S.get(q["hid"], []))
        for arm, _ in DAMA_ARMS:
            P[arm][q["qid"]] = packet([st[i] for i in chosen[q["qid"]]], [text[q["hid"]][i] for i in lines[q["qid"]][arm]])
    P["_summaries"] = chosen
    return P


# ------------------------------------------------------------------------------------------ run A (role "diag")
def saved_inputs(convs, qs):
    """Run CONFIG["saved"]'s packets (lines + chosen summaries), summaries and ua1500_sum rows, from an attached kernel
    output (or DAMA_BEAM_SAVED_DIR). Every question and conversation must be there: nothing is silently re-made."""
    tag = CONFIG["saved"]
    root = os.environ.get("DAMA_BEAM_SAVED_DIR")
    find = lambda name: sorted(glob.glob(f"{root}/**/{name}" if root else f"/kaggle/input/**/{name}", recursive=True), key=len)
    paths = {k: find(f"beam_{tag}_{k}.jsonl") for k in ("packets", "summaries", "ua1500_sum")}
    for k, v in paths.items():
        if not v:
            raise FileNotFoundError(f"beam_{tag}_{k}.jsonl not attached")
    pk = {r["qid"]: r for r in map(json.loads, open(paths["packets"][0]))}
    sm = {r["hid"]: [tuple(x) for x in r["summaries"]] for r in map(json.loads, open(paths["summaries"][0]))}
    rows = {r["qid"]: r for r in map(json.loads, open(paths["ua1500_sum"][0]))}
    miss_q = [q["qid"] for q in qs if q["qid"] not in pk or q["qid"] not in rows]
    miss_c = [c["hid"] for c in convs if len(sm.get(c["hid"], [])) != len(BE.summary_sessions(c))]
    if miss_q or miss_c:
        raise ValueError(f"saved run {tag}: {len(miss_q)} questions / conversations {miss_c[:5]} missing or incomplete")
    R["settings"]["saved"] = {"tag": tag, **{k: v[0] for k, v in paths.items()}}
    return pk, sm, rows


def gold_lines(conv, q, cap=GOLD_CAP):
    """Every line of the question's evidence messages, in date order, up to `cap` tokens (None without evidence)."""
    if not q["evidence"]:
        return None
    ev, out, used = set(q["evidence"]), [], 0
    for t in conv["turns"]:
        if t["mid"] in ev:
            c = L.ntok(L.render(t, True)) + 1
            if used + c > cap:
                DIAG.setdefault(q["qid"], {})["gold_cut"] = True
                break
            out.append(t["i"]); used += c
    return out


def diag_packets(convs, qs, pk, junk, fixed, chosen_fixed, dense):
    """Packets of DIAG_ARMS. Junk arm: the saved summaries with the saved chosen indices (an exact re-read)."""
    by = {c["hid"]: c for c in convs}
    rendered = {c["hid"]: render_lines(c) for c in convs}
    P, LINES = defaultdict(dict), defaultdict(dict)
    for q in qs:
        conv, qid = by[q["hid"]], q["qid"]
        text = rendered[q["hid"]]
        sums = {"junk": [sum_texts(junk[q["hid"]])[i] for i in pk[qid]["chosen_summaries"]],
                "fixed": [sum_texts(fixed.get(q["hid"], []))[i] for i in chosen_fixed[qid]], None: None}
        for arm, src, sk in DIAG_ARMS:
            idx = (pk[qid]["lines"][src.split(":", 1)[1]] if src and src.startswith("saved:") else
                   gold_lines(conv, q) if src == "gold" else dense[qid] if src == "dense" else [])
            if idx is None:
                continue                                  # gold arm: questions without evidence are not read
            LINES[arm][qid] = idx
            P[arm][qid] = packet(sums[sk], [text[i] for i in idx] if src else None)
    return P, LINES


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
    random.Random(13).shuffle(order)          # sealed kernel: an arm cut by time reads a fixed random subset (same for every arm)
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
        notes = arm in NOTES_ARMS
        msg = notes_messages if notes else BE.reader_messages
        outs, ptoks, ms = cli([msg(P[arm][q["qid"]], q["question"]) for q in part], max_new=NOTES_MAX_NEW if notes else MAX_NEW)
        for q, o, pt, m in zip(part, outs, ptoks, ms):
            resp = answer_part(o) if notes else (o or "")
            rows.append({"arm": arm, "qid": q["qid"], "hid": q["hid"], "type": q["type"], "question": q["question"], "response": resp,
                         "empty": not resp.strip(), "reader_prompt_tokens": pt, "reader_ms": m, "context_tokens": L.ntok(P[arm][q["qid"]]),
                         **({"raw": o or "", "answer_marker": "ANSWER:" in (o or "")} if notes else {})})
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


def gpu_free():
    """Free GPU memory held by models this process loaded (rag, ce0) before vLLM starts: vLLM refuses to start when
    free memory is below util x total (BEAM rehearsal 2026-12-03: 1.5 GiB still held after rag + ce0, no gc.collect)."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


def vllm_util(want):
    """vLLM's gpu_memory_utilization: `want`, or lower when another allocation still holds memory (free < want x total);
    the change is only the KV-cache size, and is recorded."""
    gpu_free()
    try:
        import torch
        if not torch.cuda.is_available():
            return want
        frac = min(torch.cuda.mem_get_info(d)[0] / torch.cuda.mem_get_info(d)[1] for d in range(torch.cuda.device_count()))
    except Exception:
        return want
    if frac >= want + 0.005:
        return want
    got = max(0.70, round(frac - 0.02, 2))
    R["notes"].append(f"vLLM util {want} -> {got} (free fraction {frac:.3f})")
    return got


def read_all(P, qs, arms, conc, warm_first=False, extra=()):
    ROWS = {}
    gpu_free()
    try:
        import torch
        if torch.cuda.is_available():
            R["settings"]["gpu_free_before_reader_gib"] = [round(torch.cuda.mem_get_info(d)[0] / 2**30, 2) for d in range(torch.cuda.device_count())]
            log("free GPU memory before the reader (GiB):", R["settings"]["gpu_free_before_reader_gib"])
    except Exception as e:
        R["notes"].append(f"memory check failed: {e}")
    if not vllm_ready():
        R["errors"]["vllm"] = "install failed"; return ROWS
    srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=vllm_util(0.92), max_seqs=64, extra=extra)
    ok = srv.start()
    if not ok and extra:
        R["notes"].append(f"reader did not start with {list(extra)}; started without")
        srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=vllm_util(0.92), max_seqs=64)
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
        srv = B3.Srv(model, "0,1", PORT, max_len=8192, util=vllm_util(0.90), max_seqs=128)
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


def write_summaries(S):
    with open(OUT / f"beam_{TAG}_summaries.jsonl", "w") as f:      # right after the stage, so later runs can reuse them
        for hid in sorted(S):
            f.write(json.dumps({"hid": hid, "summaries": S[hid]}) + "\n")


def write_packets(qs, lines, S, chosen):
    with open(OUT / f"beam_{TAG}_packets.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps({"qid": q["qid"], "lines": lines.get(q["qid"], {}), "summaries": len(S.get(q["hid"], [])),
                                "chosen_summaries": chosen.get(q["qid"], []), "diag": DIAG.get(q["qid"])}) + "\n")


def run_diag(convs, qs):
    """Run A. Order: saved inputs and the exact-re-read check (minutes), selector pass (identity check, diagnostics),
    fixed summaries, packets, reading in DIAG_ARMS order. Judging happens in main()."""
    pk, junk, saved_rows = saved_inputs(convs, qs)
    arms = [a for a, _, _ in DIAG_ARMS]
    R["settings"]["diag_arms"] = arms
    empty = {q["qid"]: [] for q in qs}
    if "rr_ua1500_junk" in arms:
        P0, _ = diag_packets(convs, qs, pk, junk, {}, empty, empty)
        mism = [k for k, v in P0["rr_ua1500_junk"].items() if L.ntok(v) != saved_rows[k]["context_tokens"]]
        R["checks"]["junk_packet_tokens"] = {"mismatch": len(mism), "of": len(P0["rr_ua1500_junk"]), "examples": mism[:5]}
        log("junk packet check:", R["checks"]["junk_packet_tokens"]); save()
        if mism:
            raise RuntimeError(f"the junk re-read is not exact: {len(mism)} packets differ from run {CONFIG['saved']}")
    R["settings"]["selectors"] = check_selectors()
    lines = dama_lines(convs, qs)
    R["checks"]["ua1500_lines_identical"] = {"same": sum(lines[k]["ua1500_sum"] == pk[k]["lines"]["ua1500_sum"] for k in lines), "of": len(lines)}
    log("selector identity:", R["checks"]["ua1500_lines_identical"]); save()
    if not vllm_ready():
        R["errors"]["vllm"] = "install failed"; return {}
    S, chosen = {}, {q["qid"]: [] for q in qs}
    if any(sk == "fixed" for _, _, sk in DIAG_ARMS):
        t = time.time()
        srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=vllm_util(0.92), max_seqs=64)
        if not srv.start():
            R["errors"]["summaries"] = "reader did not serve"; return {}
        try:
            S = summaries(convs)
        finally:
            srv.stop()
        stage("summaries", t)
        write_summaries(S)
        chosen = choose_summaries(convs, qs, S)
    else:
        R["notes"].append("no arm uses new summaries: summary stage skipped")
    P, LINES = diag_packets(convs, qs, pk, junk, S, chosen, {k: v["dense1500_sum"] for k, v in lines.items()})
    write_packets(qs, {k: {a: LINES[a].get(k) for a, _, _ in DIAG_ARMS} for k in lines}, S, chosen)
    R["checks"]["gold"] = {"questions": max([len(P[a]) for a in arms if a.startswith("gold")] or [0]),
                           "cut_at_cap": sum(bool(d.get("gold_cut")) for d in DIAG.values())}
    ROWS = read_all(P, qs, arms, conc=48)
    by, Q = {c["hid"]: c for c in convs}, {q["qid"]: q for q in qs}
    for arm, rows in ROWS.items():
        for r in rows:
            r["evidence_share"] = evidence_in(by[r["hid"]], LINES[arm][r["qid"]], Q[r["qid"]])
    return ROWS


# ------------------------------------------------------------------------------------------ run C (role "lines")
SESS_HEAD = ("MEMORY LINES (exact words), grouped by conversation session, sessions in time order; "
             "when two lines disagree, the later one is current:\n")


def sess_packet(conv, idx, text):
    """The same lines as the date-order packet, under one header per session (its number and date)."""
    out, cur = [], None
    for i in idx:
        t = conv["turns"][i]
        if t["session"] != cur:
            cur = t["session"]
            out.append(f"--- session {int(cur[1:]) + 1} ({t['date']}) ---")
        out.append(text[i])
    return SESS_HEAD + "\n".join(out)


def ce_scores(rows):
    """The untrained base reranker (the selector's starting point) on every pool line, pointwise, fp16 on GPU."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from dama_model.selector import _config
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(M.CE_ID)
    m = AutoModelForSequenceClassification.from_pretrained(M.CE_ID, config=_config(M.CE_ID)).to(dev).eval()
    if dev == "cuda":
        m.half()
    from dama_model.contract import full_scores
    for r in rows:                                   # only the lines the selector reads (same read cap): a fair comparison
        keep = np.flatnonzero(r["cap"]).tolist()     # (2026-11-23; run C scored the whole pool, which favoured ce0)
        lines, out = [r["lines"][j] for j in keep], []
        for s in range(0, len(lines), 128):
            b = tok([r["question"]] * len(lines[s:s + 128]), lines[s:s + 128], truncation=True, max_length=256,
                    padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out += m(**b).logits.float().view(-1).cpu().tolist()
        r["ce0"] = full_scores(r["rrf"], r["cap"], 1 / (1 + np.exp(-np.asarray(out)))) if keep else np.asarray(r["rrf"], dtype=float)
    del m
    gpu_free()


def line_packets(convs, qs):
    """Run C: per question and arm, the packet lines (turn indices, date order) and the packet text."""
    import gc
    import torch
    from sentence_transformers import SentenceTransformer
    from dama_agent.hybrid import HybridConfig
    from dama_model.contract import read_cap
    t = time.time()
    keys = sorted({(p, c or 14000) for _, p, c, _, _ in LINE_ARMS.values() if p})     # (pool, read cap) row sets
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bge = SentenceTransformer(v0.EMBED_ID, device=dev)
    enc = lambda xs: bge.encode([L.BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True, batch_size=128)
    rows, LINES = {k: [] for k in keys}, defaultdict(dict)
    for c in convs:
        turns = c["turns"]
        vec = bge.encode(L.key_texts(turns), batch_size=256 if dev == "cuda" else 16, normalize_embeddings=True, convert_to_numpy=True)
        r = L.build_reader(turns, vec, enc)
        base_cfg, cost = r.cfg, [L.ntok(x) + 1 for x in render_lines(c)]
        if any(v[0] == "rag" for v in LINE_ARMS.values()):
            RAG_IN[c["hid"]] = ([M._ID.sub("", x) for x in r.texts], cost)
        mine = [q for q in qs if q["hid"] == c["hid"]]
        for q, v in zip(mine, enc([q["question"] for q in mine])):
            for arm, (m, _, _, b, _) in LINE_ARMS.items():
                if m in ("dense", "bm25"):
                    s = vec @ v if m == "dense" else np.asarray(r.sparse.bm25(q["question"]), dtype=np.float64)
                    LINES[arm][q["qid"]] = sorted(int(i) for i in pack(s, cost, b))
            for p in sorted({p for p, _ in keys}):
                dk, bk, ek = POOLS[p]
                r.cfg = HybridConfig(**{**base_cfg.__dict__, "dense_k": dk, "bm25_k": bk, "entity_k": ek})
                row = {"id": q["qid"], **M.pool_row(r, turns, q["question"], v, [])}
                for (p2, cap) in keys:
                    if p2 == p:
                        rows[(p, cap)].append({**row, "cap": read_cap(row["rrf"], row["cost"], pool_cap=cap)})
            r.cfg = base_cfg
        log(f"lines {c['hid']}: {len(turns)} turns, {len(mine)} questions, {(time.time() - t) / 60:.1f} min")
    del bge; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    stage("pools", t)
    if RAG_IN:
        t = time.time()
        rag_lines(qs, LINES)
        stage("rag", t)
    t = time.time()
    M.M0.mkdir(parents=True, exist_ok=True)
    need = {(p, c) for m, p, c, _, _ in LINE_ARMS.values() if m in SCORERS}
    jobs = []
    for m in SCORERS:
        for (p, cap) in sorted(need):
            f = M.M0 / f"beam_pools_{p}{cap}.jsonl"
            M.sel_file(rows[(p, cap)], f, False)
            jobs.append((f"score_{m}_{p}{cap}", M.train_args(f"score_{m}_{p}{cap}", None, f, epochs=0, init=selector_dir(m))))
    rc = M.run_jobs(jobs)                                  # one job per GPU
    R["settings"]["selector"] = {}
    for m in SCORERS:
        for (p, cap) in sorted(need):
            name = f"score_{m}_{p}{cap}"
            n = M.read_scores(name, rows[(p, cap)], key=f"sel_{m}", plus=None)
            R["settings"]["selector"][name] = {"rc": rc.get(name), "scored": n, "of": len(rows[(p, cap)])}
            if n != len(rows[(p, cap)]):
                raise RuntimeError(f"{name} scored {n} of {len(rows[(p, cap)])} questions")
            (M.M0 / f"beam_pools_{p}{cap}.jsonl").unlink()
    stage("selector", t)
    if any(v[0] == "ce0" for v in LINE_ARMS.values()):
        t = time.time()
        ce_scores(rows[("base", 14000)])
        stage("ce0", t)
    Q, by = {q["qid"]: q for q in qs}, {c["hid"]: c for c in convs}
    for arm, (m, p, c, b, _) in LINE_ARMS.items():
        if m in ("dense", "bm25", "rag"):
            continue
        key = f"sel_{m}" if m in SCORERS else m
        for row in rows[(p, c or 14000)]:
            LINES[arm][row["id"]] = sorted(int(row["idx"][i]) for i in pack(row[key], row["cost"], b))
    for (p, cap), rs in rows.items():                       # the funnel per pool setting: pool -> lines read
        for row in rs:
            q = Q[row["id"]]; conv = by[q["hid"]]
            DIAG.setdefault(row["id"], {})[f"{p}{cap}"] = {
                "pool_lines": len(row["idx"]), "read_lines": int(np.sum(row["cap"])), "pool_evidence": evidence_in(conv, row["idx"], q),
                "read_evidence": evidence_in(conv, [row["idx"][j] for j in np.flatnonzero(row["cap"])], q)}
    del rows; gc.collect()
    P = defaultdict(dict)
    for conv in convs:
        text = render_lines(conv)
        for q in qs:
            if q["hid"] != conv["hid"]:
                continue
            for arm, (*_, lay) in LINE_ARMS.items():
                idx = LINES[arm][q["qid"]]
                P[arm][q["qid"]] = sess_packet(conv, idx, text) if lay == "session" else packet(None, [text[i] for i in idx])
    return P, LINES


RAG_IN = {}                  # hid -> (line texts without ids, line token costs), filled by line_packets


def rag_lines(qs, LINES):
    """Raw-history RAG as e2e run 3 (rag_lines) and the LongMemEval-M run: Qwen3-Embedding-0.6B (fp16, query prompt)
    cosine between the question and every line of the whole history (no pool, no read cap), best lines packed to the
    arm's budget."""
    import torch
    from sentence_transformers import SentenceTransformer
    cuda = torch.cuda.is_available()
    m = SentenceTransformer(RAG_ID, device="cuda" if cuda else "cpu")
    if cuda:
        m.half()
    m.max_seq_length = 512
    arms = [(a, v[3]) for a, v in LINE_ARMS.items() if v[0] == "rag"]
    for hid, (texts, cost) in RAG_IN.items():
        mine = [q for q in qs if q["hid"] == hid]
        if not mine:
            continue
        E = m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        QV = m.encode([q["question"] for q in mine], prompt_name="query" if "query" in (m.prompts or {}) else None,
                      normalize_embeddings=True, convert_to_numpy=True)
        for q, v in zip(mine, QV):
            s = E @ v
            for arm, b in arms:
                LINES[arm][q["qid"]] = sorted(int(i) for i in pack(s, cost, b))
        log(f"rag {hid}: {len(texts)} lines, {len(mine)} questions")
    R["settings"]["rag"] = {"model": RAG_ID, "histories": len(RAG_IN)}
    del m, E, QV
    RAG_IN.clear()
    gpu_free()


def saved_lines_check(LINES):
    """Report only: the control's lines against run CONFIG["saved"]'s ua1500_sum lines (same selector, pool, cap)."""
    tag, root = CONFIG["saved"], os.environ.get("DAMA_BEAM_SAVED_DIR")
    if not tag:
        return
    hits = sorted(glob.glob(f"{root}/**/beam_{tag}_packets.jsonl" if root else f"/kaggle/input/**/beam_{tag}_packets.jsonl", recursive=True), key=len)
    if not hits:
        R["notes"].append(f"saved packets of run {tag} not attached: control identity not checked"); return
    pk = {r["qid"]: r["lines"].get("ua1500_sum") for r in map(json.loads, open(hits[0]))}
    mine = LINES["ua1500_nosum"]
    R["checks"]["control_lines_identical"] = {"same": sum(pk.get(k) == v for k, v in mine.items()), "of": len(mine),
                                              "saved_run": tag, "examples_differ": [k for k, v in mine.items() if pk.get(k) != v][:5]}
    log("control identity:", R["checks"]["control_lines_identical"]); save()


def run_lines(convs, qs):
    R["settings"]["line_arms"] = {a: list(v) for a, v in LINE_ARMS.items()}
    R["settings"]["pools"] = POOLS
    if SCORERS:
        R["settings"]["selectors"] = check_selectors()
    P, LINES = line_packets(convs, qs)
    saved_lines_check(LINES)
    write_packets(qs, {q["qid"]: {a: LINES[a].get(q["qid"]) for a in LINE_ARMS} for q in qs}, {}, {})
    ROWS = read_all(P, qs, list(LINE_ARMS), conc=48)
    by, Q = {c["hid"]: c for c in convs}, {q["qid"]: q for q in qs}
    for arm, rows in ROWS.items():
        for r in rows:
            r["evidence_share"] = evidence_in(by[r["hid"]], LINES[arm][r["qid"]], Q[r["qid"]])
    return ROWS


def run_prompt(convs, qs):
    """Role "prompt": the saved run's packets (lines in date order) read with NOTES_ARMS' prompt. Identity check: each
    rebuilt packet has the token count of the saved control row (`context_tokens`)."""
    tag, root = CONFIG["saved"], os.environ.get("DAMA_BEAM_SAVED_DIR")
    find = lambda name: sorted(glob.glob(f"{root}/**/{name}" if root else f"/kaggle/input/**/{name}", recursive=True), key=len)
    pk_path, ctl_path = find(f"beam_{tag}_packets.jsonl"), find(f"beam_{tag}_ua1500_nosum.jsonl")
    if not pk_path or not ctl_path:
        raise FileNotFoundError(f"run {tag}'s packets or control rows are not attached")
    pk = {r["qid"]: r["lines"] for r in map(json.loads, open(pk_path[0]))}
    ctl = {r["qid"]: r for r in map(json.loads, open(ctl_path[0]))}
    miss = [q["qid"] for q in qs if q["qid"] not in pk or q["qid"] not in ctl]
    if miss:
        raise ValueError(f"run {tag}: {len(miss)} questions missing, e.g. {miss[:3]}")
    P, LINES, same = defaultdict(dict), defaultdict(dict), 0
    for conv in convs:
        text = render_lines(conv)
        for q in qs:
            if q["hid"] != conv["hid"]:
                continue
            for arm, src in NOTES_ARMS.items():
                idx = pk[q["qid"]][src]
                LINES[arm][q["qid"]] = idx
                P[arm][q["qid"]] = packet(None, [text[i] for i in idx])
            same += L.ntok(P[arm][q["qid"]]) == ctl[q["qid"]]["context_tokens"]
    R["checks"]["control_packets_identical_tokens"] = {"same": same, "of": len(qs), "saved_run": tag}
    R["settings"]["notes_prompt"] = NOTES_RULES
    log("prompt role: packets rebuilt; token identity with the saved control:", R["checks"]["control_packets_identical_tokens"]); save()
    if same < 0.99 * len(qs):
        raise ValueError(f"rebuilt packets differ from run {tag}'s control: {same} of {len(qs)} identical")
    ROWS = read_all(P, qs, list(NOTES_ARMS), conc=48)
    by, Q = {c["hid"]: c for c in convs}, {q["qid"]: q for q in qs}
    for arm, rows in ROWS.items():
        for r in rows:
            r["evidence_share"] = evidence_in(by[r["hid"]], LINES[arm][r["qid"]], Q[r["qid"]])
        R["arms"][arm]["answer_marker"] = sum(r["answer_marker"] for r in rows)
    return ROWS


# ------------------------------------------------------------------------------------------- MemSifter baseline
MS_ID = os.environ.get("DAMA_BEAM_MS", "zstanjj/MemSifter-4B-Thinking")
MS_EMB, MS_SESS_TOK, MS_TOPK, MS_THINK, MS_BUDGET = "BAAI/bge-m3", 750, 20, 4096, 1500
MS_TEMP, MS_CLOSE, MS_ANSWER = 0.6, "\n</think>\n\n<ranking>", 256   # ms2: a bare </think> let 11 of 13 keep reasoning    # toolkit: temperature 0.6, max_output_tokens 4096
MS_ONLY0 = os.environ.get("DAMA_BEAM_MS_ONLY0", "") == "1" or CONFIG["arms"] == "only0"   # pre-declared half (README)
MS_PROMPT = ("Given the following conversation sessions and a query, rank the sessions from most relevant to least relevant.\n\n"
             "{history}\n\nQuery: {current}\n\nOutput your reasoning inside <think>...</think> tags, then output a comma-separated "
             "list of 0-based session indices in descending order of relevance inside <ranking>...</ranking> tags. "
             "Example for 3 sessions: <think> reasoning </think><ranking>2,0,1</ranking>")   # MemSifter toolkit, verbatim


def ms_sessions(conv):
    """Pseudo-sessions: consecutive messages of one BEAM batch, up to ~MS_SESS_TOK tokens (BEAM batches are 25-45K
    tokens; MemSifter was trained on sessions of a few thousand tokens or less)."""
    out, cur, used = [], [], 0
    for m in conv["messages"]:
        n = L.ntok(m["text"])
        if cur and (m["batch"] != cur[-1]["batch"] or used + n > MS_SESS_TOK):
            out.append(cur); cur, used = [], 0
        cur.append(m); used += n
    if cur:
        out.append(cur)
    return out


def ms_history(sessions):
    """MemSifter's construct_history_text / construct_session_text format (utils/session_process.py)."""
    h = ""
    for sid, sess in enumerate(sessions):
        h += f"<session{sid}> <date>{sess[0]['date']}</date>\n"
        k = {"user": 0, "assistant": 0}
        for m in sess:
            role = m["role"] if m["role"] in k else "user"
            k[role] += 1
            h += f"<{role}{k[role]}>{m['text']}</{role}>\n"
        h += "</session>\n"
    return h.strip()


def ms_parse(text):
    """robust_session_ranking_parse: indices after </think> inside <ranking>...</ranking>; [] if anything fails."""
    try:
        t = (text or "").split("</think>", 1)[1]
        r = t.split("<ranking>", 1)[1].split("</ranking>", 1)[0]
        return [int(x.strip()) for x in r.split(",")]
    except Exception:
        return []


def ms_rank_all(port, prompts, conc=16):
    """MemSifter's own request path (run ms1 used the readers' client: temperature 0, enable_thinking False, and
    3,072 tokens, so no ranking closed its thinking). Raw /v1/completions on the chat-templated prompt (the template's
    default thinking mode, as the toolkit's llm.chat), temperature 0.6 with the model's generation_config top_p/top_k,
    a fixed seed, at most MS_THINK tokens (the toolkit's max_output_tokens). If the thinking is still open at that
    budget, it is closed with "</think>" and MemSifter writes its ranking in at most MS_ANSWER more tokens (Qwen's
    thinking-budget method); such rankings are counted as `forced`. Returns [(text, prompt_tokens, gen_tokens, forced)]."""
    import urllib.request

    def post(prompt, max_new):
        body = {"model": "m", "prompt": prompt, "max_tokens": max_new, "temperature": MS_TEMP, "seed": v0.SEED,
                "skip_special_tokens": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=3600).read())
                u = j.get("usage", {})
                return j["choices"][0]["text"], int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
            except Exception:
                time.sleep(5 * (attempt + 1))
        return None, 0, 0

    def one(prompt):
        text, pt, gt = post(prompt, MS_THINK)
        if text is None:
            return "", pt, gt, False
        if "</think>" in text:
            return text, pt, gt, False
        more, _, g2 = post(prompt + text + MS_CLOSE, MS_ANSWER)
        if "</ranking>" not in (more or ""):           # cut at the index list if the closing tag never came
            import re
            m = re.match(r"\s*([\d\s,]*\d)", more or "")
            more = (m.group(1) if m else "") + "</ranking>"
        return text + MS_CLOSE + more, pt, gt + g2, True

    with ThreadPoolExecutor(conc) as ex:
        return list(ex.map(one, prompts))


def run_msift(convs, qs):
    """Role "msift": MemSifter-4B-Thinking (2603.03379; trained on LoCoMo and LongMemEval, not BEAM) as a line
    selector at the same reader and budget. bge-m3 picks the top MS_TOPK pseudo-sessions (as its toolkit), MemSifter
    ranks them, and the packet takes their lines in ranked order up to MS_BUDGET tokens (date order in the packet).
    An unparsed ranking falls back to the bge-m3 order (as the toolkit's rerank)."""
    import gc
    import torch
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    emb = SentenceTransformer(MS_EMB, device="cuda" if torch.cuda.is_available() else "cpu")
    emb.max_seq_length = 512
    if torch.cuda.is_available():
        emb.half()
    jobs, meta = [], {}
    for conv in convs:
        sess = ms_sessions(conv)
        E = emb.encode(["\n".join(f"{m['role']}: {m['text']}" for m in s) for s in sess], batch_size=32,
                       normalize_embeddings=True, convert_to_numpy=True)
        mine = [q for q in qs if q["hid"] == conv["hid"]]
        Qv = emb.encode([q["question"] for q in mine], normalize_embeddings=True, convert_to_numpy=True)
        for q, v in zip(mine, Qv):
            top = np.argsort(-(E @ v), kind="stable")[:MS_TOPK].tolist()
            meta[q["qid"]] = (conv, [sess[i] for i in top])
            if not MS_ONLY0 or q["qid"].endswith(":0"):
                jobs.append(q)
    R["settings"]["msift"] = {"model": MS_ID, "embedder": MS_EMB, "session_tokens": MS_SESS_TOK, "top_k": MS_TOPK,
                              "think_max": MS_THINK, "budget": MS_BUDGET, "temperature": MS_TEMP, "forced_close": MS_ANSWER,
                              "only_index0": MS_ONLY0,
                              "sessions_per_conv": round(float(np.mean([len(ms_sessions(c)) for c in convs])), 1)}
    del emb; gc.collect(); torch.cuda.empty_cache()
    stage("msift_prefilter", t0)
    rank = {}
    if not vllm_ready():
        R["errors"]["vllm"] = "install failed"; return {}
    srv = B3.Srv(MS_ID, "0,1", PORT, max_len=24576, util=vllm_util(0.90), max_seqs=16)
    if not srv.start():
        R["errors"]["msift"] = "MemSifter did not serve"; return {}
    t1 = time.time()
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MS_ID, trust_remote_code=True)
        step, gate = 16, None
        for k in range(0, len(jobs), step):
            if left_h(JUDGE_RESERVE_H + 0.6 + 0.9) <= 0:    # keep time to read and judge (+ one chunk, ~0.9 h)
                R["notes"].append(f"msift ranking stopped at {k} of {len(jobs)}: time limit"); break
            part = jobs[k:k + step]
            prompts = [tok.apply_chat_template([{"role": "user", "content": MS_PROMPT.format(
                history=ms_history(meta[q["qid"]][1]), current=q["question"])}], tokenize=False, add_generation_prompt=True)
                for q in part]
            for q, (o, pt, gt, forced) in zip(part, ms_rank_all(PORT, prompts)):
                rank[q["qid"]] = (ms_parse(o), pt, "</think>" in o and not forced, o[-300:], gt, forced)
            log(f"msift ranked {min(k + step, len(jobs))}/{len(jobs)}")
            if gate is None:                                  # README Run M: the 80% parse gate, on the first chunk
                gate = sum(bool(rank[q["qid"]][0]) for q in part) / len(part)
                R["checks"]["msift_gate_first_chunk"] = round(gate, 3)
                if gate < 0.8:
                    R["errors"]["msift"] = f"parse gate failed on first chunk: {gate:.2f}"; save(); return {}
    finally:
        srv.stop()
    stage("msift_rank", t1)
    P, LINES, parsed, prompt_tok = {"msift1500": {}}, {"msift1500": {}}, 0, []
    for q in jobs:
        if q["qid"] not in rank:
            continue
        conv, cand = meta[q["qid"]]
        got, pt, closed, tail, _, _ = rank[q["qid"]]
        order = list(dict.fromkeys(i for i in got if 0 <= i < len(cand)))
        parsed += bool(order)
        prompt_tok.append(pt)
        order += [i for i in range(len(cand)) if i not in order]
        text, by_mid = render_lines(conv), defaultdict(list)
        for i, t in enumerate(conv["turns"]):
            by_mid[t["mid"]].append(i)
        chosen, used = [], 0
        for si in order:
            for m in cand[si]:
                for i in by_mid[m["id"]]:
                    c = L.ntok(text[i]) + 1
                    if used + c <= MS_BUDGET:
                        chosen.append(i); used += c
        chosen = sorted(chosen)
        LINES["msift1500"][q["qid"]] = chosen
        P["msift1500"][q["qid"]] = packet(None, [text[i] for i in chosen])
    R["checks"]["msift"] = {"ranked": len(rank), "of": len(jobs), "parsed": parsed, "closed_think": sum(v[2] for v in rank.values()),
                            "forced": sum(v[5] for v in rank.values()),
                            "prefilter_order_top10": sum(v[0][:10] == list(range(10)) for v in rank.values()),
                            "parsed_unforced": sum(bool(v[0]) and not v[5] for v in rank.values()),
                            "mean_gen_tokens": round(float(np.mean([v[4] for v in rank.values()]))) if rank else 0,
                            "rank_min_per_q": round((time.time() - t1) / 60 / max(1, len(rank)), 2),
                            "mean_prompt_tokens": round(float(np.mean(prompt_tok))) if prompt_tok else 0,
                            "tail_examples": [v[3] for v in list(rank.values())[:3]]}
    log("msift:", {k: v for k, v in R["checks"]["msift"].items() if k != "tail_examples"}); save()
    BE.to_jsonl(OUT / f"beam_{TAG}_msift_rank.jsonl",
                [{"qid": q, "ranking": v[0], "prompt_tokens": v[1], "closed_think": v[2], "gen_tokens": v[4], "forced": v[5],
                 "tail": v[3], "lines": LINES["msift1500"].get(q)} for q, v in rank.items()])
    ROWS = read_all(P, [q for q in qs if q["qid"] in P["msift1500"]], ["msift1500"], conc=48)
    by, Q = {c["hid"]: c for c in convs}, {q["qid"]: q for q in qs}
    for arm, rows in ROWS.items():
        for r in rows:
            r["evidence_share"] = evidence_in(by[r["hid"]], LINES[arm][r["qid"]], Q[r["qid"]])
    return ROWS


def drop_imported_cache():
    """v0.Cache imports every /kaggle/input/**/llm_cache.sqlite at start. Run A attaches run ua100's output, whose
    cache would answer the exact re-read from disk and make its noise floor zero by construction; no BEAM run should
    reuse calls silently, so the imported rows are deleted (and counted)."""
    n = v0.CACHE.db.execute("SELECT COUNT(*) FROM llm").fetchone()[0]
    if n:
        v0.CACHE.db.execute("DELETE FROM llm"); v0.CACHE.db.commit()
    R["checks"]["llm_cache_rows_dropped"] = n
    log("LLM cache rows dropped at start:", n)


def main():
    log("environment", v0.environment(), "config", CONFIG)
    drop_imported_cache()
    T.pip_install()
    convs, qs = load_data()
    if ROLE == "msift" and MS_ONLY0:    # Run M's pre-declared half: question index 0 of each type per conversation
        qs = [q for q in qs if q["qid"].endswith(":0")]
        log("msift: index-0 half,", len(qs), "questions")
    by = {c["hid"]: c for c in convs}
    global JUDGE_RESERVE_H
    if not SMOKE:                       # ~2.2 s per row per judge (runs A and B, measured) + ~5 min to load each judge
        n_rows = len(qs) * ((len(DAMA_ARMS) if ROLE in ("dama", "both", "dama_ua", "diag", "lines", "prompt", "msift") else 0) + (1 if ROLE in ("full", "both") else 0))
        JUDGE_RESERVE_H = round(0.2 + 2 * n_rows * 2.2 / 3600, 2)
    R["settings"]["judge_reserve_h"] = JUDGE_RESERVE_H
    ROWS = {}
    if ROLE == "diag":
        ROWS.update(run_diag(convs, qs))
    if ROLE == "lines":
        ROWS.update(run_lines(convs, qs))
    if ROLE == "prompt":
        ROWS.update(run_prompt(convs, qs))
    if ROLE == "msift":
        ROWS.update(run_msift(convs, qs))
    if ROLE in ("dama", "both", "dama_ua"):
        R["settings"]["selectors"] = check_selectors()   # fail now if a selector is missing or does not load
        lines = dama_lines(convs, qs)
        P = None
        if vllm_ready():
            t = time.time()
            srv = B3.Srv(READER, "0,1", PORT, max_len=V5.MAX_LEN, util=vllm_util(0.92), max_seqs=64)
            if srv.start():
                try:
                    S = summaries(convs)
                finally:
                    srv.stop()
                stage("summaries", t)
                write_summaries(S)
                P = dama_packets(convs, qs, lines, S)
                chosen = P.pop("_summaries")
                write_packets(qs, lines, S, chosen)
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



# ------------------------------------------------------------------------------------------------ J14: judge check
J14 = "Qwen/Qwen2.5-14B-Instruct-AWQ"
J_ARMS = ["ua1500_nosum", "rrf1500_nosum", "rag1500_nosum", "dense1500_nosum", "ce0_1500_nosum"]
L_ARMS = ["ua1500", "rrf1500", "rag1500", "dense1500", "ce0_1500"]


def saved(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return [json.loads(l) for l in open(hits[0])]


def boot(d):
    d = np.asarray(d, dtype=float)
    bt = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}]"


def main_rejudge():
    global JUDGES
    log("environment", v0.environment(), "config", CONFIG)
    drop_imported_cache()
    T.pip_install()
    R["settings"]["j14"] = J14
    LME = {a: saved(f"sealed_lme_dev_{a}.jsonl") for a in L_ARMS}
    BEAM = {a: saved(f"methods/beam_rehearsal_{a}.jsonl") for a in J_ARMS}
    for rs in LME.values():
        for r in rs:
            r["small_correct_mean"], r["small_qwen"], r["small_llama"] = r["correct_mean"], r.get("qwen_label"), r.get("llama_label")
    for rs in BEAM.values():
        for r in rs:
            r["small_score"] = r["score"]
    log("saved rows:", {a: len(v) for a, v in LME.items()}, {a: len(v) for a, v in BEAM.items()})
    if not vllm_ready():
        R["errors"]["vllm"] = "install failed"; save(); return
    t = time.time()                                      # LongMemEval first (one short call per row)
    srv = B3.Srv(J14, "0,1", PORT, max_len=8192, util=vllm_util(0.90), max_seqs=128)
    if not srv.start():
        R["errors"]["judge_lme"] = f"{J14} did not serve"; save(); return
    try:
        cli = B3.Cli(J14, PORT, conc=96)
        for a, rs in LME.items():
            Bm.judge(cli, rs)
            for r in rs:
                r["j14_label"] = bool(r["qwen_correct"])
            with open(OUT / f"j14_lme_dev_{a}.jsonl", "w") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
    finally:
        srv.stop(drop_weights=False)
    R["stages"]["judge_lme"] = round((time.time() - t) / 60, 1); save()
    convs, qs = load_data()
    want = {r["qid"] for r in BEAM["ua1500_nosum"]}
    qs = [q for q in qs if q["qid"] in want]
    if len(qs) != len(want):
        raise RuntimeError(f"BEAM questions {len(qs)} of {len(want)}")
    JUDGES = {"j14": J14}
    (OUT / "methods").mkdir(parents=True, exist_ok=True)
    judge_all(BEAM, qs)                                  # sets j14_score and score (= j14) per row, writes methods/beam_j14_*.jsonl
    report_j14(LME, BEAM)


def report_j14(LME, BEAM):
    out = [f"# J14 judge check ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}): Qwen2.5-14B-AWQ vs the two small judges", "",
           "## LongMemEval-S dev (218), accuracy %", "", "| arm | small mean | small qwen | small llama | j14 | ua minus arm, small | ua minus arm, j14 |", "|---|---|---|---|---|---|---|"]
    u = {r["qid"]: r for r in LME["ua1500"]}
    for a, rs in LME.items():
        m = lambda k: round(100 * float(np.mean([float(r[k]) for r in rs if r.get(k) is not None])), 1)
        ds = [u[r["qid"]]["small_correct_mean"] - r["small_correct_mean"] for r in rs]
        dj = [float(u[r["qid"]]["j14_label"]) - float(r["j14_label"]) for r in rs]
        out.append(f"| {a} | {m('small_correct_mean')} | {m('small_qwen')} | {m('small_llama')} | {m('j14_label')} | {boot(ds) if a != 'ua1500' else ''} | {boot(dj) if a != 'ua1500' else ''} |")
    allr = [r for rs in LME.values() for r in rs]
    agree = {k: round(100 * float(np.mean([bool(r[k]) == r["j14_label"] for r in allr if r.get(k) is not None])), 1) for k in ("small_qwen", "small_llama")}
    out += ["", f"- row agreement of j14 with each small judge (%): `{json.dumps(agree)}`; small judges with each other: "
            f"`{round(100 * float(np.mean([bool(r['small_qwen']) == bool(r['small_llama']) for r in allr])), 1)}`", "",
            "## BEAM-500K:0-9 dev (200), score x100", "", "| arm | small mean | j14 | ua minus arm, small | ua minus arm, j14 |", "|---|---|---|---|---|"]
    u = {r["qid"]: r for r in BEAM["ua1500_nosum"]}
    for a, rs in BEAM.items():
        ok = [r for r in rs if r.get("j14_score") is not None]
        ds = [u[r["qid"]]["small_score"] - r["small_score"] for r in ok]
        dj = [u[r["qid"]]["j14_score"] - r["j14_score"] for r in ok if u[r["qid"]].get("j14_score") is not None]
        out.append(f"| {a} | {100 * np.mean([r['small_score'] for r in ok]):.1f} | {100 * np.mean([r['j14_score'] for r in ok]):.1f} | "
                   f"{boot(ds) if a != 'ua1500_nosum' else ''} | {boot(dj) if a != 'ua1500_nosum' else ''} |")
    allb = [r for rs in BEAM.values() for r in rs if r.get("j14_score") is not None]
    corr = lambda k: round(float(np.corrcoef([r[k] for r in allb], [r["j14_score"] for r in allb])[0, 1]), 3)
    out += ["", f"- per-row Pearson r of j14 with: small mean `{corr('small_score')}`, jq `{corr('jq_score')}`, jl `{corr('jl_score')}`",
            f"- stages (min): `{json.dumps(R['stages'])}`", f"- errors: `{json.dumps(R['errors'], default=str)[:1500]}`"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_J14.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)
    save()


if __name__ == "__main__":
    if ROLE == "rejudge":
        try:
            main_rejudge()
        except Exception:
            import traceback
            R["errors"]["main"] = traceback.format_exc()[-3000:]
            log("ERROR", R["errors"]["main"]); save()
            raise
    else:
        main()

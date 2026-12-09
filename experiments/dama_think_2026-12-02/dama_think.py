"""DAMA sprint E1 (2026-12-02): reader thinking on, on `synth_ua`'s 1,500-token packets (dev only).

A copy of ../dama_e2e_2026-11-22/dama_e2e.py (e2e run 3's packets, reader, judges and dev items) with one new
reading arm. Both reading arms read the SAME packets:
  ua1500          Qwen3.5-9B, prompt P4, thinking off, temperature 0 (run 3's reader; the control)
  ua1500_think    Qwen3.5-9B, prompt P4, thinking on: raw /v1/completions on the chat-templated prompt
                  (enable_thinking=True), Qwen's thinking-mode sampling (0.6 / 0.95 / 20, fixed seed), at most
                  THINK_MAX thinking tokens; an open thinking is closed with </think> (counted `forced`), then the P4
                  notes + answer at the control's caps. Only the text after </think> is parsed and judged.
Items are read in one fixed shuffled order (seed 13), so a time cut is a random subset.
Rules: README.md next to this file (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_e2e.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_v6_2026-11-08/dama_v6.py")))
sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
import dama_v6 as V6             # dev_items (LoCoMo's 300 dev items); imports dama_test1 (T) and the chain
import dama_m0 as M              # pool_row, selector scoring jobs
T = V6.T
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np
from dama_model.metrics import pack

SMOKE = T.SMOKE
T.TAG = "think"
T.SET_NAME = "DEV"
v0.TIME_LIMIT_H = 1.0 if SMOKE else float(os.environ.get("DAMA_THINK_LIMIT_H", 5.0))
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.8
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
PROMPT = "P4"
BUDGET = int(os.environ.get("DAMA_THINK_BUDGET", 1500))   # packet tokens (k_think: 1,500; k_think3000: 3,000)
PK = f"ua{BUDGET}"                                    # the packet arm and the control reading arm
ARMS = [(PK, "synth_ua", BUDGET)]                     # the packet (line selection); both reading arms read it
RAG_ID = "Qwen/Qwen3-Embedding-0.6B"                  # unused here (no rag arm); kept for the copied helpers
READS = [(PK, PK, False), (PK + "_think", PK, True)]   # (reading arm, packet arm, thinking)
THINK_MAX = int(os.environ.get("DAMA_THINK_MAX", 2048))
THINK_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
THINK_CLOSE = "\n</think>\n\n"
THINK_CONC = 48
JUDGES = {"qwen": V5.JUDGE_ID, "llama": "unsloth/Llama-3.1-8B-Instruct"}
SCORERS = sorted({m for _, m, _ in ARMS} & {"synth", "synth_ua"})
if SMOKE:
    M.POOL_CAP = 2000             # CPU dry run only: the selector reads 2K tokens per question (Kaggle: 14K)


def selector_dir(name):
    """`name`/model from an attached kernel output (.../m0/<name>/model) or the dataset dama-selectors (<name>/model)."""
    local = os.environ.get(f"DAMA_E2E_SELECTOR_{name.upper()}")
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/model/selector.json", recursive=True), key=len)
    p = Path(local) / "selector.json" if local else (Path(hits[0]) if hits else None)
    if p is None or not p.exists():
        raise FileNotFoundError(f"the {name} selector is not attached")
    return p.parent


def check_selectors():
    from dama_model.selector import SelectorModel
    out = {}
    for name in SCORERS:
        m = SelectorModel.load(selector_dir(name), device="cpu")
        s = m.score("Where did I put the spare key?", ["(1 May 2023) user: I put the spare key under the blue flowerpot",
                                                       "(1 May 2023) assistant: Noted.", "(2 May 2023) user: we talked about pizza"])
        out[name] = {"dir": str(selector_dir(name)), "toy_scores": [round(float(x), 3) for x in s]}
        del m
    log("selectors:", out)
    return out


class ThinkCli(B3.Cli):
    """The reader with thinking on. Same call signature as B3.Cli: (message lists, max_new) -> (answers, prompt
    tokens, ms). Not cached (sampled). Per-call statistics go to self.stats, keyed by the user message.
    Call 1: the chat-templated prompt (enable_thinking=True), at most THINK_MAX tokens, stop at </think>.
    Call 2: prompt + thinking + </think>, at most max_new tokens (the P4 notes and answer); returned as the answer.
    Under the fake engine (CPU dry run) it falls back to the control client, so the rest of the run is tested."""
    def __init__(self, model, port, conc=THINK_CONC):
        super().__init__(model, port, conc=conc)
        self.stats, self.tok = {}, None
        if not B3.FAKE:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model)

    def _complete(self, prompt, max_new, stop=None):
        import urllib.error
        import urllib.request
        body = {"model": "m", "prompt": prompt, "max_tokens": max_new, "seed": v0.SEED, "skip_special_tokens": False,
                **THINK_SAMPLING}
        if stop:
            body["stop"] = stop
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        err = "no attempt"
        for attempt in range(3):
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=3600).read())
                c, u = j["choices"][0], j.get("usage", {})
                return c["text"], c.get("finish_reason"), int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    return None, f"http400: {e.read()[:200]!r}", 0, 0
                time.sleep(5 * (attempt + 1))
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(5 * (attempt + 1))
        return None, err, 0, 0

    def _one(self, conv, max_new):
        t = time.time()
        prompt = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        think, why, pt, gt = self._complete(prompt, THINK_MAX, stop=["</think>"])
        if think is None:
            return None, pt, 0.0, {"error": why}
        forced = why != "stop"
        body = think.split("<think>", 1)[-1]               # the template may open <think> in the prompt or not
        ans, why2, _, gt2 = self._complete(prompt + think + THINK_CLOSE, max_new)
        if ans is None:
            return None, pt, 0.0, {"error": why2}
        st = {"think_tokens": gt, "forced": forced, "answer_tokens": gt2, "answer_finish": why2,
              "think_chars": len(body), "ms": round((time.time() - t) * 1000, 1)}
        return Bm.clean(ans.replace("<|im_end|>", "")), pt, st["ms"], st

    def __call__(self, convs, max_new=40, tools=None, **kw):
        if B3.FAKE:
            outs, pts, ms = super().__call__(convs, max_new=max_new)
            for c in convs:
                self.stats[c[-1]["content"]] = {"think_tokens": 0, "forced": False, "answer_tokens": 0, "fake": True}
            return outs, pts, ms
        res = [None] * len(convs)
        with ThreadPoolExecutor(self.conc) as ex:
            for i, (o, pt, ms, st) in enumerate(ex.map(lambda c: self._one(c, max_new), convs)):
                self.stats[convs[i][-1]["content"]] = st
                if o is None:
                    self.failed += 1
                    res[i] = ("", pt, ms)
                else:
                    res[i] = (o, pt, ms)
        return [r[0] for r in res], [r[1] for r in res], [r[2] for r in res]


def read_think(items, P):
    """V5.read_arm for the thinking arm: same jobs, same time checks, ThinkCli instead of B3.Cli."""
    arm, packet = PK + "_think", PK
    jobs = [(arm, q, {"context": P[packet][q["qid"]], "read_ms": 0.0}) for q in items if q["qid"] in P[packet]]
    cli, rows, t = ThinkCli(V5.MODEL, V5.PORT), [], time.time()
    step = max(THINK_CONC * 2, 8)
    for k in range(0, len(jobs), step):
        if V5.time_left_h() <= 0:
            R["notes"].append(f"{arm}|{PROMPT} stopped at {len(rows)} of {len(jobs)}: time limit"); break
        rs, _ = Bm.read(cli, jobs[k:k + step], PROMPT, f"{B3.short(V5.MODEL)}|think_{arm}")
        rows += rs
        T.save_r()
    for r in rows:
        q = next(x for x in items if x["qid"] == r["qid"])
        st = cli.stats.get(Bm.messages(q, r["context"], PROMPT)[-1]["content"], {})
        r.update({"think_tokens": st.get("think_tokens"), "forced": st.get("forced"), "answer_tokens": st.get("answer_tokens"),
                  "think_error": st.get("error")})
    R["arms"][f"{arm}|{PROMPT}"] = {"n": len(rows), "of": len(jobs), "minutes": round((time.time() - t) / 60, 1),
                                    "failed_calls": cli.failed}
    return rows


def lines_only(q, ids):
    turns = {t["dia"]: t for t in V.reader_of(q)[1]}
    return "MEMORY LINES (exact words, by date):\n" + "\n".join(L.render(turns[d], True) for d in ids)


def build_lines(items):
    """Per item and arm: line ids (dia) in conversation order."""
    rows, a0 = [], {}
    for q in items:
        r, turns = V.reader_of(q)
        rows.append({"id": q["qid"], **M.pool_row(r, turns, q["question"], V.qvec_of(q), q["evidence"])})
        a0[q["qid"]] = Cm.ctx(q, neighbours=0)["dia"]
    M.M0.mkdir(parents=True, exist_ok=True)
    M.sel_file(rows, M.M0 / "e2e_pools.jsonl", False)
    t = time.time()
    rc = M.run_jobs([(f"score_{m}", M.train_args(f"score_{m}", None, M.M0 / "e2e_pools.jsonl", epochs=0, init=selector_dir(m)))
                     for m in SCORERS])
    for m in SCORERS:
        n = M.read_scores(f"score_{m}", rows, key=f"sel_{m}", plus=None)
        R["settings"].setdefault("selector", {})[m] = {"rc": rc.get(f"score_{m}"), "scored": n, "of": len(rows)}
        if n != len(rows):
            raise RuntimeError(f"selector {m} scored {n} of {len(rows)} items")
    R["settings"]["selector_minutes"] = round((time.time() - t) / 60, 1)
    (M.M0 / "e2e_pools.jsonl").unlink()
    if any(m == "ce0" for _, m, _ in ARMS):
        t = time.time()
        ce_scores(rows)
        R["settings"]["ce0_minutes"] = round((time.time() - t) / 60, 1)
    rag = {}
    for arm, m, b in ARMS:
        if m == "rag":
            t = time.time()
            try:
                rag[arm] = rag_lines(items, b)
            except Exception as e:                       # the run still reads the other arms
                STATE["errors"][f"rag_{arm}"] = f"{type(e).__name__}: {str(e)[:300]}"
            R["settings"]["rag_minutes"] = round((time.time() - t) / 60, 1)
    ARMS[:] = [x for x in ARMS if x[1] != "rag" or x[0] in rag]      # a failed RAG arm is dropped, not read
    Q, out = {q["qid"]: q for q in items}, {a: {} for a, _, _ in ARMS}
    for row in rows:
        q = Q[row["id"]]
        pos = {t["dia"]: k for k, t in enumerate(V.reader_of(q)[1])}
        for arm, m, b in ARMS:
            if m == "a0":
                ids = a0[row["id"]]
            elif m == "rag":
                ids = rag[arm][row["id"]]
            elif m == "rrf":
                ids = [row["dia"][i] for i in pack(row["rrf"], row["cost"], b)]
            else:
                s = row["dense"] if m == "dense" else row[f"sel_{m}"]   # sel_synth / sel_synth_ua / sel_ce0
                ids = [row["dia"][i] for i in pack(s, row["cost"], b)]
            out[arm][row["id"]] = sorted(ids, key=pos.get)
    return out


def rag_lines(items, budget):
    """Run 3 baseline, raw-history RAG (as 2610.24671): Qwen3-Embedding-0.6B cosine between the question (query prompt)
    and every turn of the whole history (no pool, no read cap), best lines packed to `budget` tokens."""
    import torch
    from sentence_transformers import SentenceTransformer
    cuda = torch.cuda.is_available()
    m = SentenceTransformer(RAG_ID, device="cuda" if cuda else "cpu")
    if cuda:
        m.half()
    m.max_seq_length = 512
    cache, out = {}, {}
    for q in items:
        r, turns = V.reader_of(q)
        if id(r) not in cache:
            if len(cache) > 32:
                cache.clear()
            cache[id(r)] = m.encode([M._ID.sub("", x) for x in r.texts], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        qv = m.encode([q["question"]], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True)[0]
        s = cache[id(r)] @ qv
        out[q["qid"]] = [turns[int(i)]["dia"] for i in pack(s, [int(r.ntok[i]) for i in range(len(turns))], budget)]
    R["settings"]["rag"] = {"model": RAG_ID, "items": len(out)}
    del m
    if cuda:
        torch.cuda.empty_cache()
    return out


def ce_scores(rows):
    """The untrained base reranker (the selector's starting point) on every pool line, pointwise (as BEAM run C)."""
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
        r["sel_ce0"] = full_scores(r["rrf"], r["cap"], 1 / (1 + np.exp(-np.asarray(out)))) if keep else np.asarray(r["rrf"], dtype=float)
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()


def evidence_all(q, ids):
    ev = set(q["evidence"])
    return (ev <= set(ids)) if ev else None


def judge_twice(ROWS):
    """Both judges with Bm.judge (it writes `qwen_correct`): each judge's label is kept under its own key, and
    `qwen_correct` ends as their mean > 0.5 rule's input (`correct_mean`)."""
    for jk, model in JUDGES.items():
        j = B3.Srv(model, "0,1", V5.PORT, max_len=8192, util=0.90, max_seqs=128)   # as BEAM's judges
        if not j.start():
            STATE["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            jc = B3.Cli(model, V5.PORT, conc=64)
            for k, rs in ROWS.items():
                Bm.judge(jc, rs)
                for r in rs:
                    r[f"{jk}_label"] = bool(r["qwen_correct"])
        finally:
            j.stop()
    for rs in ROWS.values():
        for r in rs:
            got = [r[f"{jk}_label"] for jk in JUDGES if f"{jk}_label" in r]
            r["correct_mean"] = float(np.mean(got)) if got else None


def paired(a, b, f, key="correct_mean", n_boot=10000):
    A = {r["qid"]: r[key] for r in a if f(r) and r.get(key) is not None}
    B = {r["qid"]: r[key] for r in b if f(r) and r.get(key) is not None}
    q = sorted(set(A) & set(B))
    if not q:
        return None
    d = np.array([B[k] - A[k] for k in q], dtype=float)
    boots = d[np.random.default_rng(0).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"n": len(q), "diff_pts": round(100 * d.mean(), 1), "ci95": [round(100 * np.percentile(boots, 2.5), 1),
            round(100 * np.percentile(boots, 97.5), 1)], "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


GROUPS = {"pooled": lambda r: True, "locomo_all": lambda r: r["bench"] == "locomo", "lme": lambda r: r["bench"] == "lme", "lme_abs": lambda r: r["bench"] == "lme" and r.get("abs"),
          "locomo_1_4": lambda r: r["bench"] == "locomo" and r["cat"] != 5, "locomo_adv": lambda r: r["bench"] == "locomo" and r["cat"] == 5}


def acc(rs, f, key="correct_mean"):
    v = [r[key] for r in rs if f(r) and r.get(key) is not None]
    return (round(100 * float(np.mean(v)), 1), len(v)) if v else (None, 0)


def think_stats(ROWS):
    """K2 cost and the evidence-present breakdown (README rules), for every reading arm."""
    out = ["", "## Cost and where points are lost (K2; reported, no gate)", "",
           "| arm | think tokens mean | p90 | forced closes | answer tokens mean | reader minutes | failed calls | unparsed | lost with all evidence | lost, evidence missing |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    R["think_stats"] = {}
    for k, rs in ROWS.items():
        tt = [r["think_tokens"] for r in rs if r.get("think_tokens") is not None]
        fz = [bool(r["forced"]) for r in rs if r.get("forced") is not None]
        at = [r["answer_tokens"] for r in rs if r.get("answer_tokens") is not None]
        lost = lambda f: round(sum(1 - r["correct_mean"] for r in rs if r.get("correct_mean") is not None and f(r)), 1)
        st = {"think_mean": round(float(np.mean(tt)), 1) if tt else None, "think_p90": float(np.percentile(tt, 90)) if tt else None,
              "forced_share": round(float(np.mean(fz)), 3) if fz else None, "answer_mean": round(float(np.mean(at)), 1) if at else None,
              "minutes": R["arms"].get(f"{k}|{PROMPT}", {}).get("minutes"), "failed": R["arms"].get(f"{k}|{PROMPT}", {}).get("failed_calls"),
              "unparsed": sum(not r["parsed"] for r in rs), "lost_with_evidence": lost(lambda r: r.get("evidence_all") is True),
              "lost_missing": lost(lambda r: r.get("evidence_all") is False)}
        R["think_stats"][k] = st
        out.append(f"| {k} | " + " | ".join(str(st[x]) for x in ("think_mean", "think_p90", "forced_share", "answer_mean", "minutes", "failed",
                                                                  "unparsed", "lost_with_evidence", "lost_missing")) + " |")
    return out


def write_report(ROWS):
    out = [f"# DAMA sprint E1, reader thinking ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"Reader {V5.MODEL}, prompt {PROMPT}; judges {list(JUDGES.values())}; correct = mean of the two judges' labels. "
           "Lines only. Accuracy % (n).", "",
           "| arm | " + " | ".join(GROUPS) + " | qwen lme | llama lme | qwen loco 1-4 | llama loco 1-4 | all evidence in packet | reader tokens |",
           "|---|" + "---|" * (len(GROUPS) + 6)]
    for k, rs in ROWS.items():
        ev = [r["evidence_all"] for r in rs if r.get("evidence_all") is not None]
        out.append(f"| {k} | " + " | ".join(f"{acc(rs, f)[0]} ({acc(rs, f)[1]})" for f in GROUPS.values()) + " | " +
                   " | ".join(str(acc(rs, GROUPS[g], f"{jk}_label")[0]) for g in ("lme", "locomo_1_4") for jk in JUDGES) +
                   f" | {100 * np.mean(ev):.1f}% | {np.mean([r['input_tokens'] for r in rs]):.0f} |")
    base = ROWS.get(PK)
    out += ["", f"## Paired differences against `{PK}` (other arm minus {PK}; 95% bootstrap)", "",
            "| arm | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    R["paired"] = {}
    for k, rs in ROWS.items():
        if base and rs is not base:
            p = {g: paired(base, rs, f) for g, f in GROUPS.items()}
            R["paired"][f"{k} - {PK}"] = p
            out.append(f"| {k} | " + " | ".join(f"{x['diff_pts']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}] ({x['n']})" if x else "-"
                                                  for x in p.values()) + " |")
    if base:
        out += ["", "## Pooled difference per judge (README: each judge reported)", "", "| arm | judge | pooled | lme | locomo_all |", "|---|---|---|---|---|"]
        for k, rs in ROWS.items():
            if rs is base:
                continue
            for jk in JUDGES:
                p = {g: paired(base, rs, GROUPS[g], key=f"{jk}_label") for g in ("pooled", "lme", "locomo_all")}
                R["paired"][f"{k} - {PK} | {jk}"] = p
                out.append(f"| {k} | {jk} | " + " | ".join(f"{x['diff_pts']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}] ({x['n']})" if x else "-" for x in p.values()) + " |")
    out += think_stats(ROWS)
    out += ["", f"- settings: `{json.dumps(R['settings'], default=str)[:2500]}`", f"- arms: `{json.dumps(R.get('arms', {}))}`",
            f"- notes: {R.get('notes')}", f"- errors: `{json.dumps(STATE['errors'], default=str)}`"]
    text = "\n".join(out) + "\n"
    (OUT / f"RESULTS_THINK_{PK}.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    R["settings"]["selectors"] = check_selectors()
    Cm.stage_setup()                                     # dev only
    if "v2c_setup" in STATE["errors"]:
        return write_report({})
    V.stage_select_prior()
    loco, _ = V6.dev_items()
    lme = [it for it in D["lme"] if it["split"] == "dev"]
    if SMOKE:
        lme = lme[:8]
    items = loco + lme
    random.Random(13).shuffle(items)                     # fixed order: a time cut reads a random subset
    if any(q["split"] != "dev" for q in items):
        raise ValueError("non-dev item")
    R["settings"]["items"] = {"locomo": len(loco), "lme": len(lme), "lme_abs": sum(bool(q.get("abs")) for q in lme)}
    lines = build_lines(items)
    R["settings"]["all_evidence_in_lines"] = {a: {b: round(float(np.mean([x for x in (evidence_all(q, lines[a][q["qid"]]) for q in items if q["bench"] == b) if x is not None])), 4)
                                                  for b in ("locomo", "lme")} for a, _, _ in ARMS}
    log("lines:", R["settings"]["all_evidence_in_lines"])
    P = {a: {q["qid"]: lines_only(q, lines[a][q["qid"]]) for q in items} for a, _, _ in ARMS}
    from dmbm.systems.base import ntok
    R["settings"]["packet_tokens"] = {a: round(float(np.mean([ntok(x) for x in v.values()]))) for a, v in P.items()}
    log("packets:", R["settings"]["packet_tokens"]); T.save_r()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect(); torch.cuda.empty_cache()
    ROWS, Q = {}, {q["qid"]: q for q in items}
    if Bm.install_vllm(B3.VLLM):
        srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=V5.MAX_LEN, util=0.92, max_seqs=64)
        if srv.start():
            try:
                for arm, packet, think in READS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm} skipped: time limit"); continue
                    rows = read_think(items, P) if think else V5.read_arm(arm, PROMPT, 48, items, P)
                    for r in rows:
                        r["evidence_all"] = evidence_all(Q[r["qid"]], lines[packet][r["qid"]])
                    if rows:
                        ROWS[arm] = rows
                        V.write_rows(f"think_{arm}", rows)
                    T.save_r()
            finally:
                srv.stop()
    else:
        STATE["errors"]["vllm"] = "install failed"
    if ROWS:
        judge_twice(ROWS)
        for arm, rs in ROWS.items():
            V.write_rows(f"think_{arm}", rs)
    T.save_r()
    write_report(ROWS)
    log(f"think done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

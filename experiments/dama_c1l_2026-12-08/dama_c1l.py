"""C1-L (2026-12-08): the causal evidence test on LoCoMo dev (and LongMemEval dev again), with the run-1-3 pipeline.
Arms ua1500, gold1500 (evidence lines first), drop1500 (evidence lines last). Rules: README.md next to this file.

Original docstring follows.
DAMA-M dev end to end (2026-11-22): `synth_ua`'s packets read by the reader on LongMemEval dev and LoCoMo dev.

Private Kaggle notebook (T4 x2). Dev only. `synth_ua` (M6, the default selector since run ua) was chosen by evidence
coverage; no reader has read its packets on LongMemEval or LoCoMo. Lines only (BEAM D2: summaries not shown to help;
LongMemEval's ~50 sessions per question would make summaries the run's main cost). Reader Qwen3.5-9B, prompt P4 (its
LongMemEval part is P1's), judges Qwen2.5-7B and Llama-3.1-8B (LoCoMo: rounds 1-3's rules; LongMemEval: the
benchmark's prompts); a question counts as correct by the mean of the two judges' labels.

Arms (reading order; every arm lines only, rendered and ordered by date as in M2's `sel1500`):
  ua1500      `synth_ua`, 1,500 tokens                    (the default packet)
  a0_3000     the GBM prior's A0 lines, 3,000 tokens      (the v5 / v6 product packet without its summaries)
  dense1500   dense cosine (bge-small), 1,500 tokens      (retrieval at the same budget)
  synth1500   the frozen M1 `synth`, 1,500 tokens         (M3's selector: is `synth_ua` better end to end?)
  ua500       `synth_ua`, 500 tokens                       (budget)
Rules: README.md next to this file (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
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
T.TAG = "e2e"
T.SET_NAME = "DEV"
v0.TIME_LIMIT_H = 1.0 if SMOKE else float(os.environ.get("DAMA_E2E_LIMIT_H", 4.0))
V5.JUDGE_RESERVE_H = 0.2 if SMOKE else 0.8
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
PROMPT = "P4"
ARMS = [("ua1500", "synth_ua", 1500), ("a0_3000", "a0", 3000), ("dense1500", "dense", 1500), ("synth1500", "synth", 1500),
        ("ua500", "synth_ua", 500), ("ce0_1500", "ce0", 1500),       # ce0: the untrained base reranker over the pool (run 2)
        ("rag1500", "rag", 1500), ("rrf1500", "rrf", 1500),
        ("gold1500", "gold", 1500), ("drop1500", "drop", 1500)]      # C1-L (2026-12-08): evidence lines forced in / out of DAMA's ranking           # run 3 baselines: raw-history RAG; the hybrid pool's rrf order
RAG_ID = os.environ.get("DAMA_E2E_RAG", "Qwen/Qwen3-Embedding-0.6B")
_want = [a for a in os.environ.get("DAMA_E2E_ARMS", "ua1500,gold1500,drop1500").split(",") if a]
ARMS = [x for x in ARMS if x[0] in _want]
if not ARMS or ARMS[0][0] != "ua1500":
    raise ValueError(f"DAMA_E2E_ARMS must start with the base arm ua1500: {_want}")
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
            elif m in ("gold", "drop"):                              # C1-L: DAMA's scores with every evidence line in the pool
                ev = set(Q[row["id"]]["evidence"])                     # set above (gold) or below (drop) all others
                s = np.array(row["sel_synth_ua"], dtype=float)
                hit = np.array([d in ev for d in row["dia"]], dtype=bool)
                if hit.any():
                    s[hit] = 2.0 if m == "gold" else -2.0
                ids = [row["dia"][i] for i in pack(s, row["cost"], b)]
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


GROUPS = {"lme": lambda r: r["bench"] == "lme", "lme_abs": lambda r: r["bench"] == "lme" and r.get("abs"),
          "locomo_1_4": lambda r: r["bench"] == "locomo" and r["cat"] != 5, "locomo_adv": lambda r: r["bench"] == "locomo" and r["cat"] == 5}


def acc(rs, f, key="correct_mean"):
    v = [r[key] for r in rs if f(r) and r.get(key) is not None]
    return (round(100 * float(np.mean(v)), 1), len(v)) if v else (None, 0)


def write_report(ROWS):
    out = [f"# DAMA-M dev end to end ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"Reader {V5.MODEL}, prompt {PROMPT}; judges {list(JUDGES.values())}; correct = mean of the two judges' labels. "
           "Lines only. Accuracy % (n).", "",
           "| arm | " + " | ".join(GROUPS) + " | qwen lme | llama lme | qwen loco 1-4 | llama loco 1-4 | all evidence in packet | reader tokens |",
           "|---|" + "---|" * (len(GROUPS) + 6)]
    for k, rs in ROWS.items():
        ev = [r["evidence_all"] for r in rs if r.get("evidence_all") is not None]
        out.append(f"| {k} | " + " | ".join(f"{acc(rs, f)[0]} ({acc(rs, f)[1]})" for f in GROUPS.values()) + " | " +
                   " | ".join(str(acc(rs, GROUPS[g], f"{jk}_label")[0]) for g in ("lme", "locomo_1_4") for jk in JUDGES) +
                   f" | {100 * np.mean(ev):.1f}% | {np.mean([r['input_tokens'] for r in rs]):.0f} |")
    base = ROWS.get("ua1500")
    out += ["", "## Paired differences against `ua1500` (other arm minus ua1500; 95% bootstrap)", "",
            "| arm | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    R["paired"] = {}
    for k, rs in ROWS.items():
        if base and rs is not base:
            p = {g: paired(base, rs, f) for g, f in GROUPS.items()}
            R["paired"][f"{k} - ua1500"] = p
            out.append(f"| {k} | " + " | ".join(f"{x['diff_pts']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}] ({x['n']})" if x else "-"
                                                  for x in p.values()) + " |")
    out += ["", f"- settings: `{json.dumps(R['settings'], default=str)[:2500]}`", f"- arms: `{json.dumps(R.get('arms', {}))}`",
            f"- notes: {R.get('notes')}", f"- errors: `{json.dumps(STATE['errors'], default=str)}`"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_E2E.md").write_text(text)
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
                for arm, _, _ in ARMS:
                    if V5.time_left_h() <= 0:
                        R["notes"].append(f"{arm} skipped: time limit"); continue
                    rows = V5.read_arm(arm, PROMPT, 48, items, P)
                    for r in rows:
                        r["evidence_all"] = evidence_all(Q[r["qid"]], lines[arm][r["qid"]])
                    if rows:
                        ROWS[arm] = rows
                        V.write_rows(f"e2e_{arm}", rows)
                    T.save_r()
            finally:
                srv.stop()
    else:
        STATE["errors"]["vllm"] = "install failed"
    if ROWS:
        judge_twice(ROWS)
        for arm, rs in ROWS.items():
            V.write_rows(f"e2e_{arm}", rs)
    T.save_r()
    write_report(ROWS)
    log(f"e2e done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

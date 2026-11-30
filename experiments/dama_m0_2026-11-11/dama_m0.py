"""DAMA-M probe M0 (2026-11-11): can a trained listwise selector shrink the packet? Dev only, no reader, no LLM.

Private Kaggle notebook (T4 x2). Code: code/dama_model/ (selector, trainer, metrics). Plan and reasons:
research_notes/Fable_5.2_researcher/02_model_plan.md; pass rule: README.md next to this file (written before the run).

What runs:
  1. v2c's dev setup (LoCoMo conversations 0-3, LongMemEval dev; test and holdout never loaded) and the union pool of
     every dev question (dense 256 + BM25 32 + entity 16), exactly as A0 builds it.
  2. Baseline scores for each pool line: dense cosine, the reciprocal-rank score, and the v2 GBM prior fitted
     out of fold (4 group folds, as in v2lib.oof_coverage).
  3. An off-the-shelf pointwise reranker on the same pools (the kind of rerank that failed before), as a reference.
  4. The selector, trained out of fold: each fold's questions are scored by a model trained on the other folds only.
     Two folds at a time, one per T4.
  5. All-evidence coverage of a packet packed by each score at 500 / 1,000 / 1,500 / 2,000 / 3,000 tokens.
  6. If time is left: one selector trained on all of dev, saved for later runs.
The selector reads at most POOL_CAP tokens of each pool (lines taken by reciprocal-rank score, then put in date
order); pool lines beyond the cap rank after every scored line.
"""
from __future__ import annotations
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m0.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T           # the proven import chain and pip installs; v2c setup (Cm), v2 (V), v2lib (L)
B3, V, v0, Cm, L = T.B3, T.V, T.v0, T.Cm, T.L
import numpy as np
from dama_agent.hybrid import HybridConfig
from dama_model.metrics import coverage_table

SMOKE = T.SMOKE
log, OUT, D, STATE = v0.log, v0.OUT, v0.D, v0.STATE
TIME_LIMIT_H = 0.5 if SMOKE else 3.2
BUDGETS = (500, 1000, 1500, 2000, 3000)
POOL_CAP = 14000                  # tokens of pool lines the selector reads per question (a long line counts as LINE_CAP)
LINE_CAP = 200
BASE = os.environ.get("DAMA_M0_BASE", "Alibaba-NLP/gte-reranker-modernbert-base")
WINDOW = int(os.environ.get("DAMA_M0_WINDOW", "2048"))
CE_ID = os.environ.get("DAMA_M0_CE", "Alibaba-NLP/gte-reranker-modernbert-base")     # "none" skips the pointwise reference
EPOCHS = 1.0 if SMOKE else 3.0
FOLD_MINUTES = 5 if SMOKE else 38
ARMS = ["dense", "rrf", "prior_oof", "ce_zero", "sel_oof", "sel_plus_prior"]
R = {"settings": {"base": BASE, "window": WINDOW, "pool_cap": POOL_CAP, "epochs": EPOCHS, "budgets": BUDGETS}, "coverage": {},
     "train": {}, "notes": []}
M0 = OUT / "m0"
T0 = time.time()
_ID = re.compile(r"^\[m:[^\]]*\]\s*")


def hours():
    return (time.time() - T0) / 3600


def save_r():
    (OUT / "results_m0.json").write_text(json.dumps(R, indent=1, default=str))


def pool_row(r, turns, question, qvec, evidence, pool_cap=None):
    """The union pool of one question as a selector row: lines in date order, their packet cost, gold labels, and
    `cap` (the lines the selector reads: best reciprocal-rank score first, up to `pool_cap` tokens)."""
    idx, feats, _ = r.pool(question, qvec, HybridConfig(**{**r.cfg.__dict__, "features": "v2"}))
    o = np.argsort(idx)                                      # date order: turns are stored in conversation order
    idx, feats = idx[o], feats[o]
    ev = set(evidence)
    dia = [turns[int(i)]["dia"] for i in idx]
    cost = [int(r.ntok[int(i)]) for i in idx]
    cap, used = np.zeros(len(idx), dtype=bool), 0
    for j in np.argsort(-feats[:, 2], kind="stable").tolist():
        c = min(cost[j], LINE_CAP)
        if used + c <= (pool_cap or POOL_CAP):
            cap[j] = True; used += c
    return {"question": question, "idx": [int(i) for i in idx], "dia": dia, "lines": [_ID.sub("", r.texts[int(i)]) for i in idx],
            "cost": cost, "labels": [int(d in ev) for d in dia], "missing": len(ev - set(dia)), "cap": cap, "feats": feats,
            "dense": feats[:, 0].astype(float), "rrf": feats[:, 2].astype(float)}


def build_rows(dq):
    rows = []
    for q in dq:
        r, turns = V.reader_of(q)
        rows.append({"id": q["qid"], "bench": q["bench"], "kind": q.get("cat") if q["bench"] == "locomo" else q.get("type"),
                     "fold": L.fold_of(q), "labelled": L.labelled(q), **pool_row(r, turns, q["question"], V.qvec_of(q), q["evidence"])})
    return rows


def prior_oof(rows, dq):
    by = {r["id"]: r for r in rows}
    lab = [q for q in dq if L.labelled(q)]
    for f in sorted({r["fold"] for r in rows}):
        train = [q for q in lab if L.fold_of(q) != f]
        if not train:
            R["notes"].append(f"fold {f}: no training questions for the prior; reciprocal-rank score used"); continue
        model = L.fit_prior(train, V.reader_of, V.qvec_of, "v2", "gbm")
        for r in rows:
            if r["fold"] == f:
                r["prior_oof"] = model.predict_proba(r["feats"])[:, 1].astype(float)
    for r in rows:
        r.setdefault("prior_oof", r["rrf"])


def ce_zero(rows):
    """An off-the-shelf pointwise reranker on every pool line (no training)."""
    if CE_ID == "none":
        return False
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CE_ID)
    from dama_model.selector import _config
    m = AutoModelForSequenceClassification.from_pretrained(CE_ID, config=_config(CE_ID)).to(dev).eval()
    if dev == "cuda":
        m.half()
    t = time.time()
    for r in rows:
        out = []
        for s in range(0, len(r["lines"]), 128):
            b = tok([r["question"]] * len(r["lines"][s:s + 128]), r["lines"][s:s + 128], truncation=True, max_length=256,
                    padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out += m(**b).logits.float().view(-1).cpu().tolist()
        r["ce_zero"] = out
    R["train"]["ce_zero_minutes"] = round((time.time() - t) / 60, 1)
    del m
    import gc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return True


def sel_file(rows, path, train):
    n = 0
    with open(path, "w") as f:
        for r in rows:
            keep = np.flatnonzero(r["cap"]).tolist()
            labels = [r["labels"][j] for j in keep]
            if train and not any(labels):
                continue                                     # nothing to learn from: no gold line among the lines read
            f.write(json.dumps({"id": r["id"], "question": r["question"], "lines": [r["lines"][j] for j in keep], "labels": labels}) + "\n")
            n += 1
    return n


def run_jobs(jobs):
    """jobs: [(name, argv)]. One process per GPU at a time (sequential on CPU). Returns {name: return code}.
    A job whose argv has --data_parallel runs alone and sees every GPU."""
    import torch
    gpus = list(range(torch.cuda.device_count())) or [None]
    if any("--data_parallel" in argv for _, argv in jobs):
        gpus = [None]
    env0 = {**os.environ, "PYTHONPATH": L.code_path() + os.pathsep + os.environ.get("PYTHONPATH", ""), "TOKENIZERS_PARALLELISM": "false"}
    running, done, queue = {}, {}, list(jobs)
    while queue or running:
        for g in gpus:
            if g not in running and queue:
                name, argv = queue.pop(0)
                env = dict(env0)
                if g is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(g)
                (M0 / name).mkdir(parents=True, exist_ok=True)
                p = subprocess.Popen([sys.executable, "-m", "dama_model.train"] + argv, env=env,
                                     stdout=open(M0 / name / "stdout.log", "w"), stderr=subprocess.STDOUT)
                running[g] = (name, p, time.time())
                log(f"started {name} on GPU {g}")
        time.sleep(5 if SMOKE else 20)
        for g, (name, p, t) in list(running.items()):
            if p.poll() is not None:
                done[name] = p.returncode
                tail = (M0 / name / "stdout.log").read_text(errors="replace")[-600:]
                log(f"{name} finished rc={p.returncode} in {(time.time() - t) / 60:.1f} min", "" if p.returncode == 0 else tail)
                del running[g]
    return done


def preflight(extra=()):
    """Train and score the real base model on a few made-up rows before the 15-minute setup, so a library mismatch
    fails in the first minutes (M0's first run lost its training jobs to one after the setup)."""
    M0.mkdir(parents=True, exist_ok=True)
    rows = [{"id": k, "question": f"Where did Ann put the key number {k}?",
             "lines": [f"(1 May 2023) Ann: filler line {i} about the garden" for i in range(30)] + [f"(2 May 2023) Ann: I put key {k} under the mat"],
             "labels": [0] * 30 + [1]} for k in range(8)]
    with open(M0 / "preflight.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    rc = run_jobs([("preflight", train_args("preflight", M0 / "preflight.jsonl", M0 / "preflight.jsonl", minutes=3, epochs=1, extra=extra))])
    ok = rc.get("preflight") == 0 and (M0 / "preflight" / "scores.jsonl").exists()
    R["train"]["preflight"] = {"ok": ok}
    (M0 / "preflight.jsonl").unlink()
    if not ok:
        raise RuntimeError("selector preflight failed: " + (M0 / "preflight" / "stdout.log").read_text(errors="replace")[-1500:])
    log("selector preflight ok")


def train_args(name, train, score=None, save=False, minutes=FOLD_MINUTES, epochs=None, init=None, extra=()):
    a = ["--out", str(M0 / name), "--base", BASE, "--window", str(WINDOW), "--epochs", str(EPOCHS if epochs is None else epochs),
         "--minutes", str(minutes), *extra]
    if train:
        a += ["--train", str(train)]
    if init:
        a += ["--init", str(init)]
    if score:
        a += ["--score", str(score)]
    if not save:
        a += ["--no_save"]
    return a


def read_scores(name, rows, key="sel_oof", plus="sel_plus_prior"):
    path = M0 / name / "scores.jsonl"
    if not path.exists():
        return 0
    by, n = {r["id"]: r for r in rows}, 0
    for l in open(path):
        s = json.loads(l)
        r = by[s["id"]]
        keep = np.flatnonzero(r["cap"])
        lo, hi = float(r["rrf"].min()), float(r["rrf"].max())
        full = -1.0 + (r["rrf"] - lo) / (hi - lo + 1e-9) * 1e-3          # lines beyond the cap: after every scored line
        full[keep] = np.asarray(s["scores"])
        r[key] = full
        if plus:
            r[plus] = np.where(r["cap"], full + 0.25 * r["prior_oof"], full)
        n += 1
    return n


def tables(rows, arms=None):
    arms = arms or ARMS
    groups = {"locomo_1_4": lambda r: r["bench"] == "locomo" and r["labelled"],
              "locomo_multi_hop": lambda r: r["bench"] == "locomo" and r["kind"] == 1,
              "locomo_temporal": lambda r: r["bench"] == "locomo" and r["kind"] == 2,
              "locomo_single_hop": lambda r: r["bench"] == "locomo" and r["kind"] == 4,
              "locomo_adversarial": lambda r: r["bench"] == "locomo" and r["kind"] == 5,
              "lme": lambda r: r["bench"] == "lme" and r["labelled"]}
    out = {}
    for g, f in groups.items():
        rs = [r for r in rows if f(r)]
        out[g] = {a: coverage_table([r for r in rs if a in r], a, BUDGETS) for a in arms if any(a in r for r in rs)}
    return out


def write_report(rows):
    R["coverage"] = tables(rows)
    cap_cov = {b: round(float(np.mean([r["missing"] == 0 and all(c for c, y in zip(r["cap"], r["labels"]) if y)
                                       for r in rows if r["bench"] == b and r["labelled"]])), 4)
               for b in sorted({r["bench"] for r in rows}) if any(r["bench"] == b and r["labelled"] for r in rows)}
    R["settings"]["all_evidence_within_selector_cap"] = cap_cov
    save_r()
    lines = [f"# DAMA-M probe M0: evidence coverage by packet budget ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
             "Dev only (LoCoMo conversations 0-3, LongMemEval dev). Share of questions whose packet holds every gold evidence "
             "line, when the pool is packed by each score. `prior_oof` = today's GBM ranker, `sel_oof` = the trained selector; "
             "both are out of fold. No reader was run.", "",
             f"Selector base `{BASE}`, window {WINDOW}, epochs {EPOCHS}. All evidence within the selector's {POOL_CAP}-token cap: `{json.dumps(cap_cov)}`.", ""]
    for g, tab in R["coverage"].items():
        if not tab:
            continue
        n = next(iter(tab.values())).get("n", 0)
        lines += [f"## {g} (n = {n})", "", "| score | " + " | ".join(str(b) for b in BUDGETS) + " | median tokens to cover | p90 |",
                  "|---|" + "---|" * (len(BUDGETS) + 2)]
        for a, t in tab.items():
            if t.get("n"):
                lines.append(f"| {a} | " + " | ".join(f"{100 * t[str(b)]:.1f}" for b in BUDGETS) + f" | {t['median_tokens_to_cover']} | {t['p90_tokens_to_cover']} |")
        lines.append("")
    lines += ["## Training", "", "```", json.dumps(R["train"], indent=1), "```", "", "Notes: " + ("; ".join(R["notes"]) or "none"),
              "", f"Errors: {STATE['errors'] or 'none'}"]
    (OUT / "RESULTS_M0.md").write_text("\n".join(lines))


def dump_rows(rows):
    with open(OUT / "m0_scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: (np.round(v.astype(float), 5).tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                                if k not in ("feats", "lines", "question")}) + "\n")


def main():
    log("environment", v0.environment())
    T.pip_install()
    preflight()
    Cm.stage_setup()                                     # dev only
    if "v2c_setup" in STATE["errors"]:
        save_r(); return
    dq = V.dev_questions()
    if any(q["split"] != "dev" for q in dq):
        raise ValueError("non-dev question")
    rows = build_rows(dq)
    R["settings"]["questions"] = {b: sum(r["bench"] == b for r in rows) for b in sorted({r["bench"] for r in rows})}
    R["settings"]["pool"] = {"mean_lines": round(float(np.mean([len(r["idx"]) for r in rows])), 1),
                             "mean_lines_read_by_selector": round(float(np.mean([int(r["cap"].sum()) for r in rows])), 1),
                             "mean_gold_lines": round(float(np.mean([sum(r["labels"]) for r in rows if r["labelled"]])), 2)}
    log("rows:", R["settings"]["questions"], R["settings"]["pool"])
    prior_oof(rows, dq)
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ce_zero(rows)
    except Exception as e:
        R["notes"].append(f"pointwise reference failed: {type(e).__name__}: {str(e)[:200]}")
    write_report(rows)
    folds, jobs = sorted({r["fold"] for r in rows}), []
    for f in folds:
        n_tr = sel_file([r for r in rows if r["fold"] != f], M0 / f"train{f}.jsonl", True)
        n_he = sel_file([r for r in rows if r["fold"] == f], M0 / f"held{f}.jsonl", False)
        R["train"][f"fold{f}"] = {"train_questions": n_tr, "held_questions": n_he}
        if n_tr and n_he:
            jobs.append((f"fold{f}", train_args(f"fold{f}", M0 / f"train{f}.jsonl", M0 / f"held{f}.jsonl")))
    rc = run_jobs(jobs)
    for name in rc:
        R["train"][name]["rc"] = rc[name]
        info = M0 / name / "train_info.json"
        if info.exists():
            R["train"][name].update(json.loads(info.read_text()))
        R["train"][name]["scored"] = read_scores(name, rows)
    write_report(rows)
    dump_rows(rows)
    log("coverage:", json.dumps({g: {a: t.get("1500") for a, t in tab.items()} for g, tab in R["coverage"].items()}))
    left = TIME_LIMIT_H - hours()
    if left > (0.05 if SMOKE else 0.75):
        sel_file(rows, M0 / "train_all.jsonl", True)
        rc = run_jobs([("all", train_args("all", M0 / "train_all.jsonl", save=True, minutes=min(FOLD_MINUTES + 10, (left - 0.15) * 60)))])
        R["train"]["all"] = {"rc": rc.get("all")}
        info = M0 / "all" / "train_info.json"
        if info.exists():
            R["train"]["all"].update(json.loads(info.read_text()))
    else:
        R["notes"].append("all-dev model skipped: time limit")
    for p in M0.glob("*.jsonl"):
        p.unlink()                                       # training files repeat the benchmark text; keep them out of the output
    write_report(rows)
    log(f"m0 done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

"""DAMA-M training run M8 (prepared 2026-11-22): `synth_ua` + questions whose answer is absent (abstention).

Private Kaggle notebook (T4 x2). Dev only. Rules: README.md next to this file (written before the run).

Why: the selector's scores cannot tell an unanswerable question from an answerable one (window-head AUROC 0.39-0.55
on BEAM-100K, BEAM-500K, LoCoMo adversarial; M7: 0.55). Training never showed it a question whose answer is absent:
dama_m0.sel_file drops every training question without a gold line among the lines read.

What changes against M7's recipe (clean labels, LR schedule fit to the time budget), nothing else:
  + NEG_SHARE of the training questions get one negative each (dama_data.negatives): half `evidence_removed` (its own
    pool minus the evidence lines and every line identical to one, read cap re-applied), half `cross_history` (the
    question against another history's pool). Every label 0; every window of a negative is trained on
    (train.py keeps them; empty windows of answerable questions are still kept with probability 0.25).
Arms: synth_ua (frozen, re-scored), synth_ua3 (this run). Dev measures:
  - coverage (M0's table), paired synth_ua3 - synth_ua (M5.paired_cover);
  - abstention on real data: every labelled dev question twice, with its pool and with its evidence removed (same
    construction as training, on LoCoMo / LongMemEval dev, never trained on); AUROC of win_max and of the top line
    score, original (answerable) vs evidence-removed;
  - AUROC on LongMemEval `_abs` and LoCoMo adversarial (as M7).
Inputs (as M7 on s41r4j): dama-code, dama-selectors (synth_ua), dama-m7-inputs (M1 + M6 generations).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m8_train.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m7_2026-11-16/dama_m7_train.py")))
import dama_m7_train as M7       # ua_rows_clean, win_scores, auroc, abstention_auroc, synth_ua_model; imports M6T's chain
M, M1T, M5, T, L, v0, D, STATE, R, Cm, V = M7.M, M7.M1T, M7.M5, M7.T, M7.L, M7.v0, M7.D, M7.STATE, M7.R, M7.Cm, M7.V
import numpy as np
from dama_data import negatives as NG

SMOKE = T.SMOKE
log, OUT, DIR = v0.log, v0.OUT, M.M0
TIME_LIMIT_H = float(os.environ.get("DAMA_M8_SMOKE_LIMIT_H", 0.6)) if SMOKE else float(os.environ.get("DAMA_M8_LIMIT_H", "6.0"))
UA_MINUTES = 3 if SMOKE else float(os.environ.get("DAMA_M8_MINUTES", "220"))   # M7's 190 + ~15% more windows
NEG_SHARE = float(os.environ.get("DAMA_M8_NEG_SHARE", "0.15"))
READ_CAP = int(os.environ.get("DAMA_M8_READ_CAP", "14000"))   # set from run C's rule E1 before the launch
M.POOL_CAP = READ_CAP
NEW = "synth_ua3"
DRY_NO_TRAIN = bool(os.environ.get("DAMA_M8_DRY_NO_TRAIN"))   # ssa only: CPU training needs ~3 GB (constraints doc)
T0 = time.time()
R["settings"].update({"run": "m8", "ua_minutes": UA_MINUTES, "fit_schedule": True, "labels": "expand_evidence(min_chars=40)",
                      "drop": "temporal questions with date_ambiguous evidence", "neg_share": NEG_SHARE, "read_cap": READ_CAP})


def hours():
    return (time.time() - T0) / 3600


def absent_dias(row):
    """The evidence lines of a pool row and every pool line with identical text (copies the labels may miss)."""
    gold = {row["lines"][j] for j, y in enumerate(row["labels"]) if y}
    return [d for d, x in zip(row["dia"], row["lines"]) if x in gold]


def train_negatives(train):
    rows = [r for r in train if any(r["labels"])]
    expanded = {r["id"]: absent_dias(r) for r in rows}
    neg = NG.sample_negatives(rows, expanded, share=NEG_SHARE, seed=13)   # history = id before the first ":" (cc00029:e12:q0)
    R["train"]["negatives"] = {"questions": len(neg), "kinds": dict(Counter(n["neg_kind"] for n in neg)),
                               "mean_lines": round(float(np.mean([len(n["lines"]) for n in neg])), 1) if neg else 0,
                               "of_rows": len(rows)}
    log("negatives:", R["train"]["negatives"])
    return neg


def dev_pairs(rows):
    """Each labelled dev row with evidence in its read lines -> its evidence-removed twin (scored, never trained)."""
    out = []
    for r in rows:
        if not r.get("labelled") or not any(r["labels"][j] for j in np.flatnonzero(r["cap"])):
            continue
        n = NG.evidence_removed(r, absent_dias(r))
        if n:
            out.append({**n, "bench": r["bench"], "of": r["id"]})
    return out


def write_rows(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "question": r["question"], "lines": r["lines"], "labels": r["labels"],
                                **({"neg_kind": r["neg_kind"]} if r.get("neg_kind") else {})}) + "\n")


def rows_for_pairs(rows, pairs):
    """The original side of each pair, in train.py's row format (only the lines the selector reads)."""
    by, out = {r["id"]: r for r in rows}, []
    for p in pairs:
        r = by[p["of"]]
        keep = np.flatnonzero(r["cap"]).tolist()
        out.append({"id": r["id"], "question": r["question"], "lines": [r["lines"][j] for j in keep], "labels": [r["labels"][j] for j in keep]})
    return out


def pair_scores(name, pairs, rows):
    """AUROC original vs evidence-removed, per benchmark, for win_max and the top line score."""
    p = DIR / name / "scores.jsonl"
    if not p.exists():
        return None
    s = {x["id"]: x for x in map(json.loads, open(p))}
    by = {r["id"]: r for r in rows}
    out = {}
    for bench in ("locomo", "lme"):
        ps = [q for q in pairs if q["bench"] == bench and q["id"] in s and q["of"] in s]
        for key, f in (("win_max", lambda x: x.get("win_max")), ("max", lambda x: max(x["scores"]) if x["scores"] else 0.0)):
            out[f"{bench} {key} (n={len(ps)})"] = M7.auroc([f(s[q["of"]]) for q in ps], [f(s[q["id"]]) for q in ps])
    return out


def report(rows):
    R["coverage"] = M.tables(rows, ["prior_oof", "synth_ua", NEW])
    for g, f in M5.GROUPS.items():
        for budget in (500, 1000, 1500):
            R["paired"][f"{NEW} vs synth_ua | {g} | {budget}"] = M5.paired_cover(rows, "synth_ua", NEW, budget, f)
    R["abstention_auroc"] = M7.abstention_auroc(rows, ("synth_ua", NEW))
    M.save_r()
    out = [f"# DAMA-M run M8: synth_ua + evidence-absent questions ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"Dev only. Read cap {READ_CAP} tokens. Coverage: share of questions whose packet holds every gold evidence line.", ""]
    for g, tab in R["coverage"].items():
        if not tab:
            continue
        n = next(iter(tab.values())).get("n", 0)
        out += [f"## {g} (n = {n})", "", "| score | " + " | ".join(str(b) for b in M.BUDGETS) + " |", "|---|" + "---|" * len(M.BUDGETS)]
        out += [f"| {a} | " + " | ".join(f"{100 * t[str(b)]:.1f}" for b in M.BUDGETS) + " |" for a, t in tab.items() if t.get("n")]
        out.append("")
    out += ["## Paired coverage, synth_ua3 - synth_ua (95% bootstrap)", "", "| comparison | difference | n | wins/losses |", "|---|---|---|---|"]
    out += [f"| {k} | {p['diff_pts']:+.1f} [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}] | {p['n']} | {p['wins']}/{p['losses']} |"
            for k, p in R["paired"].items() if p]
    out += ["", "## Abstention: dev questions with vs without their evidence (AUROC, with evidence scores higher)", "",
            "```", json.dumps(R.get("pair_auroc"), indent=1), "```", "",
            "## Abstention: LongMemEval `_abs`, LoCoMo adversarial (AUROC)", "", "```", json.dumps(R["abstention_auroc"], indent=1), "```",
            "", "## Training", "", "```", json.dumps(R["train"], indent=1), "```", "", "Notes: " + ("; ".join(R["notes"]) or "none"), "",
            f"Errors: {STATE['errors'] or 'none'}", f"Hours: {hours():.2f}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_M8.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1T.find("qa.jsonl"); M7.M6T.find6("qa.jsonl")       # fail now if an input is not attached
    sdir = M7.synth_ua_model()
    if not DRY_NO_TRAIN:
        M.preflight(extra=("--data_parallel",))
    Cm.stage_setup()
    if "v2c_setup" in STATE["errors"]:
        M.save_r(); return
    DIR.mkdir(parents=True, exist_ok=True)
    dq = V.dev_questions()
    if any(q["split"] != "dev" for q in dq):
        raise ValueError("non-dev question")
    rows = M.build_rows(dq)
    M.prior_oof(rows, dq)
    train = M1T.synth_rows() + M7.ua_rows_clean()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    neg = train_negatives(train)
    n_tr = M.sel_file(train, DIR / "train_m8.jsonl", True)
    write_rows(DIR / "train_m8.jsonl", neg)
    R["train"]["train_questions"] = {"answerable": n_tr, "negative": len(neg), "by_source": dict(Counter(r["bench"] for r in train))}
    del train, neg; gc.collect()
    pairs = dev_pairs(rows)
    R["settings"]["dev_pairs"] = dict(Counter(p["bench"] for p in pairs))
    M.sel_file(rows, DIR / "dev_all.jsonl", False)
    write_rows(DIR / "dev_pairs.jsonl", rows_for_pairs(rows, pairs) + pairs)   # own file: read_scores knows dev ids only
    rc = M.run_jobs([("synth_ua", M.train_args("synth_ua", None, DIR / "dev_all.jsonl", epochs=0, init=sdir)),
                     ("synth_ua_pairs", M.train_args("synth_ua_pairs", None, DIR / "dev_pairs.jsonl", epochs=0, init=sdir))])
    R["train"]["synth_ua"] = {"rc": rc.get("synth_ua"), "rc_pairs": rc.get("synth_ua_pairs"), **M5.info("synth_ua")}
    R["pair_auroc"] = {"synth_ua": pair_scores("synth_ua_pairs", pairs, rows)}
    R["train"]["synth_ua"]["scored"] = M.read_scores("synth_ua", rows, key="synth_ua", plus=None)
    M7.win_scores("synth_ua", rows)
    report(rows)
    left = TIME_LIMIT_H - hours()
    if left > 1.0:
        minutes = min(UA_MINUTES, (left - 0.5) * 60)
        args = (M.train_args(NEW, None, DIR / "dev_all.jsonl", save=True, epochs=0, init=sdir) if DRY_NO_TRAIN else   # dry run: no training
                M.train_args(NEW, DIR / "train_m8.jsonl", DIR / "dev_all.jsonl", save=True, minutes=minutes,
                             epochs=1.0, extra=("--data_parallel", "--neg_keep", "0.25", "--fit_schedule")))
        rc = M.run_jobs([(NEW, args)])
        R["train"][NEW] = {"rc": rc.get(NEW), "minute_cap": round(minutes, 1), **M5.info(NEW)}
        if (DIR / NEW / "model" / "selector.json").exists():
            rc = M.run_jobs([(f"{NEW}_pairs", M.train_args(f"{NEW}_pairs", None, DIR / "dev_pairs.jsonl", epochs=0, init=DIR / NEW / "model"))])
            R["train"][NEW]["rc_pairs"] = rc.get(f"{NEW}_pairs")
            R["pair_auroc"][NEW] = pair_scores(f"{NEW}_pairs", pairs, rows)
        R["train"][NEW]["scored"] = M.read_scores(NEW, rows, key=NEW, plus=None)
        M7.win_scores(NEW, rows)
    else:
        R["notes"].append(f"{NEW} skipped: {left:.2f} h left")
    M.dump_rows(rows)
    for p in DIR.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"m8 train done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

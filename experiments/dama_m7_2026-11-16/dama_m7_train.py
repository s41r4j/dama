"""DAMA-M training run M7 (prepared 2026-11-16): `synth_ua` retrained with clean user-assistant labels.

Private Kaggle notebook (T4 x2). Dev only. Launched only if BEAM run A's rule D3 finds retrieval headroom (README.md
next to this file, written before the run). Inputs (kernel_sources): M1's generation run, M6's generation run, M6's
training run (the frozen `synth_ua`).

What changes against M6 (audit 2026-11-16), nothing else:
  1. labels: an evidence line's identical copies elsewhere in the history are positives too (teacher.expand_evidence;
     16.2% of M6's questions had an unlabelled copy). `missing` still counts the original evidence only.
  2. temporal questions whose evidence has a copy on another date are dropped (teacher.date_ambiguous; 185 in M6).
  3. the learning-rate schedule fits the time budget (train.py --fit_schedule; M6 stopped at 7,887 of 8,163 steps).
Arms: prior_oof (GBM, out of fold), synth_ua (frozen, re-scored), synth_ua2 (this run). Scores and the window-head
probability (`win_max`) are kept per dev question, for the abstention check on LongMemEval `_abs` / LoCoMo adversarial.
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m7_train.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m6_2026-11-14/dama_m6_train.py")))
import dama_m6_train as M6T      # ua_rows' inputs (find6), M1 rows, M5 helpers, settings cleanup
M, M1T, M5, T, L, v0, D, STATE, R, Cm, V = M6T.M, M6T.M1T, M6T.M5, M6T.T, M6T.L, M6T.v0, M6T.D, M6T.STATE, M6T.R, M6T.Cm, M6T.V
import numpy as np
from dama_data import teacher as TE

SMOKE = T.SMOKE
log, OUT, DIR = v0.log, v0.OUT, M.M0
TIME_LIMIT_H = 0.6 if SMOKE else float(os.environ.get("DAMA_M7_LIMIT_H", "5.5"))
UA_MINUTES = 3 if SMOKE else 190     # M6's pace (7,887 steps in 170 min) needs ~180 min for the whole pass
ARMS = ["prior_oof", "synth_ua", "synth_ua2"]
T0 = time.time()
R["settings"].update({"run": "m7", "ua_minutes": UA_MINUTES, "fit_schedule": True, "labels": "expand_evidence(min_chars=40)",
                      "drop": "temporal questions with date_ambiguous evidence"})


def hours():
    return (time.time() - T0) / 3600


def synth_ua_model():
    local = os.environ.get("DAMA_M7_SYNTH_UA")
    # M6's kernel output (m0/synth_ua/model) or the dama-selectors dataset (synth_ua/model), same files
    hits = [str(Path(local) / "selector.json")] if local else sorted(
        glob.glob("/kaggle/input/**/m0/synth_ua/model/selector.json", recursive=True)
        or glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)
    if not hits or not Path(hits[0]).exists():
        raise FileNotFoundError("synth_ua is not attached (anonymousus3r/dama-m6-train or s41r4j/dama-selectors)")
    return Path(hits[0]).parent


def ua_rows_clean():
    """M6T.ua_rows with expanded labels and ambiguous temporal questions dropped."""
    hist = {h["hid"]: h for h in map(json.loads, open(M6T.find6("histories.jsonl")))}
    qa = [json.loads(l) for l in open(M6T.find6("qa.jsonl"))]
    kept, dropped, expanded = [], 0, 0
    for x in qa:
        h = hist[x["hid"]]
        if x["kind"] == "temporal" and TE.date_ambiguous(h, x["evidence"]):
            dropped += 1; continue
        ev = TE.expand_evidence(h, x["evidence"])
        expanded += len(ev) > len(x["evidence"])
        kept.append({**x, "evidence_orig": x["evidence"], "evidence": ev})
    by = {}
    for x in kept:
        by.setdefault(x["hid"], []).append(x)
    rows, t = [], time.time()
    for hid, qs in by.items():
        turns = hist[hid]["turns"]
        vec = D["bge"].encode(L.key_texts(turns), batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
        r = L.build_reader(turns, vec, D["encode_query"])
        qv = D["encode_query"]([x["question"] for x in qs])
        for x, v in zip(qs, qv):
            row = M.pool_row(r, turns, x["question"], v, x["evidence"])
            row["missing"] = len(set(x["evidence_orig"]) - set(row["dia"]))       # pool statistics: original evidence
            rows.append({"id": x["qid"], "bench": "synth_ua", "kind": x["kind"], "fold": -1, "labelled": True, **row})
    R["ua"] = {"questions_in": len(qa), "dropped_ambiguous_temporal": dropped, "with_expanded_labels": expanded,
               "questions": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
               "all_evidence_in_pool": round(float(np.mean([r["missing"] == 0 for r in rows])), 4) if rows else 0,
               "minutes": round((time.time() - t) / 60, 1)}
    log("user-assistant rows (clean labels):", R["ua"])
    return rows


def win_scores(name, rows):
    p = DIR / name / "scores.jsonl"
    w = {s["id"]: s.get("win_max") for s in map(json.loads, open(p))} if p.exists() else {}
    for r in rows:
        r[f"{name}_win"] = w.get(r["id"])


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    return round(float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()), 3)


def abstention_auroc(rows, names):
    """Per selector, AUROC (answerable scores higher) of its window-head probability and of its top line score:
    LongMemEval `_abs` vs the other LongMemEval rows, LoCoMo adversarial (kind 5) vs the other LoCoMo rows."""
    out = {}
    for name in names:
        for key in ("win_max", "max"):
            val = (lambda r: r.get(f"{name}_win")) if key == "win_max" else (lambda r: float(np.max(r[name])) if name in r else None)
            lme = [r for r in rows if r["bench"] == "lme" and val(r) is not None]
            loco = [r for r in rows if r["bench"] == "locomo" and val(r) is not None]
            n_abs = sum(r["id"].endswith("_abs") for r in lme)
            out[f"{name} {key}"] = {
                f"lme_abs (n={n_abs})": auroc([val(r) for r in lme if not r["id"].endswith("_abs")], [val(r) for r in lme if r["id"].endswith("_abs")]),
                "locomo_adversarial": auroc([val(r) for r in loco if r["kind"] != 5], [val(r) for r in loco if r["kind"] == 5])}
    return out


def report(rows):
    R["coverage"] = M.tables(rows, ARMS)
    for a, b in (("synth_ua", "synth_ua2"), ("prior_oof", "synth_ua2")):
        for g, f in M5.GROUPS.items():
            for budget in (500, 1000, 1500):
                R["paired"][f"{b} vs {a} | {g} | {budget}"] = M5.paired_cover(rows, a, b, budget, f)
    R["abstention_auroc"] = abstention_auroc(rows, ("synth_ua", "synth_ua2"))
    M.save_r()
    out = [f"# DAMA-M run M7: synth_ua retrained with clean labels ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           "Dev only. Share of questions whose packet holds every gold evidence line, by packet budget in tokens.", "",
           "Training data: `" + json.dumps({"cc": {k: v for k, v in R.get("synth", {}).items() if k != "rrf_coverage"}, "ua": R.get("ua")}) + "`", ""]
    for g, tab in R["coverage"].items():
        if not tab:
            continue
        n = next(iter(tab.values())).get("n", 0)
        out += [f"## {g} (n = {n})", "", "| score | " + " | ".join(str(b) for b in M.BUDGETS) + " | median tokens to cover | p90 |",
                "|---|" + "---|" * (len(M.BUDGETS) + 2)]
        for a, t in tab.items():
            if t.get("n"):
                out.append(f"| {a} | " + " | ".join(f"{100 * t[str(b)]:.1f}" for b in M.BUDGETS) + f" | {t['median_tokens_to_cover']} | {t['p90_tokens_to_cover']} |")
        out.append("")
    out += ["## Paired coverage differences (95% bootstrap interval)", "", "| comparison | difference | n | wins/losses |", "|---|---|---|---|"]
    for k, p in R["paired"].items():
        if p:
            out.append(f"| {k} | {p['diff_pts']:+.1f} [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}] | {p['n']} | {p['wins']}/{p['losses']} |")
    out += ["", "## Abstention signal (AUROC, answerable scores higher)", "", "```", json.dumps(R["abstention_auroc"], indent=1), "```",
            "", "## Training", "", "```", json.dumps(R["train"], indent=1), "```", "", "Notes: " + ("; ".join(R["notes"]) or "none"), "",
            f"Errors: {STATE['errors'] or 'none'}", f"Hours: {hours():.2f}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_M7.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1T.find("qa.jsonl"); M6T.find6("qa.jsonl")          # fail now if an input is not attached
    sdir = synth_ua_model()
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
    train = M1T.synth_rows() + ua_rows_clean()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_tr = M.sel_file(train, DIR / "train_cc_ua_clean.jsonl", True)
    R["train"]["train_questions"] = {"all": n_tr, "by_source": dict(Counter(r["bench"] for r in train))}
    del train; gc.collect()
    M.sel_file(rows, DIR / "dev_all.jsonl", False)
    rc = M.run_jobs([("synth_ua", M.train_args("synth_ua", None, DIR / "dev_all.jsonl", epochs=0, init=sdir))])
    R["train"]["synth_ua"] = {"rc": rc.get("synth_ua"), **M5.info("synth_ua"), "scored": M.read_scores("synth_ua", rows, key="synth_ua", plus=None)}
    win_scores("synth_ua", rows)
    report(rows)
    left = TIME_LIMIT_H - hours()
    if left > 1.0:
        minutes = min(UA_MINUTES, (left - 0.5) * 60)
        rc = M.run_jobs([("synth_ua2", M.train_args("synth_ua2", DIR / "train_cc_ua_clean.jsonl", DIR / "dev_all.jsonl", save=True, minutes=minutes,
                                                     epochs=1.0, extra=("--data_parallel", "--neg_keep", "0.25", "--fit_schedule")))])
        R["train"]["synth_ua2"] = {"rc": rc.get("synth_ua2"), "minute_cap": round(minutes, 1), **M5.info("synth_ua2"),
                                   "scored": M.read_scores("synth_ua2", rows, key="synth_ua2", plus=None)}
        win_scores("synth_ua2", rows)
    else:
        R["notes"].append(f"synth_ua2 skipped: {left:.2f} h left")
    M.dump_rows(rows)
    for p in DIR.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"m7 train done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

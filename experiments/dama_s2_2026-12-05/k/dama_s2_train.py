"""S2 (2026-12-05): synth_ua retrained with training seed 14, otherwise identical to ../dama_m6_2026-11-14/dama_m6_train.py
(same generated data, same code dataset, same kernel sources). Rules: README.md next to this file.

Original docstring: DAMA-M training run M6 (2026-11-14): the selector trained on generated two-person AND user-assistant data.

Private Kaggle notebook (T4 x2). Dev only: no test row and no BEAM row is read. Inputs (kernel_sources): M1's
generation run (Conversation Chronicles histories and questions), M6's generation run (WildChat histories and
questions) and M1's training run (the frozen `synth`).

Arms, in this order (the time limit is checked before each):
  1. synth      the frozen M1 selector, re-scored on this run's dev rows (no training)
  2. synth_ua   M1's exact recipe (base model, loss, one pass, --data_parallel --neg_keep 0.25, seed 13) on the
                union of M1's generated questions and M6's
Rules: README.md next to this file (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m6_train.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
sys.path.insert(0, str(_dir("dama_m1_2026-11-11/dama_m1_train.py")))
sys.path.insert(0, str(_dir("dama_m5_2026-11-14/dama_m5.py")))
import dama_m1_train as M1T      # synth_rows (M1's generated data), find
import dama_m5 as M5             # paired_cover, synth_model, info
M, T, V, v0, Cm, L = M1T.M, M1T.T, M1T.V, M1T.v0, M1T.Cm, M1T.L
import numpy as np

SMOKE = T.SMOKE
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, M.R
TIME_LIMIT_H = 0.6 if SMOKE else float(os.environ.get("DAMA_M6_LIMIT_H", "5.5"))
UA_MINUTES = 3 if SMOKE else 170
ARMS = ["prior_oof", "synth", "synth_ua"]
DIR = M.M0
T0 = time.time()
for k in ("ablation", "point_minutes", "synth_minutes", "line_neg_keep", "synth_epochs", "max_synth_questions"):
    R["settings"].pop(k, None)               # set by the imported M1 / M5 modules; not this run's
R["settings"].update({"run": "m6", "ua_minutes": UA_MINUTES})
R.setdefault("paired", {})


def hours():
    return (time.time() - T0) / 3600


def find6(name):
    local = os.environ.get("DAMA_M6_DIR")
    hits = [str(Path(local) / name)] if local else sorted(glob.glob(f"/kaggle/input/**/m6/{name}", recursive=True), key=len)
    if not hits or not Path(hits[0]).exists():
        raise FileNotFoundError(f"{name}: attach M6's generation run")
    return hits[0]


def ua_rows():
    """Pools for M6's questions, built as M1T.synth_rows builds them for M1's."""
    hist = {h["hid"]: h for h in map(json.loads, open(find6("histories.jsonl")))}
    qa = [json.loads(l) for l in open(find6("qa.jsonl"))]
    by = {}
    for x in qa:
        by.setdefault(x["hid"], []).append(x)
    rows, t = [], time.time()
    for hid, qs in by.items():
        turns = hist[hid]["turns"]
        vec = D["bge"].encode(L.key_texts(turns), batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
        r = L.build_reader(turns, vec, D["encode_query"])
        qv = D["encode_query"]([x["question"] for x in qs])
        for x, v in zip(qs, qv):
            row = M.pool_row(r, turns, x["question"], v, x["evidence"])
            rows.append({"id": x["qid"], "bench": "synth_ua", "kind": x["kind"], "fold": -1, "labelled": True, **row})
    R["ua"] = {"histories": len(by), "questions": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
               "mean_pool_lines": round(float(np.mean([len(r["idx"]) for r in rows])), 1) if rows else 0,
               "all_evidence_in_pool": round(float(np.mean([r["missing"] == 0 for r in rows])), 4) if rows else 0,
               "minutes": round((time.time() - t) / 60, 1)}
    log("user-assistant rows:", R["ua"])
    return rows


def report(rows):
    R["coverage"] = M.tables(rows, ARMS)
    for a, b in (("synth", "synth_ua"), ("prior_oof", "synth_ua"), ("prior_oof", "synth")):
        for g, f in M5.GROUPS.items():
            for budget in (500, 1000, 1500):
                R["paired"][f"{b} vs {a} | {g} | {budget}"] = M5.paired_cover(rows, a, b, budget, f)
    M.save_r()
    out = [f"# DAMA-M run M6: selector with user-assistant training data ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           "Dev only. Share of questions whose packet holds every gold evidence line, by packet budget in tokens. `synth` = M1's selector "
           "(frozen, re-scored); `synth_ua` = the same recipe on M1's + M6's generated questions; `prior_oof` = today's GBM ranker, out of fold.", "",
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
    out += ["", "## Training", "", "```", json.dumps(R["train"], indent=1), "```", "", "Notes: " + ("; ".join(R["notes"]) or "none"), "",
            f"Errors: {STATE['errors'] or 'none'}", f"Hours: {hours():.2f}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_M6.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1T.find("qa.jsonl"); find6("qa.jsonl")             # fail now if an input is not attached
    sdir = M5.synth_model()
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
    train = M1T.synth_rows() + ua_rows()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_tr = M.sel_file(train, DIR / "train_cc_ua.jsonl", True)
    R["train"]["train_questions"] = {"all": n_tr, "by_source": dict(Counter(r["bench"] for r in train))}
    del train; gc.collect()
    M.sel_file(rows, DIR / "dev_all.jsonl", False)
    rc = M.run_jobs([("synth", M.train_args("synth", None, DIR / "dev_all.jsonl", epochs=0, init=sdir))])
    R["train"]["synth"] = {"rc": rc.get("synth"), **M5.info("synth"), "scored": M.read_scores("synth", rows, key="synth", plus=None)}
    report(rows)
    left = TIME_LIMIT_H - hours()
    if left > 1.0:
        minutes = min(UA_MINUTES, (left - 0.5) * 60)
        rc = M.run_jobs([("synth_ua", M.train_args("synth_ua", DIR / "train_cc_ua.jsonl", DIR / "dev_all.jsonl", save=True, minutes=minutes, epochs=1.0,
                                                    extra=("--data_parallel", "--neg_keep", "0.25", "--seed", "14")))])   # S2: seed 14 (shipped synth_ua: 13)
        R["train"]["synth_ua"] = {"rc": rc.get("synth_ua"), "minute_cap": round(minutes, 1), **M5.info("synth_ua"),
                                  "scored": M.read_scores("synth_ua", rows, key="synth_ua", plus=None)}
    else:
        R["notes"].append(f"synth_ua skipped: {left:.2f} h left")
    M.dump_rows(rows)
    for p in DIR.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"m6 train done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

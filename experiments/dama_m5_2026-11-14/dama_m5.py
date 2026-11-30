"""DAMA-M ablation M5 (2026-11-14): does the selector gain from reading pool lines together?

Private Kaggle notebook (T4 x2). Dev only: no test row is read. Inputs: the generation run's output (histories.jsonl,
qa.jsonl) and the M1 training run's output (the `synth` selector), both attached through kernel_sources.

`synth` reads a question with ~55 pool lines per 2,048-token window and scores every line in that context (listwise).
Its pointwise twin `point` is the same base model, data, loss and optimiser, but every window holds ONE line
(`--max_lines 1`), so each line is scored without seeing the others. Arms, in this order (the time limit is checked
before each):

  1. synth      the frozen M1 selector, re-scored on this run's dev rows (no training)
  2. point      pointwise twin, trained on the generated data only, one pass
  3. synth_s2   listwise again with a different seed (29; M1 used 13): the seed-to-seed spread that the
                synth - point difference has to be read against

Negative sampling: listwise training keeps every window with evidence (with its ~54 no-evidence lines) and 25% of the
other windows. In M1 that came to about 41% of all no-evidence lines (12,271 x 55.3 + 0.25 x 46,335 x 55.3 of 3.24 M),
so `point` keeps 41% of no-evidence lines (`--line_neg_keep 0.41`, every window kept): the same exposure to negatives.
`point` gets up to POINT_MINUTES of training against synth's 58, so a listwise win cannot come from more compute.
Rules: README.md next to this file (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m5.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
sys.path.insert(0, str(_dir("dama_m1_2026-11-11/dama_m1_train.py")))
import dama_m1_train as M1T      # synth_rows, find; imports dama_m0 (M) and its chain
M, T, V, v0, Cm = M1T.M, M1T.T, M1T.V, M1T.v0, M1T.Cm
import numpy as np
from dama_model.metrics import covered

SMOKE = T.SMOKE
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, M.R
TIME_LIMIT_H = 0.6 if SMOKE else float(os.environ.get("DAMA_M5_LIMIT_H", "5.6"))
POINT_MINUTES = 3 if SMOKE else 150
SYNTH_MINUTES = 3 if SMOKE else 95                 # M1's cap for synth (it finished its one pass in 58 minutes)
LINE_NEG_KEEP = 0.41
ARMS = ["prior_oof", "synth", "point", "synth_s2"]
DIR = M.M0                                         # training jobs write under OUT/m0/<name>/ (dama_m0's job runner)
T0 = time.time()
R["settings"].update({"ablation": "m5", "point_minutes": POINT_MINUTES, "synth_minutes": SYNTH_MINUTES, "line_neg_keep": LINE_NEG_KEEP})
R.setdefault("paired", {})


def hours():
    return (time.time() - T0) / 3600


def synth_model():
    hits = sorted(glob.glob("/kaggle/input/**/m0/synth/model/selector.json", recursive=True), key=len)
    local = os.environ.get("DAMA_M5_SYNTH")
    p = Path(local) / "selector.json" if local else (Path(hits[0]) if hits else None)
    if p is None or not p.exists():
        raise FileNotFoundError("the synth selector is not attached (kernel_sources: anonymousus3r/dama-m1-train)")
    return p.parent


def info(name):
    p = DIR / name / "train_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


def paired_cover(rows, a, b, budget, f):
    """b minus a: share of questions fully covered at `budget`, paired, 95% bootstrap interval (seed 0)."""
    rs = [r for r in rows if f(r) and a in r and b in r and (any(r["labels"]) or r.get("missing"))]
    if not rs:
        return None
    d = np.array([float(covered(r, r[b], budget)) - float(covered(r, r[a], budget)) for r in rs])
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return {"n": len(d), "diff_pts": round(100 * d.mean(), 1), "ci95": [round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


GROUPS = {"locomo_1_4": lambda r: r["bench"] == "locomo" and r["labelled"], "lme": lambda r: r["bench"] == "lme" and r["labelled"]}


def report(rows):
    R["coverage"] = M.tables(rows, ARMS)
    for a, b in (("synth", "point"), ("synth", "synth_s2"), ("prior_oof", "point")):
        for g, f in GROUPS.items():
            for budget in (500, 1500):
                R["paired"][f"{b} vs {a} | {g} | {budget}"] = paired_cover(rows, a, b, budget, f)
    M.save_r()
    out = [f"# DAMA-M ablation M5: listwise vs pointwise selector ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           "Dev only. Share of questions whose packet holds every gold evidence line, by packet budget in tokens. `synth` = M1's "
           "listwise selector (frozen, re-scored); `point` = the same recipe with one line per window; `synth_s2` = listwise, "
           "second seed; `prior_oof` = today's GBM ranker, out of fold. All selectors trained on generated data only.", ""]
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
    (OUT / "RESULTS_M5.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1T.find("qa.jsonl")                                 # fail now, not after the setup, if an input is not attached
    sdir = synth_model()
    R["settings"]["synth_model"] = str(sdir)
    M.preflight(extra=("--data_parallel", "--max_lines", "1", "--line_neg_keep", "0.5", "--neg_keep", "1.0"))
    Cm.stage_setup()                                     # dev only; also loads the encoders used for the pools
    if "v2c_setup" in STATE["errors"]:
        M.save_r(); return
    DIR.mkdir(parents=True, exist_ok=True)
    dq = V.dev_questions()
    if any(q["split"] != "dev" for q in dq):
        raise ValueError("non-dev question")
    rows = M.build_rows(dq)
    M.prior_oof(rows, dq)
    srows = M1T.synth_rows()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_syn = M.sel_file(srows, DIR / "train_synth.jsonl", True)
    del srows; gc.collect()
    M.sel_file(rows, DIR / "dev_all.jsonl", False)
    R["train"]["train_questions"] = n_syn
    # 1. synth, frozen: re-scored on this run's dev rows
    rc = M.run_jobs([("synth", M.train_args("synth", None, DIR / "dev_all.jsonl", epochs=0, init=sdir))])
    R["train"]["synth"] = {"rc": rc.get("synth"), **info("synth"), "scored": M.read_scores("synth", rows, key="synth", plus=None)}
    report(rows)
    # 2. point: one line per window, same data and recipe
    if hours() < TIME_LIMIT_H - (POINT_MINUTES / 60 + 0.5):
        rc = M.run_jobs([("point", M.train_args("point", DIR / "train_synth.jsonl", DIR / "dev_all.jsonl", save=True, minutes=POINT_MINUTES, epochs=1.0,
                                                 extra=("--data_parallel", "--max_lines", "1", "--line_neg_keep", str(LINE_NEG_KEEP), "--neg_keep", "1.0")))])
        R["train"]["point"] = {"rc": rc.get("point"), **info("point"), "scored": M.read_scores("point", rows, key="point", plus=None)}
    else:
        R["notes"].append("point skipped: no time")
    report(rows)
    # 3. synth_s2: listwise, M1's exact flags, another seed
    left = TIME_LIMIT_H - hours()
    if left > 1.4:
        minutes = min(SYNTH_MINUTES, (left - 0.4) * 60)
        rc = M.run_jobs([("synth_s2", M.train_args("synth_s2", DIR / "train_synth.jsonl", DIR / "dev_all.jsonl", minutes=minutes, epochs=1.0,
                                                    extra=("--data_parallel", "--neg_keep", "0.25", "--seed", "29")))])
        R["train"]["synth_s2"] = {"rc": rc.get("synth_s2"), "minute_cap": round(minutes, 1), **info("synth_s2"),
                                  "scored": M.read_scores("synth_s2", rows, key="synth_s2", plus=None)}
    else:
        R["notes"].append(f"synth_s2 skipped: {left:.2f} h left")
    M.dump_rows(rows)
    for p in DIR.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"m5 done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

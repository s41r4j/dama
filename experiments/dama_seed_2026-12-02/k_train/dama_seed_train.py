"""DAMA sprint E3 (2026-12-02): a second seed of the shipped `synth_ua` recipe (dev coverage only).

A copy of ../dama_m6_2026-11-14/dama_m6_train.py. Same inputs (M1's and M6's generated questions, no benchmark data),
same recipe (base model, loss, one pass, --data_parallel --neg_keep 0.25, the same 170-minute cap that the shipped
model ran under), seed 29 instead of 13. The shipped `synth_ua` (seed 13, from anonymousus3r/dama-m6-train) is
re-scored on the same dev rows, so the comparison is paired. Nothing here changes the shipped model.
Arms: prior_oof, synth (M1, re-scored), synth_ua (shipped, re-scored), synth_ua_s29 (trained here).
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

HERE = Path(globals().get("__file__", "dama_seed_train.py")).resolve().parent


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
ARMS = ["prior_oof", "synth", "synth_ua", "synth_ua_s29"]
SEED2 = "29"
DIR = M.M0
T0 = time.time()
for k in ("ablation", "point_minutes", "synth_minutes", "line_neg_keep", "synth_epochs", "max_synth_questions"):
    R["settings"].pop(k, None)               # set by the imported M1 / M5 modules; not this run's
R["settings"].update({"run": "seed_e3", "ua_minutes": UA_MINUTES, "seed": SEED2})
R.setdefault("paired", {})


def hours():
    return (time.time() - T0) / 3600


def find6(name):
    local = os.environ.get("DAMA_M6_DIR")
    hits = [str(Path(local) / name)] if local else sorted(glob.glob(f"/kaggle/input/**/m6/{name}", recursive=True), key=len)
    if not hits or not Path(hits[0]).exists():
        raise FileNotFoundError(f"{name}: attach M6's generation run")
    return hits[0]


def shipped_ua():
    """The shipped synth_ua (seed 13): anonymousus3r/dama-m6-train's m0/synth_ua/model."""
    local = os.environ.get("DAMA_SEED_SHIPPED")
    hits = sorted(glob.glob("/kaggle/input/**/m0/synth_ua/model/selector.json", recursive=True), key=len)
    p = Path(local) / "selector.json" if local else (Path(hits[0]) if hits else None)
    if p is None or not p.exists():
        raise FileNotFoundError("the shipped synth_ua is not attached (kernel_sources: anonymousus3r/dama-m6-train)")
    return p.parent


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
    for a, b in (("synth_ua", "synth_ua_s29"), ("synth", "synth_ua"), ("synth", "synth_ua_s29")):
        for g, f in M5.GROUPS.items():
            for budget in (500, 1000, 1500):
                R["paired"][f"{b} vs {a} | {g} | {budget}"] = M5.paired_cover(rows, a, b, budget, f)
    M.save_r()
    out = [f"# DAMA sprint E3: second seed of synth_ua ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           "Dev only. Share of questions whose packet holds every gold evidence line, by packet budget in tokens. `synth` = M1's selector "
           "(frozen, re-scored); `synth_ua` = the shipped selector (seed 13, re-scored); `synth_ua_s29` = the same recipe with seed 29; `prior_oof` = the GBM ranker, out of fold.", "",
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
    (OUT / "RESULTS_SEED.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1T.find("qa.jsonl"); find6("qa.jsonl")             # fail now if an input is not attached
    sdir = M5.synth_model()
    udir = shipped_ua()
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
    rc = M.run_jobs([("synth", M.train_args("synth", None, DIR / "dev_all.jsonl", epochs=0, init=sdir)),
                     ("synth_ua", M.train_args("synth_ua", None, DIR / "dev_all.jsonl", epochs=0, init=udir))])
    for name in ("synth", "synth_ua"):
        R["train"][name] = {"rc": rc.get(name), **M5.info(name), "scored": M.read_scores(name, rows, key=name, plus=None)}
    report(rows)
    left = TIME_LIMIT_H - hours()
    if left > 1.0:
        minutes = min(UA_MINUTES, (left - 0.5) * 60)
        rc = M.run_jobs([("synth_ua_s29", M.train_args("synth_ua_s29", DIR / "train_cc_ua.jsonl", DIR / "dev_all.jsonl", save=True, minutes=minutes, epochs=1.0,
                                                        extra=("--data_parallel", "--neg_keep", "0.25", "--seed", SEED2)))])
        R["train"]["synth_ua_s29"] = {"rc": rc.get("synth_ua_s29"), "minute_cap": round(minutes, 1), **M5.info("synth_ua_s29"),
                                      "scored": M.read_scores("synth_ua_s29", rows, key="synth_ua_s29", plus=None)}
    else:
        R["notes"].append(f"synth_ua_s29 skipped: {left:.2f} h left")
    M.dump_rows(rows)
    for p in DIR.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"seed run done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

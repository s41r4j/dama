"""DAMA-M training run M1 (2026-11-11): the selector trained on generated data only, then scored on dev.

Private Kaggle notebook (T4 x2). Inputs: the generation run's output (histories.jsonl, qa.jsonl; attached through
kernel_sources) and the dev data (LoCoMo conversations 0-3, LongMemEval dev). No reader, no LLM.

  1. Pools for the generated questions, built exactly as at inference: bge-small keys, the union pool
     (dense 256 + BM25 32 + entity 16), lines in date order (dama_m0.pool_row).
  2. `synth`: the selector trained on those pools only. It never sees a benchmark line (gate G1 of the plan).
  3. Dev coverage of `synth` (zero-shot), next to today's GBM prior (out of fold).
  4. `synth_dev`: `synth` fine-tuned on dev evidence labels, out of fold (4 group folds) - the same use of dev that
     the GBM prior makes.
  5. `dama_m_v1`: `synth` fine-tuned on all of dev, saved for the reader runs.
Pass rule: README.md (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m1_train.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_m0_2026-11-11/dama_m0.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_m0_2026-11-11"))
import dama_m0 as M              # dev rows, prior, job runner, tables; imports dama_test1 (T) and its chain
T, V, v0, Cm, L = M.T, M.V, M.v0, M.Cm, M.L
import numpy as np

SMOKE = T.SMOKE
log, OUT, D, STATE = v0.log, v0.OUT, v0.D, v0.STATE
TIME_LIMIT_H = 0.6 if SMOKE else float(os.environ.get("DAMA_M1_LIMIT_H", "4.6"))
SYNTH_EPOCHS = 1.0
SYNTH_MINUTES = 3 if SMOKE else float(os.environ.get("DAMA_M1_SYNTH_MIN", "95"))
TUNE_EPOCHS = 1.0 if SMOKE else 2.0
TUNE_MINUTES = 3 if SMOKE else 22
MAX_SYNTH = 200 if SMOKE else int(os.environ.get("DAMA_M1_MAX_Q", "30000"))
ARMS = ["dense", "rrf", "prior_oof", "synth", "synth_plus_prior", "synth_dev", "synth_dev_plus_prior"]
R = M.R
R["settings"].update({"synth_epochs": SYNTH_EPOCHS, "synth_minutes": SYNTH_MINUTES, "tune_epochs": TUNE_EPOCHS, "max_synth_questions": MAX_SYNTH})
M1 = M.M0                         # training jobs write under OUT/m0/<name>/ (dama_m0's job runner)
T0 = time.time()


def hours():
    return (time.time() - T0) / 3600


def find(name):
    local = os.environ.get("DAMA_M1_DIR")
    hits = [str(Path(local) / name)] if local else sorted(glob.glob(f"/kaggle/input/**/m1/{name}", recursive=True), key=len)
    if not hits or not Path(hits[0]).exists():
        raise FileNotFoundError(f"{name}: attach the generation run's output")
    return hits[0]


def synth_rows():
    hist = {h["hid"]: h for h in map(json.loads, open(find("histories.jsonl")))}
    qa = [json.loads(l) for l in open(find("qa.jsonl"))]
    if len(qa) > MAX_SYNTH:
        import random
        qa = random.Random(13).sample(qa, MAX_SYNTH)
    by = defaultdict(list)
    for x in qa:
        by[x["hid"]].append(x)
    rows, t = [], time.time()
    for hid, qs in by.items():
        turns = hist[hid]["turns"]
        vec = D["bge"].encode(L.key_texts(turns), batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
        r = L.build_reader(turns, vec, D["encode_query"])
        qv = D["encode_query"]([x["question"] for x in qs])
        for x, v in zip(qs, qv):
            row = M.pool_row(r, turns, x["question"], v, x["evidence"])
            rows.append({"id": x["qid"], "bench": "synth", "kind": x["kind"], "fold": -1, "labelled": True, **row})
    R["synth"] = {"histories": len(by), "questions": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
                  "mean_pool_lines": round(float(np.mean([len(r["idx"]) for r in rows])), 1),
                  "mean_lines_read": round(float(np.mean([int(r["cap"].sum()) for r in rows])), 1),
                  "all_evidence_in_pool": round(float(np.mean([r["missing"] == 0 for r in rows])), 4),
                  "all_evidence_read": round(float(np.mean([r["missing"] == 0 and all(c for c, y in zip(r["cap"], r["labels"]) if y) for r in rows])), 4),
                  "rrf_coverage": M.coverage_table(rows, "rrf", M.BUDGETS), "minutes": round((time.time() - t) / 60, 1)}
    log("synthetic rows:", R["synth"])
    return rows


def report(rows):
    R["coverage"] = M.tables(rows, ARMS)
    M.save_r()
    lines = [f"# DAMA-M run M1: selector trained on generated data ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
             "Dev only. Share of questions whose packet holds every gold evidence line, by packet budget in tokens. `synth` = "
             "selector trained on generated data only (it never saw a benchmark line); `synth_dev` = that model fine-tuned on dev "
             "evidence labels, out of fold; `prior_oof` = today's GBM ranker, out of fold. No reader was run.", "",
             "Generated training data: `" + json.dumps({k: v for k, v in R.get("synth", {}).items() if k != "rrf_coverage"}) + "`", ""]
    for g, tab in R["coverage"].items():
        if not tab:
            continue
        n = next(iter(tab.values())).get("n", 0)
        lines += [f"## {g} (n = {n})", "", "| score | " + " | ".join(str(b) for b in M.BUDGETS) + " | median tokens to cover | p90 |",
                  "|---|" + "---|" * (len(M.BUDGETS) + 2)]
        for a, t in tab.items():
            if t.get("n"):
                lines.append(f"| {a} | " + " | ".join(f"{100 * t[str(b)]:.1f}" for b in M.BUDGETS) + f" | {t['median_tokens_to_cover']} | {t['p90_tokens_to_cover']} |")
        lines.append("")
    lines += ["## Training", "", "```", json.dumps(R["train"], indent=1), "```", "", "Notes: " + ("; ".join(R["notes"]) or "none"), "",
              f"Errors: {STATE['errors'] or 'none'}"]
    (OUT / "RESULTS_M1.md").write_text("\n".join(lines))


def info(name):
    p = M1 / name / "train_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    log("environment", v0.environment())
    T.pip_install()
    find("qa.jsonl")                                     # fail now, not after the setup, if the generated data is not attached
    M.preflight(extra=("--data_parallel",))              # the two-GPU path the synth job uses
    Cm.stage_setup()                                     # dev only; also loads the encoders used for the pools
    if "v2c_setup" in STATE["errors"]:
        M.save_r(); return
    M1.mkdir(parents=True, exist_ok=True)
    dq = V.dev_questions()
    if any(q["split"] != "dev" for q in dq):
        raise ValueError("non-dev question")
    rows = M.build_rows(dq)
    M.prior_oof(rows, dq)
    srows = synth_rows()
    D.pop("bge", None)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n_syn = M.sel_file(srows, M1 / "train_synth.jsonl", True)
    M.sel_file(rows, M1 / "dev_all.jsonl", False)
    R["train"]["synth"] = {"train_questions": n_syn}
    rc = M.run_jobs([("synth", M.train_args("synth", M1 / "train_synth.jsonl", M1 / "dev_all.jsonl", save=True, minutes=SYNTH_MINUTES,
                                              epochs=SYNTH_EPOCHS, extra=("--data_parallel", "--neg_keep", "0.25")))])
    R["train"]["synth"].update({"rc": rc.get("synth"), **info("synth")})
    R["train"]["synth"]["scored"] = M.read_scores("synth", rows, key="synth", plus="synth_plus_prior")
    report(rows)
    log("zero-shot coverage at 1500:", json.dumps({g: {a: t.get("1500") for a, t in tab.items()} for g, tab in R["coverage"].items()}))
    init = M1 / "synth" / "model"
    if init.exists() and hours() < TIME_LIMIT_H - 1.0:
        jobs = []
        for f in sorted({r["fold"] for r in rows}):
            n_tr = M.sel_file([r for r in rows if r["fold"] != f], M1 / f"train{f}.jsonl", True)
            n_he = M.sel_file([r for r in rows if r["fold"] == f], M1 / f"held{f}.jsonl", False)
            R["train"][f"tune{f}"] = {"train_questions": n_tr, "held_questions": n_he}
            if n_tr and n_he:
                jobs.append((f"tune{f}", M.train_args(f"tune{f}", M1 / f"train{f}.jsonl", M1 / f"held{f}.jsonl", minutes=TUNE_MINUTES,
                                                       epochs=TUNE_EPOCHS, init=init, extra=("--lr", "2e-5"))))
        rc = M.run_jobs(jobs)
        for name in rc:
            R["train"][name].update({"rc": rc[name], **info(name)})
            R["train"][name]["scored"] = M.read_scores(name, rows, key="synth_dev", plus="synth_dev_plus_prior")
        report(rows)
    else:
        R["notes"].append("dev fine-tuning skipped: no synth model or no time")
    if init.exists() and hours() < TIME_LIMIT_H - 0.5:
        M.sel_file(rows, M1 / "train_all.jsonl", True)
        rc = M.run_jobs([("dama_m_v1", M.train_args("dama_m_v1", M1 / "train_all.jsonl", save=True, epochs=TUNE_EPOCHS, init=init,
                                                     minutes=min(TUNE_MINUTES + 8, (TIME_LIMIT_H - hours() - 0.1) * 60), extra=("--lr", "2e-5")))])
        R["train"]["dama_m_v1"] = {"rc": rc.get("dama_m_v1"), **info("dama_m_v1")}
    else:
        R["notes"].append("dama_m_v1 skipped: no synth model or no time")
    M.dump_rows(rows)
    for p in M1.glob("*.jsonl"):
        p.unlink()
    report(rows)
    log(f"m1 train done in {hours():.2f} h; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

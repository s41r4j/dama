"""DAMA sprint E4a (2026-12-03): where missing evidence is lost, and does a second search recover it? Coverage only.

Private Kaggle notebook (T4 x2). Dev only (LoCoMo dev 300 + LongMemEval dev 218, e2e run 3's items). No reader, no
judge. Pools and `synth_ua` scoring exactly as ../dama_e2e_2026-11-22/dama_e2e.py (packet `ua1500`).
Variants (README.md): base, cap28, prf1_orig, prf1_exp, prf2_exp, prf1_exp_c4. The packet line ids of every variant
are written to e4_packets.jsonl so a reader run (E4b) can read them without recomputing.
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

HERE = Path(globals().get("__file__", "dama_e4.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_v6_2026-11-08/dama_v6.py")))
sys.path.insert(0, str(_dir("dama_m0_2026-11-11/dama_m0.py")))
import dama_v6 as V6             # dev_items (LoCoMo's 300 dev items)
import dama_m0 as M              # pool_row, selector scoring jobs
T = V6.T
V5, B3, Bm, V, v0, Cm, L = T.V5, T.B3, T.Bm, T.V, T.v0, T.Cm, T.L
import numpy as np
from dama_model.metrics import pack

SMOKE = T.SMOKE
T.TAG = "e4"
T.SET_NAME = "DEV"
log, OUT, D, STATE, R = v0.log, v0.OUT, v0.D, v0.STATE, V5.R
BUDGET = 1500
VARIANTS = ["base", "cap28", "prf1_orig", "prf1_exp", "prf2_exp", "prf1_exp_c4"]
HOP2 = {"prf1_orig": (1, "orig", None), "prf1_exp": (1, "exp", None), "prf2_exp": (2, "exp", None), "prf1_exp_c4": (1, "exp", 4000)}
if SMOKE:
    M.POOL_CAP = 2000


def selector_dir(name="synth_ua"):
    local = os.environ.get(f"DAMA_E2E_SELECTOR_{name.upper()}")
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/model/selector.json", recursive=True), key=len)
    p = Path(local) / "selector.json" if local else (Path(hits[0]) if hits else None)
    if p is None or not p.exists():
        raise FileNotFoundError(f"the {name} selector is not attached")
    return p.parent


def score(rows, name):
    """Score `rows` (selector rows with unique ids) with synth_ua; returns the minutes the job took."""
    path = M.M0 / f"{name}.jsonl"
    M.sel_file(rows, path, False)
    t = time.time()
    rc = M.run_jobs([(name, M.train_args(name, None, path, epochs=0, init=selector_dir()))])
    n = M.read_scores(name, rows, key="sel", plus=None)
    path.unlink()
    if n != len(rows):
        raise RuntimeError(f"{name}: scored {n} of {len(rows)} (rc {rc.get(name)})")
    return round((time.time() - t) / 60, 2)


def score_many(jobs):
    """jobs: {name: rows}; both GPUs at once (one job per GPU)."""
    sd = selector_dir()
    for name, rows in jobs.items():
        M.sel_file(rows, M.M0 / f"{name}.jsonl", False)
    t = time.time()
    rc = M.run_jobs([(name, M.train_args(name, None, M.M0 / f"{name}.jsonl", epochs=0, init=sd)) for name in jobs])
    for name, rows in jobs.items():
        n = M.read_scores(name, rows, key="sel", plus=None)
        (M.M0 / f"{name}.jsonl").unlink()
        if n != len(rows):
            raise RuntimeError(f"{name}: scored {n} of {len(rows)} (rc {rc.get(name)})")
    return round((time.time() - t) / 60, 2)


def packet_ids(row, b=BUDGET):
    return [row["dia"][i] for i in pack(row["sel"], row["cost"], b)]


def fused_ids(r1, r2, b=BUDGET):
    """Max-score fusion of two scored pools over the same history: each line keeps its higher score."""
    best = {}
    for r in (r1, r2):
        for j, d in enumerate(r["dia"]):
            s, c = float(r["sel"][j]), int(r["cost"][j])
            if d not in best or s > best[d][0]:
                best[d] = (s, c)
    dias = list(best)
    return [dias[i] for i in pack(np.array([best[d][0] for d in dias]), [best[d][1] for d in dias], b)]


def diagnose(q, r0, ids):
    """First stage that lost an evidence line: pool / cap / pack (None when every line is in the packet)."""
    ev = set(q["evidence"])
    if not ev or ev <= set(ids):
        return None
    if r0["missing"]:
        return "pool"
    capd = {r0["dia"][j] for j in np.flatnonzero(r0["cap"])}
    return "cap" if not ev <= capd else "pack"


def paired(base, other, keys):
    d = np.array([float(other[k]) - float(base[k]) for k in keys])
    if not len(d):
        return None
    bt = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return {"n": len(d), "diff_pts": round(100 * d.mean(), 1), "ci95": [round(100 * np.percentile(bt, 2.5), 1), round(100 * np.percentile(bt, 97.5), 1)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


def main():
    log("environment", v0.environment())
    T.pip_install()
    selector_dir()                                       # fail now if the selector is not attached
    Cm.stage_setup()
    if "v2c_setup" in STATE["errors"]:
        return
    loco, _ = V6.dev_items()
    lme = [it for it in D["lme"] if it["split"] == "dev"]
    if SMOKE:
        lme = lme[:8]
    items = loco + lme
    if any(q["split"] != "dev" for q in items):
        raise ValueError("non-dev item")
    M.M0.mkdir(parents=True, exist_ok=True)
    t = time.time()
    rows0, rows28 = [], []
    for q in items:
        r, turns = V.reader_of(q)
        rows0.append({"id": q["qid"], **M.pool_row(r, turns, q["question"], V.qvec_of(q), q["evidence"])})
        rows28.append({"id": q["qid"], **M.pool_row(r, turns, q["question"], V.qvec_of(q), q["evidence"], pool_cap=28000)})
    R["settings"]["pool_minutes"] = round((time.time() - t) / 60, 2)
    mins = {"base+cap28": score_many({"base": rows0, "cap28": rows28})}
    log("hop 1 scored", mins)
    # hop 2: expanded queries from the base packet's top lines (by selector score)
    hop2 = {}
    for v, (k, mode, cap) in HOP2.items():
        rs = []
        for q, r0 in zip(items, rows0):
            top = [r0["lines"][j] for j in np.argsort(-r0["sel"], kind="stable")[:k]]
            q2 = q["question"] + " " + " ".join(top)
            rr, turns = V.reader_of(q)
            qv2 = D["encode_query"]([q2])[0]
            row = {"id": q["qid"], **M.pool_row(rr, turns, q2, qv2, q["evidence"], pool_cap=cap or M.POOL_CAP)}
            if mode == "orig":
                row["question"] = q["question"]
            rs.append(row)
        hop2[v] = rs
    names = list(hop2)
    for a in range(0, len(names), 2):                    # two scoring jobs at a time (one per GPU)
        part = {n: hop2[n] for n in names[a:a + 2]}
        mins["+".join(part)] = score_many(part)
    log("hop 2 scored", mins)
    R["settings"]["selector_minutes"] = mins
    # packets and coverage
    P = {v: {} for v in VARIANTS}
    for i, q in enumerate(items):
        P["base"][q["qid"]] = packet_ids(rows0[i])
        P["cap28"][q["qid"]] = packet_ids(rows28[i])
        for v in HOP2:
            P[v][q["qid"]] = fused_ids(rows0[i], hop2[v][i])
    lab = [q for q in items if q["evidence"]]
    cov = {v: {q["qid"]: float(set(q["evidence"]) <= set(P[v][q["qid"]])) for q in lab} for v in VARIANTS}
    groups = {"pooled": lambda q: True, "lme": lambda q: q["bench"] == "lme", "locomo": lambda q: q["bench"] == "locomo",
              "locomo_multi_hop": lambda q: q["bench"] == "locomo" and q.get("cat") == 1}
    R["coverage"] = {v: {g: round(100 * float(np.mean([cov[v][q["qid"]] for q in lab if f(q)])), 1) for g, f in groups.items()} for v in VARIANTS}
    R["paired"] = {v: {g: paired(cov["base"], cov[v], [q["qid"] for q in lab if f(q)]) for g, f in groups.items()} for v in VARIANTS if v != "base"}
    by = {r["id"]: r for r in rows0}
    diag = [(q["bench"], diagnose(q, by[q["qid"]], P["base"][q["qid"]])) for q in lab]
    R["diagnosis"] = {b: dict(Counter(s for bb, s in diag if bb == b and s)) for b in ("lme", "locomo")}
    R["pool_has_all"] = {b: round(100 * float(np.mean([by[q["qid"]]["missing"] == 0 for q in lab if q["bench"] == b])), 1) for b in ("lme", "locomo")}
    with open(OUT / "e4_packets.jsonl", "w") as f:
        for q in items:
            f.write(json.dumps({"qid": q["qid"], "bench": q["bench"], "evidence": q["evidence"], **{v: P[v][q["qid"]] for v in VARIANTS}}) + "\n")
    T.save_r()
    out = [f"# DAMA sprint E4a: second search, coverage only ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"Dev items: {len(items)} ({len(lab)} with evidence labels). Packet {BUDGET} tokens. Share of questions with ALL evidence in the packet (%).", "",
           "| variant | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for v in VARIANTS:
        out.append(f"| {v} | " + " | ".join(str(R["coverage"][v][g]) for g in groups) + " |")
    out += ["", "## Paired against base (95% bootstrap; wins/losses = questions gained/lost)", "", "| variant | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for v, p in R["paired"].items():
        out.append(f"| {v} | " + " | ".join(f"{x['diff_pts']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}] {x['wins']}/{x['losses']}" if x else "-" for x in p.values()) + " |")
    out += ["", f"- diagnosis (base, first stage that lost an evidence line): `{json.dumps(R['diagnosis'])}`",
            f"- pool holds all evidence (%): `{json.dumps(R['pool_has_all'])}`",
            f"- selector minutes per pass (518 questions; two passes run at once): `{json.dumps(mins)}`; pools {R['settings']['pool_minutes']} min",
            f"- errors: `{json.dumps(STATE['errors'], default=str)}`"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_E4.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)
    log(f"e4 done; errors: {STATE['errors'] or 'none'}")


if __name__ == "__main__":
    main()

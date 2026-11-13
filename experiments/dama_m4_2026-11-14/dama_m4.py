"""DAMA-M robustness run M4 (2026-11-14): does M3's result depend on the judge or on the reader?

Private Kaggle notebook (T4 x2). No reader packet is rebuilt and nothing is chosen on test rows: the run only re-judges
answers that already exist and re-reads packets exactly as M3 stored them. Input: the dataset `dama-m4-rows`
(prepared by `prep_m4.py`):
  judge_<arm>.jsonl   answers of the six arms compared in M3 (Qwen3.5-9B reader, Qwen2.5-7B judge): m_sel500_sum,
                      m_sel1500_sum, v5_add (M3), full_context, dama_v5_add, dama_v6 (final test)
  packets.jsonl       the M3 reader context of every test question for m_sel500_sum, m_sel1500_sum and v5_add

Stages (the time limit is checked before every stage and inside every reading arm):
  A. Second judge: JUDGE2 (not a Qwen model) labels all six arms' answers with the same LoCoMo judge prompts.
  B. Second reader: READER2 (not a Qwen model) reads the three M3 packets with prompt P4. All three keep M3's
     summaries, so the comparison has no summary-rewrite noise. Questions are read in one fixed shuffled order, so an
     arm cut by the time limit is a random subset (comparisons are paired on the questions both arms have).
  C. READER2's answers are judged by the protocol judge (Qwen2.5-7B) and by JUDGE2.
Adversarial questions (category 5) count as correct when the answer says "not mentioned"; only other answers go to
the judge's decline check (v0.judge_rows), so a judge can move category 5 only through that check.
Rules: README.md next to this file (written before the run).
"""
from __future__ import annotations
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m4.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("dama_final_2026-11-10/dama_final.py")))
import dama_final as F           # imports dama_test1 (T) -> dama_v5 (P4 prompt) -> v3b (engine) -> v2b (read, judge) -> v0
T = F.T
V5, B3, Bm, V, v0 = T.V5, T.B3, T.Bm, T.V, T.v0
import numpy as np

SMOKE = bool(os.environ.get("DAMA_M4_SMOKE")) or T.SMOKE
log, OUT = v0.log, v0.OUT
TIME_LIMIT_H = 0.5 if SMOKE else float(os.environ.get("DAMA_M4_LIMIT_H", "5.2"))
JUDGE_RESERVE_H = 0.05 if SMOKE else 0.6          # stage C: two judge servers over READER2's rows
PROTOCOL_JUDGE = V5.JUDGE_ID                      # Qwen/Qwen2.5-7B-Instruct, as in M3 and the final test
JUDGES2 = ["unsloth/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"]          # first that serves is used
READERS2 = ["allenai/Olmo-3-7B-Instruct", "ibm-granite/granite-3.3-8b-instruct", "mistralai/Mistral-7B-Instruct-v0.3"]
JUDGE_ARMS = ["m_sel500_sum", "m_sel1500_sum", "v5_add_m3", "full_context", "dama_v5_add", "dama_v6"]
READ_ARMS = [("m_sel500_sum", 48), ("v5_add", 48), ("m_sel1500_sum", 48)]                  # reading order
PROMPT, PORT = "P4", 8013
PREFLIGHT_N, MIN_PARSED = 24, 0.8
R = {"settings": {"protocol_judge": PROTOCOL_JUDGE, "judges2": JUDGES2, "readers2": READERS2, "time_limit_h": TIME_LIMIT_H},
     "judge2": {}, "reader2": {}, "scores": {}, "paired": {}, "agreement": {}, "notes": [], "errors": {}}
(OUT / "methods").mkdir(parents=True, exist_ok=True)
T0 = time.time()


def hours():
    return (time.time() - T0) / 3600


def left_h(reserve=0.0):
    return TIME_LIMIT_H - reserve - hours()


def save():
    (OUT / "results_m4.json").write_text(json.dumps(R, indent=1, default=str))


def write(name, rows):
    with open(OUT / "methods" / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def inputs():
    hits = sorted(glob.glob("/kaggle/input/**/packets.jsonl", recursive=True), key=len)
    local = os.environ.get("DAMA_M4_ROWS")
    d = Path(local) if local else (Path(hits[0]).parent if hits else None)
    if d is None or not (d / "packets.jsonl").exists():
        raise FileNotFoundError("attach the dataset dama-m4-rows (prep_m4.py)")
    arms = {a: [json.loads(l) for l in open(d / f"judge_{a}.jsonl")] for a in JUDGE_ARMS}
    packets = [json.loads(l) for l in open(d / "packets.jsonl")]
    if SMOKE:
        keep = {p["qid"] for p in packets[:10] + [p for p in packets if p["cat"] == 5][:4]}
        packets = [p for p in packets if p["qid"] in keep]
        arms = {a: [r for r in rs if r["qid"] in keep] for a, rs in arms.items()}
    qids = {p["qid"] for p in packets}
    for a, rs in arms.items():
        if {r["qid"] for r in rs} != qids:
            raise ValueError(f"{a}: its questions differ from the packets' questions")
    return arms, packets


def serve(model, max_len, max_seqs=64):
    srv = B3.Srv(model, "0,1", PORT, max_len=max_len, util=0.90, max_seqs=max_seqs)
    return srv if srv.start() else None


def first_serving(models, max_len, check=None):
    """The first model that serves (and passes `check(client)`, if given). Returns (model, server, client)."""
    for m in models:
        if left_h() <= 0:
            break
        srv = serve(m, max_len)
        if srv is None:
            R["notes"].append(f"{m}: did not serve"); continue
        cli = B3.Cli(m, PORT, conc=64)
        ok, why = check(cli) if check else (True, "")
        if ok:
            return m, srv, cli
        R["notes"].append(f"{m}: failed the preflight ({why})")
        srv.stop(drop_weights=True)
    return None, None, None


def judge(cli, rows):
    """Labels with the LoCoMo judge prompts of every DAMA run (v0.judge_rows) on copies; returns {qid: (correct, unparsed)}."""
    cp = [{k: r[k] for k in ("qid", "question", "gold", "answer", "cat")} for r in rows]
    for r in cp:
        r["answer"] = r["answer"] or ""
    v0.judge_rows(cp, llm=cli)
    return {r["qid"]: (bool(r["correct"]), bool(r.get("judge_unparsed", False))) for r in cp}


# ---------------------------------------------------------------------------------------------------------- scoring
CATS = {"all_1_5": lambda r: True, "locomo_1_4": lambda r: r["cat"] != 5, "adversarial": lambda r: r["cat"] == 5,
        "multi_hop": lambda r: r["cat"] == 1, "temporal": lambda r: r["cat"] == 2, "open_domain": lambda r: r["cat"] == 3,
        "single_hop": lambda r: r["cat"] == 4}


def acc(rows, key, f):
    xs = [bool(r[key]) for r in rows if f(r) and key in r]
    return (round(100 * float(np.mean(xs)), 1), len(xs)) if xs else (None, 0)


def paired(a, b, key, f, level=95.0):
    """b minus a on the questions both have; percentile bootstrap, seed 0 (as merge_m3.py)."""
    A = {r["qid"]: bool(r[key]) for r in a if f(r) and key in r}
    B = {r["qid"]: bool(r[key]) for r in b if f(r) and key in r}
    q = sorted(set(A) & set(B))
    if not q:
        return None
    d = np.array([B[k] - A[k] for k in q], float)
    bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    return {"n": len(q), "diff_pts": round(100 * d.mean(), 1), "ci": [round(100 * np.percentile(bs, lo), 1), round(100 * np.percentile(bs, hi), 1)],
            "level": level, "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


def kappa(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    po = float(np.mean(x == y))
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return round(po, 4), (round((po - pe) / (1 - pe), 4) if pe < 1 else None)


def score_all(arms, reader_rows):
    for a, rs in arms.items():
        R["scores"][f"{a} | reader1"] = {k: {j: acc(rs, j, f) for j in ("j1", "j2", "both")} for k, f in CATS.items()}
        both = [r for r in rs if "j2" in r]
        if both:
            R["agreement"][a] = dict(zip(("agree", "kappa"), kappa([r["j1"] for r in both], [r["j2"] for r in both])))
    for a, rs in reader_rows.items():
        R["scores"][f"{a} | reader2"] = {k: {j: acc(rs, j, f) for j in ("j1", "j2", "both")} for k, f in CATS.items()}
    comps = [("full_context", "m_sel500_sum"), ("full_context", "m_sel1500_sum"), ("v5_add_m3", "m_sel500_sum"), ("v5_add_m3", "m_sel1500_sum"),
             ("dama_v5_add", "m_sel500_sum"), ("dama_v5_add", "m_sel1500_sum"), ("dama_v6", "m_sel500_sum"), ("dama_v6", "m_sel1500_sum"),
             ("full_context", "dama_v6")]
    for base, arm in comps:
        for j in ("j1", "j2", "both"):
            if any(j in r for r in arms[arm]):
                R["paired"][f"reader1 | {arm} vs {base} | {j}"] = {k: paired(arms[base], arms[arm], j, CATS[k]) for k in ("all_1_5", "locomo_1_4", "adversarial")}
        if base == "full_context" and arm.startswith("m_sel") and any("j2" in r for r in arms[arm]):
            R["paired"][f"reader1 | {arm} vs {base} | j2 | 97.5"] = {"all_1_5": paired(arms[base], arms[arm], "j2", CATS["all_1_5"], 97.5)}
    base = reader_rows.get("v5_add")
    for arm in ("m_sel500_sum", "m_sel1500_sum"):
        if base and reader_rows.get(arm):
            for j in ("j1", "j2", "both"):
                R["paired"][f"reader2 | {arm} vs v5_add | {j}"] = {k: paired(base, reader_rows[arm], j, CATS[k]) for k in ("all_1_5", "locomo_1_4", "adversarial")}


def report():
    f = lambda x: "—" if not x or x[0] is None else f"{x[0]:.1f} ({x[1]})"
    p = lambda x: "—" if not x else f"{x['diff_pts']:+.1f} [{x['ci'][0]:+.1f}, {x['ci'][1]:+.1f}] n={x['n']} (W{x['wins']}/L{x['losses']})"
    out = [f"# DAMA-M robustness run M4 ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"LoCoMo test, conversations 4-9. j1 = protocol judge ({PROTOCOL_JUDGE}); j2 = second judge ({R['judge2'].get('model', 'none')}); "
           f"both = correct under both. reader1 = Qwen3.5-9B (M3 / final test answers); reader2 = {R['reader2'].get('model', 'none')} "
           "on M3's stored packets. Accuracy % (n).", "",
           "| arm | reader | 1-5 j1 | 1-5 j2 | 1-5 both | 1-4 j1 | 1-4 j2 | adversarial j1 | adversarial j2 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in R["scores"].items():
        arm, rd = k.split(" | ")
        out.append(f"| {arm} | {rd} | {f(s['all_1_5']['j1'])} | {f(s['all_1_5']['j2'])} | {f(s['all_1_5']['both'])} | {f(s['locomo_1_4']['j1'])} | "
                   f"{f(s['locomo_1_4']['j2'])} | {f(s['adversarial']['j1'])} | {f(s['adversarial']['j2'])} |")
    out += ["", "## Judge agreement (j1 vs j2, reader1 answers)", "", "| arm | agree | Cohen's kappa |", "|---|---|---|"]
    out += [f"| {a} | {v['agree']} | {v['kappa']} |" for a, v in R["agreement"].items()]
    out += ["", "## Paired differences (arm minus base; bootstrap interval, 95% unless marked)", "", "| comparison | 1-5 | 1-4 | adversarial |", "|---|---|---|---|"]
    for k, v in R["paired"].items():
        out.append(f"| {k} | {p(v.get('all_1_5'))} | {p(v.get('locomo_1_4'))} | {p(v.get('adversarial'))} |")
    out += ["", f"- judge2: `{json.dumps(R['judge2'])}`", f"- reader2: `{json.dumps(R['reader2'])}`", f"- notes: {R['notes']}",
            f"- errors: `{json.dumps(R['errors'])}`", f"- hours: {hours():.2f}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_M4.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


# ------------------------------------------------------------------------------------------------------------ stages
def stage_judge2(arms):
    t = time.time()
    m, srv, cli = first_serving(JUDGES2, 4096)
    if not m:
        R["errors"]["judge2"] = "no second judge served"; return None
    try:
        R["judge2"]["model"] = m
        for a, rs in arms.items():
            lab = judge(cli, rs)
            for r in rs:
                r["j2"], r["j2_unparsed"] = lab[r["qid"]]
                r["both"] = r["j1"] and r["j2"]
            write(f"m4_judge2_{a}", [{k: r[k] for k in ("qid", "ci", "cat", "j1", "j2", "j2_unparsed")} for r in rs])
            R["judge2"][f"unparsed_{a}"] = sum(r["j2_unparsed"] for r in rs if r["cat"] != 5)
            save()
    finally:
        srv.stop(drop_weights=True)
    R["judge2"]["minutes"] = round((time.time() - t) / 60, 1)
    return m


def reader_check(packets):
    sample = random.Random(1).sample(packets, min(PREFLIGHT_N, len(packets)))

    def check(cli):
        rows, _ = Bm.read(cli, [("preflight", q, {"context": q["m_sel500_sum"], "read_ms": 0.0}) for q in sample], PROMPT, "preflight")
        share = float(np.mean([bool(r["parsed"]) and bool((r["answer"] or "").strip()) for r in rows]))
        R["reader2"].setdefault("preflight", {})[cli.name] = round(share, 3)
        return share >= MIN_PARSED, f"parsed {share:.2f} < {MIN_PARSED}"
    return check


def stage_reader2(packets):
    order = list(packets)
    random.Random(13).shuffle(order)
    for q in order:
        q.update(bench="locomo", evidence=[])
    m, srv, cli = first_serving(READERS2, 16384, reader_check(order))
    out = {}
    if not m:
        R["errors"]["reader2"] = "no second reader served and passed the preflight"; return out
    R["reader2"]["model"] = m
    label = f"{B3.short(m)}|m4"
    try:
        for arm, conc in READ_ARMS:
            cli.conc = conc
            jobs = [(arm, q, {"context": q[arm], "read_ms": 0.0}) for q in order]
            rows, t = [], time.time()
            for k in range(0, len(jobs), conc * 2):
                if left_h(JUDGE_RESERVE_H) <= 0:
                    R["notes"].append(f"reader2 {arm} stopped at {len(rows)} of {len(jobs)}: time limit"); break
                rs, _ = Bm.read(cli, jobs[k:k + conc * 2], PROMPT, label)
                rows += rs
            R["reader2"][arm] = {"n": len(rows), "of": len(jobs), "minutes": round((time.time() - t) / 60, 1),
                                 "unparsed": sum(not r["parsed"] for r in rows), "empty": sum(not (r.get("raw") or "").strip() for r in rows)}
            if rows:
                out[arm] = rows
                write(f"m4_reader2_{arm}", rows)
            save()
            if left_h(JUDGE_RESERVE_H) <= 0:
                break
    finally:
        srv.stop(drop_weights=True)
    return out


def stage_judge_reader2(rows_by_arm, judge2_model):
    for key, model in (("j1", PROTOCOL_JUDGE), ("j2", judge2_model)):
        if not model or not rows_by_arm:
            continue
        srv = serve(model, 4096)
        if srv is None:
            R["errors"][f"reader2_{key}"] = f"{model} did not serve"; continue
        try:
            cli = B3.Cli(model, PORT, conc=64)
            for arm, rs in rows_by_arm.items():
                lab = judge(cli, rs)
                for r in rs:
                    r[key] = lab[r["qid"]][0]
        finally:
            srv.stop()
    for arm, rs in rows_by_arm.items():
        for r in rs:
            if "j1" in r and "j2" in r:
                r["both"] = r["j1"] and r["j2"]
        write(f"m4_reader2_{arm}", rs)


def main():
    log("environment", v0.environment())
    arms, packets = inputs()
    for a, rs in arms.items():
        for r in rs:
            r["j1"] = bool(r["qwen_correct"])
    R["settings"]["questions"] = len(packets)
    log("m4 inputs:", {a: len(rs) for a, rs in arms.items()}, "packets:", len(packets))
    if not Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; save(); return report()
    j2 = None
    try:
        j2 = stage_judge2(arms)
    except Exception as e:                       # a failed stage must not cost the others
        R["errors"]["judge2"] = repr(e)
    score_all(arms, {}); save(); report()
    reader_rows = {}
    if left_h(JUDGE_RESERVE_H) > (0.05 if SMOKE else 0.5):           # room for at least part of one arm
        try:
            reader_rows = stage_reader2(packets)
        except Exception as e:
            R["errors"]["reader2"] = repr(e)
    try:
        stage_judge_reader2(reader_rows, j2)
    except Exception as e:
        R["errors"]["reader2_judge"] = repr(e)
    score_all(arms, reader_rows); save(); report()
    log(f"m4 done in {hours():.2f} h; errors: {R['errors'] or 'none'}")


if __name__ == "__main__":
    main()

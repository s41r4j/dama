"""DMBM run 3 (2026-11-07): the five heavy third-party memories on the 4 LoCoMo dev conversations, ingested in full
where the time allows. Private Kaggle notebook `s41r4j/dama-dmbm3` (T4 x2). Same items (LoCoMo dev 250 + 50
adversarial), writer/reader (Qwen3.5-9B, P1) and judge (Qwen2.5-7B) as runs 1-2; run 1's judged rows are carried.

What run 2 got wrong, and the fixes here:
- Each history got a small share of a per-system time-box (65 min for 22 histories), so all were cut short. Here
  every (system, conversation) job runs at the same time against ONE deadline (HEAVY_H), so each conversation gets
  the whole window; LME is dropped (LoCoMo only: 4 histories instead of 22).
- The time was spent in LLM calls, not CPU (run 2 logs: A-Mem 66 s/call with 886 of max 1,000 completion tokens,
  ENGRAM 5.5 s/call). Likely cause: whitespace padding under constrained JSON decoding. The server now runs with
  `disable_any_whitespace` (compact JSON, same content); `length_stops` counts replies that still hit max_tokens.
- MemoryOS: its modules import `utils` top-level (ModuleNotFoundError on 6 histories) -> its dir is on sys.path.
- Graphiti: json_object mode lost required pydantic fields on every history -> json_schema (vLLM enforces it).
- Workers use one CPU thread each (4 cores for ~20 workers and vLLM).

Scoring: a system that did not finish a conversation is scored on the questions whose evidence turns all lie in the
sessions it did ingest ("covered"), next to DAMA A0 and the other run-1 systems on the same questions. Its memory is
then smaller than the others' (fewer distractors), so this favours it, not DAMA.
"""
from __future__ import annotations
import glob
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_dmbm3.py")).resolve().parent


def _exp_dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_exp_dir("dmbm1_2026-11-01/dama_dmbm1.py")))
import dama_dmbm1 as M1
B3, Bm, V, v0 = M1.B3, M1.Bm, M1.V, M1.v0
import numpy as np

SMOKE = M1.SMOKE
HEAVY = ["a_mem", "engram", "memoryos", "graphiti_zep", "lightmem"]          # slowest first
HEAVY = [h for h in HEAVY if h not in os.environ.get("DMBM_SKIP", "").split(",")]
M1.LME_PER_TYPE = 0                                    # LoCoMo only
HEAVY_H = 0.25 if SMOKE else 3.75                      # one shared ingest deadline for every job
GRACE_H = 0.05 if SMOKE else 0.4                       # then unfinished jobs are killed (their memory is lost)
MAX_PROCS = 2 if SMOKE else 20
MIN_FREE_GB = 0.5 if SMOKE else 4.0                    # start another job only with this much RAM free
LAST_START_S = 60 if SMOKE else 600                    # no new job this close to the deadline
v0.TIME_LIMIT_H = 1.0 if SMOKE else 6.0
log, OUT, D, STATE, R, ROWS = v0.log, v0.OUT, M1.D, v0.STATE, M1.R, M1.ROWS
CARRY_SKIP = {"memoryos", "lightmem", "a_mem", "engram", "graphiti_zep"}   # run 1/2 rows of these are not valid
VLLM_EXTRA = ["--structured-outputs-config", '{"disable_any_whitespace": true}']


def carry_run1():
    for f in sorted(glob.glob("/kaggle/input/**/methods/dmbm1_*.jsonl", recursive=True), key=len):
        name = Path(f).stem[len("dmbm1_"):]
        if name in CARRY_SKIP or name in ROWS:
            continue
        rs = [r for r in map(json.loads, open(f)) if r.get("bench") == "locomo"]
        if rs and "qwen_correct" in rs[0]:
            ROWS[name] = rs
    prev = sorted(glob.glob("/kaggle/input/**/paper/results_dmbm1.json", recursive=True), key=len)
    if prev:
        for k, v in json.load(open(prev[0])).get("systems", {}).items():
            if k not in CARRY_SKIP:
                R["systems"].setdefault(k, v).setdefault("from", "run 1")
    log("carried from run 1:", sorted(ROWS))


def free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except Exception:
        return 99.0


@v0.stage("dmbm3_heavy")
def stage_heavy(url):
    """Every (system, history) job in its own process, all against one deadline; RAM-gated start."""
    import multiprocessing as mp
    from dmbm.run import job_to_file
    ctx = mp.get_context("spawn")
    jd = Path("/tmp/dmbm/jobs"); jd.mkdir(parents=True, exist_ok=True)
    hids = sorted(D["hist"], key=lambda h: -sum(len(s.turns) for s in D["hist"][h]))
    queue = [(n, h) for n in HEAVY for h in hids]
    end_t = time.time() + HEAVY_H * 3600
    kill_t = end_t + GRACE_H * 3600
    kw = {"llm_url": url, "llm_model": "m", "workdir": "/tmp/dmbm"}
    running, results, last_log = {}, {}, 0
    while queue or running:
        now = time.time()
        if queue and len(running) < MAX_PROCS and free_gb() > MIN_FREE_GB and now < end_t - LAST_START_S:
            n, h = queue.pop(0)
            path = str(jd / f"{n}__{h.replace(':', '_')}.pkl")
            its = [it for it in D["items"] if it.history_id == h]
            p = ctx.Process(target=job_to_file, args=((n, kw, its, {h: D["hist"][h]}, end_t - now, path),), daemon=False)
            p.start()
            running[(n, h)] = (p, path, now)
            log(f"started {n} on {h} ({len(running)} running, {free_gb():.1f} GB free)")
            time.sleep(1 if SMOKE else 45)                # let it load its models before the RAM check
            continue
        if queue and now >= end_t - LAST_START_S:
            for n, h in queue:
                results[(n, h)] = ({}, {"per_history": [{"history": h, "error": "not started: no RAM / slot before the deadline"}]})
            log("not started:", queue); queue = []
        for key, (p, path, t0) in list(running.items()):
            if not p.is_alive():
                p.join()
                try:
                    results[key] = pickle.load(open(path, "rb"))
                except Exception as e:
                    results[key] = ({}, {"per_history": [{"history": key[1], "error": f"no result (exit {p.exitcode}): {type(e).__name__}"}]})
                ph = results[key][1]["per_history"]
                log(f"finished {key[0]} on {key[1]} in {(time.time() - t0) / 60:.0f} min:",
                    {k: v for k, v in (ph[0] if ph else {}).items() if k not in ("trace", "read_llm")})
                running.pop(key)
            elif time.time() > kill_t:
                p.kill(); p.join()
                results[key] = ({}, {"per_history": [{"history": key[1], "error": "killed after the deadline + grace"}]})
                log(f"killed {key[0]} on {key[1]}")
                running.pop(key)
        if running and free_gb() < (0.2 if SMOKE else 1.5):     # an OOM would kill the whole notebook: drop the newest job
            key = max(running, key=lambda k: running[k][2])
            p = running.pop(key)[0]
            p.kill(); p.join()
            results[key] = ({}, {"per_history": [{"history": key[1], "error": "killed: RAM below 1.5 GB"}]})
            log(f"killed {key[0]} on {key[1]} (RAM)")
        if time.time() - last_log > 600:
            log(f"heavy: {len(running)} running, {len(queue)} queued, {len(results)} done, {free_gb():.1f} GB free, {B3.hours():.2f} h")
            last_log = time.time()
        time.sleep(2 if SMOKE else 20)
    for n in HEAVY:                                         # merge per system (same stats as runs 1-2)
        out, per = {}, []
        for h in hids:
            c, st = results.get((n, h), ({}, {"per_history": []}))
            out.update(c); per += st["per_history"]
        ok = [x for x in per if "error" not in x]
        turns = sum(x["turns"] for x in ok) or 1
        rms = [v["read_ms"] for v in out.values()]
        R["systems"][n] = {"system": n, "histories": len(hids), "ingested": len(ok), "failed": len(per) - len(ok),
                           "truncated": sum(bool(x.get("truncated")) for x in ok),
                           "sessions_done": {x["history"]: f"{x['sessions_done']}/{x['sessions_total']}" for x in ok},
                           "llm_calls_per_turn": sum(x["write"].get("llm_calls", 0) for x in ok) / turns,
                           "write_tokens_per_turn": sum(x["write"].get("prompt_tokens", 0) + x["write"].get("completion_tokens", 0) for x in ok) / turns,
                           "s_per_llm_call": sum(x["write"].get("llm_seconds", 0) for x in ok) / max(1, sum(x["write"].get("llm_calls", 0) for x in ok)),
                           "length_stops": sum(x["write"].get("length_stops", 0) for x in ok),
                           "read_ms_p50": float(np.median(rms)) if rms else None,
                           "errors": [{k: v for k, v in x.items() if k != "trace"} for x in per if "error" in x]}
        (OUT / f"dmbm3_{n}_per_history.json").write_text(json.dumps(per, default=str))
        D["packets"][n] = out
        D.setdefault("done", {})[n] = {x["history"]: x["sessions_done"] for x in ok}
        log(f"{n}:", {k: v for k, v in R["systems"][n].items() if k != "errors"})
    (OUT / "results_dmbm3.json").write_text(json.dumps(R, indent=1, default=str))


def read_all(cli):
    for n in HEAVY:
        if B3.hours() > v0.TIME_LIMIT_H - 0.4:
            R["notes"].append(f"{n} not read: time"); continue
        try:
            M1.read_one(cli, n)
        except Exception as e:
            STATE["errors"][f"read_{n}"] = f"{type(e).__name__}: {str(e)[:150]}"


# ---------------------------------------------------------------------------------------------- report
def covered(n, qid):
    """True if every evidence turn of this question lies in the sessions system n ingested."""
    q = D["qs_by_item"][f"locomo:{qid}"]
    h = f"locomo:{q['ci']}"
    k = D.get("done", {}).get(n, {}).get(h)
    if k is None:
        return False
    seen = {t.turn_id for s in D["hist"][h][:k] for t in s.turns}
    ev = list(q.get("evidence") or [])
    return bool(ev) and all(e in seen for e in ev)


def acc(rs, ids=None, cat5=False):
    xs = [bool(r["qwen_correct"]) for r in rs if (r["cat"] == 5) == cat5 and (ids is None or r["qid"] in ids)]
    return (100 * float(np.mean(xs)), len(xs)) if xs else (None, 0)


def write_report():
    f = lambda x: "—" if x[0] is None else f"{x[0]:.1f} ({x[1]})"
    judged = {n: rs for n, rs in ROWS.items() if rs and "qwen_correct" in rs[0]}
    out = [f"# DMBM-dev-lite, run 3 ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"LoCoMo dev (conversations 0-3). Writer and reader {M1.MODEL} (P1); judge {M1.JUDGE_ID}. Accuracy % (n).", "",
           "## All questions (a system that did not finish a conversation has no memory of its later sessions)", "",
           "| system | LoCoMo 1-4 | multi-hop | temporal | single-hop | adversarial | packet tokens |", "|---|---|---|---|---|---|---|"]
    def cat(rs, c):
        xs = [bool(r["qwen_correct"]) for r in rs if r["cat"] == c]
        return (100 * float(np.mean(xs)), len(xs)) if xs else (None, 0)
    for n, rs in sorted(judged.items(), key=lambda kv: -(acc(kv[1])[0] or -1)):
        out.append(f"| {n} | {f(acc(rs))} | {f(cat(rs, 1))} | {f(cat(rs, 2))} | {f(cat(rs, 4))} | {f(acc(rs, cat5=True))} | "
                   f"{np.mean([r['input_tokens'] for r in rs]):.0f} |")
    out += ["", "## Heavy systems on the questions they had the evidence for (same questions for every column)", "",
            "| system | sessions ingested | covered n (1-4 / adv) | system | dama_A0 | summary_memory | rag_hybrid_rerank | mem0 | system adv | dama_A0 adv |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n in HEAVY:
        if n not in judged:
            out.append(f"| {n} | {R['systems'].get(n, {}).get('sessions_done')} | not read | | | | | | | |"); continue
        ids = {r["qid"] for r in judged[n] if covered(n, r["qid"])}
        for m in ("dama_A0", "summary_memory", "rag_hybrid_rerank", "mem0"):     # same questions in every column
            if m in judged:
                ids &= {r["qid"] for r in judged[m]}
        cols = [f(acc(judged[m], ids)) if m in judged else "—" for m in (n, "dama_A0", "summary_memory", "rag_hybrid_rerank", "mem0")]
        adv = [f(acc(judged[m], ids, True)) if m in judged else "—" for m in (n, "dama_A0")]
        n14 = sum(1 for r in judged[n] if r["qid"] in ids and r["cat"] != 5)
        out.append(f"| {n} | {R['systems'][n].get('sessions_done')} | {n14} / {len(ids) - n14} | " + " | ".join(cols + adv) + " |")
    out += ["", "## Systems (run 3)", "```",
            json.dumps({k: v for k, v in R["systems"].items() if v.get("from") != "run 1"}, indent=1, default=str)[:15000], "```", "",
            f"- errors: `{json.dumps(STATE['errors'])}`", f"- stage minutes: `{json.dumps(STATE['stages'])}`", f"- notes: {R['notes']}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_DMBM3.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


if __name__ == "__main__":
    log("environment", v0.environment())
    M1.pip_install()
    M1.Cm.stage_setup()
    if "v2c_setup" not in STATE["errors"]:
        V.stage_select_prior()
        M1.stage_items()
        carry_run1()
        D["packets"] = {}
        if Bm.install_vllm(B3.VLLM):
            srv = B3.Srv(M1.MODEL, "0,1", M1.PORT, max_len=16384, util=0.90, max_seqs=128, extra=VLLM_EXTRA)
            ok = srv.start()
            if not ok:                                     # the flag is an optimisation, not a requirement
                R["notes"].append("vLLM did not start with disable_any_whitespace; retried without it")
                srv.stop()
                srv = B3.Srv(M1.MODEL, "0,1", M1.PORT, max_len=16384, util=0.90, max_seqs=128)
                ok = srv.start()
            if ok:
                try:
                    stage_heavy(f"http://127.0.0.1:{M1.PORT}/v1")
                    read_all(B3.Cli(M1.READER, M1.PORT, conc=48))
                finally:
                    srv.stop()
                M1.judge_all()
    (OUT / "results_dmbm3.json").write_text(json.dumps(R, indent=1, default=str))
    write_report()
    log(f"dmbm3 done; errors: {STATE['errors'] or 'none'}")

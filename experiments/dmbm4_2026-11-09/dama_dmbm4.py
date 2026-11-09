"""DMBM run 4 (2026-11-09, TODO 4.1 + Graphiti fix): every market system read with DAMA's prompt P4, and Graphiti re-run
with thinking off. Private Kaggle notebook `s41r4j/dama-dmbm4` (T4 x2). LoCoMo dev (DMBM run 1's 300 items).

Why: runs 1-3 read every system with P1, while DAMA's v5 numbers use P4, so the market table mixed prompts. And in
run 3 Graphiti's calls went through the async OpenAI client, which count_llm did not patch: uncounted and with
Qwen3.5's thinking on (every other system had it off). count_llm now patches async calls too.

What runs (one vLLM server, Qwen3.5-9B):
- re-read with P4 the stored packets of: mem0, summary_memory, rag_hybrid_rerank, vector_memory, dense_bge_small,
  bm25, rag_chunk (run 1) and engram, lightmem, memoryos, a_mem (run 3). Packets are unchanged; only the prompt differs.
- at the same time, Graphiti ingests the 4 conversations again (one process each, deadline GRAPHITI_H), then is read
  with P4.
DAMA's P4 rows come from the v5 run (dama_A0 x P4 81.6, dama_v5_add x P4 83.6), same items, reader and judge.
"""
from __future__ import annotations
import glob
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_dmbm4.py")).resolve().parent


def _exp_dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_exp_dir("dmbm3_2026-11-07/dama_dmbm3.py")))
sys.path.insert(0, str(_exp_dir("dama_v5_2026-11-03/dama_v5.py")))
import dama_dmbm3 as M3          # run 3's scheduler (one process per (system, history), one deadline) and report helpers
import dama_v5 as V5             # registers P4; paired()
M1, B3, Bm, V, v0 = M3.M1, M3.B3, M3.Bm, M3.V, M3.v0
import numpy as np

SMOKE = M1.SMOKE
v0.TIME_LIMIT_H = 1.0 if SMOKE else 3.6
M3.HEAVY = ["graphiti_zep"]
M3.HEAVY_H = 0.2 if SMOKE else 2.2
M3.GRACE_H = 0.05 if SMOKE else 0.25
M3.MAX_PROCS = 1 if SMOKE else 4
log, OUT, D, STATE, R = v0.log, v0.OUT, M1.D, v0.STATE, M1.R
RUN1 = ["mem0", "summary_memory", "rag_hybrid_rerank", "vector_memory", "dense_bge_small", "bm25", "rag_chunk"]
RUN3 = ["engram", "lightmem", "memoryos", "a_mem"]
P4ROWS = {}


def stored(name, kernel):
    """Packets (the 'context' of each judged row) of an attached earlier run, keyed by our item ids."""
    hits = [h for h in glob.glob(f"/kaggle/input/**/methods/dmbm1_{name}.jsonl", recursive=True) if f"dama-{kernel}" in h]
    if not hits:
        R["notes"].append(f"{name}: no stored packets from {kernel}"); return {}
    want = {it.item_id.split(":", 1)[1]: it.item_id for it in D["items"]}
    return {want[r["qid"]]: {"context": r["context"], "read_ms": r.get("read_ms") or 0.0}
            for r in map(json.loads, open(sorted(hits, key=len)[0])) if r.get("bench") == "locomo" and r["qid"] in want}


def read_p4(cli, name, pk):
    jobs = [(name, D["qs_by_item"][it.item_id], pk[it.item_id]) for it in D["items"] if it.item_id in pk and pk[it.item_id]["context"]]
    rows = []
    for k in range(0, len(jobs), 96):
        if B3.hours() > v0.TIME_LIMIT_H - 0.4:
            R["notes"].append(f"{name}: read stopped at {len(rows)} of {len(jobs)} (time)"); break
        rs, _ = Bm.read(cli, jobs[k:k + 96], "P4", f"{B3.short(M1.READER)}|dmbm4_{name}")
        rows += rs
    if rows:
        P4ROWS[name] = rows
        V.write_rows(f"dmbm4_{name}_P4", rows)


def carry_dama():
    for name, f in (("dama_A0", "v5_dama_A0_P4"), ("dama_v5_add", "v5_dama_v5_add_P4")):
        hits = sorted(glob.glob(f"/kaggle/input/**/methods/{f}.jsonl", recursive=True), key=len)
        if hits:
            P4ROWS[name] = [json.loads(l) for l in open(hits[0])]


def pcell(pr):
    return "" if not pr else f"DAMA {pr['diff_pts']:+.1f} [{float(pr['ci95'][0]):+.1f}, {float(pr['ci95'][1]):+.1f}]"


def write_report():
    fm = lambda x: "—" if x[0] is None else f"{x[0]:.1f} ({x[1]})"
    judged = {n: rs for n, rs in P4ROWS.items() if rs and "qwen_correct" in rs[0]}
    cat = lambda rs, f: M3.acc(rs) if f is None else (lambda xs: (100 * float(np.mean(xs)), len(xs)) if xs else (None, 0))(
        [bool(r["qwen_correct"]) for r in rs if f(r)])
    out = [f"# DMBM run 4: every system read with P4 ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}{', SMOKE' if SMOKE else ''})", "",
           f"LoCoMo dev (DMBM run 1's 300 items). Reader {M1.MODEL} with P4 for every system; judge {M1.JUDGE_ID}. Accuracy % (n).", "",
           "| system | LoCoMo 1-4 | multi-hop | temporal | single-hop | adversarial | all | packet tokens | vs dama_v5_add, 1-4 (paired) |",
           "|---|---|---|---|---|---|---|---|---|"]
    ref = judged.get("dama_v5_add")
    for n, rs in sorted(judged.items(), key=lambda kv: -(M3.acc(kv[1])[0] or -1)):
        pr = V5.paired(rs, ref) if ref and n != "dama_v5_add" else None
        out.append(f"| {n} | {fm(M3.acc(rs))} | {fm(cat(rs, lambda r: r['cat'] == 1))} | {fm(cat(rs, lambda r: r['cat'] == 2))} | "
                   f"{fm(cat(rs, lambda r: r['cat'] == 4))} | {fm(M3.acc(rs, cat5=True))} | {fm(cat(rs, lambda r: True))} | "
                   f"{np.mean([r['input_tokens'] for r in rs]):.0f} | "
                   f"{pcell(pr)} |")
    market = [M3.acc(judged[n])[0] for n in ("mem0", "engram", "lightmem", "memoryos", "a_mem", "graphiti_zep") if n in judged]
    out += ["", f"Mean of the market systems present ({len(market)}): {np.mean(market):.1f}" if market else "", "",
            "## Graphiti (run 4)", "```", json.dumps(R["systems"].get("graphiti_zep", {}), indent=1, default=str)[:4000], "```", "",
            f"- errors: `{json.dumps(STATE['errors'])}`", f"- stage minutes: `{json.dumps(STATE['stages'])}`", f"- notes: {R['notes']}"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_DMBM4.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


if __name__ == "__main__":
    log("environment", v0.environment())
    M1.pip_install()
    M1.Cm.stage_setup()
    if "v2c_setup" not in STATE["errors"]:
        V.stage_select_prior()
        M1.stage_items()
        D["packets"] = {}
        carry_dama()
        stored_pk = {n: stored(n, "dmbm1") for n in RUN1} | {n: stored(n, "dmbm3") for n in RUN3}
        if Bm.install_vllm(B3.VLLM):
            srv = B3.Srv(M1.MODEL, "0,1", M1.PORT, max_len=16384, util=0.90, max_seqs=128)
            if srv.start():
                cli = B3.Cli(M1.READER, M1.PORT, conc=48)
                done = threading.Event()

                def reader():
                    for n, pk in stored_pk.items():
                        if pk:
                            try:
                                read_p4(cli, n, pk)
                            except Exception as e:
                                STATE["errors"][f"read_{n}"] = f"{type(e).__name__}: {str(e)[:150]}"
                    done.set()
                rt = threading.Thread(target=reader)
                rt.start()
                try:
                    M3.stage_heavy(f"http://127.0.0.1:{M1.PORT}/v1")         # Graphiti ingest while the stored packets are read
                    rt.join()
                    if D["packets"].get("graphiti_zep"):
                        read_p4(cli, "graphiti_zep", D["packets"]["graphiti_zep"])
                finally:
                    srv.stop()
                j = B3.Srv(M1.JUDGE_ID, "0,1", M1.PORT)
                if j.start():
                    try:
                        jc = B3.Cli(M1.JUDGE_ID, M1.PORT, conc=64)
                        for n, rs in P4ROWS.items():
                            if rs and "qwen_correct" not in rs[0]:
                                Bm.judge(jc, rs)
                                V.write_rows(f"dmbm4_{n}_P4", rs)
                    finally:
                        j.stop()
    (OUT / "results_dmbm4.json").write_text(json.dumps(R, indent=1, default=str))
    write_report()
    log(f"dmbm4 done; errors: {STATE['errors'] or 'none'}")

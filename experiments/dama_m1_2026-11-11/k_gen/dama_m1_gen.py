"""DAMA-M training data, generation run (2026-11-11). Private Kaggle notebook (T4 x2). No benchmark text is used.

  1. Stream Conversation Chronicles (CC BY 4.0) from Hugging Face and join 6-10 episodes into each long two-person
     history (code/dama_data/chronicles.py).
  2. The teacher (Qwen3.5-9B on vLLM, thinking off, greedy) writes 5 questions per episode with the numbers of the
     lines that answer them (code/dama_data/teacher.py). Malformed or badly cited items are dropped by the parser.
  3. For a share of the single-person questions a LoCoMo-style unanswerable twin is added (the other speaker's name).
  4. Every generated question and every history line is checked against LoCoMo's text with the leakage guard.
Outputs (OUT/m1/): histories.jsonl, qa.jsonl, gen_stats.json. Pools and training happen in the training run.
"""
from __future__ import annotations
import glob
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m1_gen.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T           # the proven import chain: vLLM install (Bm), server and client (B3), data (v0, L)
V5, B3, Bm, v0, L = T.V5, T.B3, T.Bm, T.v0, T.L
from dama_data import chronicles as C
from dama_data import teacher as TE
from dama_data.guard import Guard

SMOKE = T.SMOKE
log, OUT = v0.log, v0.OUT
N_HIST = 3 if SMOKE else int(os.environ.get("DAMA_M1_HIST", "450"))
PER_HISTORY = (2, 3) if SMOKE else (10, 16)
N_Q = 5
SWAP_SHARE = 0.2
MAX_NEW = 700
TIME_LIMIT_H = 0.4 if SMOKE else 2.2            # no new teacher batch after this
SPLIT = "valid"
SEED = 13
M1 = OUT / "m1"
T0 = time.time()
G = {"settings": {"teacher": V5.MODEL, "histories": N_HIST, "episodes_per_history": PER_HISTORY, "questions_per_episode": N_Q,
                  "swap_share": SWAP_SHARE, "source": C.URL.format(split=SPLIT), "seed": SEED}, "notes": []}


def hours():
    return (time.time() - T0) / 3600


def save():
    (M1 / "gen_stats.json").write_text(json.dumps(G, indent=1, default=str))


def stream_episodes(n):
    """The first n episodes of the split, read as a stream (the file is not stored)."""
    local = os.environ.get("DAMA_CC_PATH")
    if local:
        return C.read_episodes(local, n)
    out = []
    with urllib.request.urlopen(C.URL.format(split=SPLIT), timeout=120) as f:
        for raw in f:
            if raw.strip():
                out.append(json.loads(raw))
                if len(out) >= n:
                    break
    return out


def fake_reply(history, episode):
    """Dry runs without a GPU: a well-formed reply, so the rest of the path is exercised."""
    a = history["speakers"][0]
    lines = TE.episode_lines(history, episode)
    w = [x for x in lines[0][1]["text"].split() if len(x) > 3][:3]
    return json.dumps([{"kind": "single", "q": f"What did {a} say about {' '.join(w)}?", "a": " ".join(w), "ev": [1]},
                       {"kind": "multi", "q": f"What did {a} mention first and later about {' '.join(w)}?", "a": " ".join(w), "ev": [1, len(lines)]}])


def main():
    log("environment", v0.environment())
    T.pip_install()
    M1.mkdir(parents=True, exist_ok=True)
    v0.stage_data()                                          # LoCoMo, only for the leakage guard
    convs, lq = L.load_locomo(OUT / "locomo10.json")
    guard = Guard([t["text"] for c in convs for t in c["turns"]] + [q["question"] for q in lq])
    eps = stream_episodes(N_HIST * PER_HISTORY[1] + 50)
    hist = C.build_histories(eps, N_HIST, seed=SEED, per_history=PER_HISTORY)
    G["settings"]["episodes_read"] = len(eps)
    G["histories"] = {"n": len(hist), "mean_turns": round(sum(len(h["turns"]) for h in hist) / max(1, len(hist)), 1),
                      "mean_sessions": round(sum(h["turns"][-1]["session"] for h in hist) / max(1, len(hist)), 1)}
    texts = [t["text"] for h in hist for t in h["turns"]]
    leaked = guard.leaked(texts)
    G["leakage"] = {"history_lines": len(texts), "lines_copying_locomo": len(leaked), "examples": [texts[i][:200] for i in leaked[:8]],
                    "lines_sharing_one_8_word_run": sum(guard.hits(t)[0] > 0 for t in texts)}
    log("histories:", G["histories"], "leakage:", G["leakage"])
    save()
    if len(leaked) > 0.001 * len(texts):
        raise ValueError("training histories overlap LoCoMo text")
    drop = {texts[i] for i in leaked}                         # a rare copied line is blanked, so no question can cite it
    for h in hist:
        for t in h["turns"]:
            if t["text"] in drop:
                t["text"] = "(removed)"
    with open(M1 / "histories.jsonl", "w") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    jobs = [(h, e) for h in hist for e in range(h["episodes"])]
    random.Random(SEED).shuffle(jobs)                        # a time-limited run still covers every history evenly
    rng = random.Random(SEED + 1)
    qa, calls, empty = [], 0, 0
    srv = None
    try:
        if not B3.FAKE:
            if not Bm.install_vllm(B3.VLLM):
                raise RuntimeError("vLLM install failed")
            srv = B3.Srv(V5.MODEL, "0,1", V5.PORT, max_len=8192, util=0.92, max_seqs=96)
            if not srv.start():
                raise RuntimeError("teacher could not be served")
        cli = B3.Cli(V5.MODEL, V5.PORT, conc=96)
        step = 16 if SMOKE else 384
        for k in range(0, len(jobs), step):
            if hours() > TIME_LIMIT_H:
                G["notes"].append(f"teacher stopped at {k} of {len(jobs)} episodes: time limit"); break
            batch = jobs[k:k + step]
            if B3.FAKE:
                outs = [fake_reply(h, e) for h, e in batch]
            else:
                outs, _, _ = cli([[{"role": "user", "content": TE.build_prompt(h, e, N_Q)}] for h, e in batch], max_new=MAX_NEW)
            for (h, e), o in zip(batch, outs):
                calls += 1
                items = TE.parse_questions(o, h, e)
                empty += not items
                for it in items:
                    qa.append({"qid": f"{h['hid']}:e{e}:q{len(qa)}", "hid": h["hid"], "episode": e, **it})
                    if it["kind"] in ("single", "temporal") and rng.random() < SWAP_SHARE:
                        tw = TE.swap_person(it, h["speakers"])
                        if tw:
                            qa.append({"qid": f"{h['hid']}:e{e}:q{len(qa)}", "hid": h["hid"], "episode": e, **tw})
            G["teacher"] = {"calls": calls, "calls_without_a_valid_question": empty, "questions": len(qa),
                            "kinds": dict(Counter(x["kind"] for x in qa)), "hours": round(hours(), 2), "failed_requests": getattr(cli, "failed", 0)}
            save()
            log("teacher:", G["teacher"])
    finally:
        if srv is not None:
            srv.stop()
    bad = set(guard.leaked([x["question"] for x in qa]))
    qa = [x for i, x in enumerate(qa) if i not in bad]
    G["leakage"]["questions_dropped"] = len(bad)
    with open(M1 / "qa.jsonl", "w") as f:
        for x in qa:
            f.write(json.dumps(x) + "\n")
    by = {h["hid"]: h for h in hist}
    sample = random.Random(SEED + 2).sample(qa, min(40, len(qa)))
    G["sample"] = [{"kind": x["kind"], "q": x["question"], "a": x["answer"],
                    "ev": [f"({t['date']}) {t['speaker']}: {t['text'][:220]}" for t in by[x["hid"]]["turns"] if t["dia"] in set(x["evidence"]) and t["episode"] == x["episode"]]}
                   for x in sample]
    G["final"] = {"questions": len(qa), "kinds": dict(Counter(x["kind"] for x in qa)),
                  "mean_evidence_lines": round(sum(len(x["evidence"]) for x in qa) / max(1, len(qa)), 2), "hours": round(hours(), 2)}
    save()
    log("m1 gen done:", G["final"], "errors:", v0.STATE["errors"] or "none")


if __name__ == "__main__":
    main()

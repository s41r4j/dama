"""DAMA-M training data for user-assistant memory, generation run M6 (2026-11-14). Private Kaggle notebook (T4 x2).

  1. WildChat-1M shard 0 (ODC-BY, pinned revision and SHA-256): English, non-toxic, unflagged, no jailbreak prompts;
     one hashed user's conversations in time order make a history of 30-60 sessions (code/dama_data/wildchat.py).
  2. The teacher (Qwen3.5-9B on vLLM, thinking off, greedy) writes 4 first-person questions per session with the
     numbers of the lines that answer them (teacher.build_ua_prompt / parse_ua_questions).
  3. Leakage guard against LoCoMo, LongMemEval-S (every haystack session, dev and holdout) and BEAM (100K, 500K, 1M):
     a conversation with a copied line is dropped; a copied question is dropped.
Outputs (OUT/m6/): histories.jsonl, qa.jsonl, gen_stats.json. Pools and training happen in dama_m6_train.py.
"""
from __future__ import annotations
import glob
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_m6_gen.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T           # vLLM install (Bm), server and client (B3), data (v0, L)
V5, B3, Bm, v0, L = T.V5, T.B3, T.Bm, T.v0, T.L
from dama_data import teacher as TE
from dama_data import wildchat as W
from dama_data.guard import Guard
from dmbm import beam as BE

SMOKE = T.SMOKE or bool(os.environ.get("DAMA_M6_SMOKE"))
log, OUT = v0.log, v0.OUT
N_HIST = 3 if SMOKE else 300
SESSIONS = (3, 4) if SMOKE else (30, 60)
N_Q = 4
MAX_NEW = 700
TIME_LIMIT_H = 0.3 if SMOKE else 2.6            # no new teacher batch after this
SEED = 13
M6 = OUT / "m6"
TMP = Path("/kaggle/tmp" if Path("/kaggle").exists() else OUT / "m6_tmp")
T0 = time.time()
G = {"settings": {"teacher": V5.MODEL, "histories": N_HIST, "sessions": SESSIONS, "questions_per_session": N_Q, "seed": SEED,
                  "source": W.URL.format(rev=W.REVISION, k=0)}, "notes": []}


def hours():
    return (time.time() - T0) / 3600


def save():
    (M6 / "gen_stats.json").write_text(json.dumps(G, indent=1, default=str))


def fetch(url, path, sha=None):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if sha:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != sha:
            raise ValueError(f"{path.name}: differs from the pinned SHA-256")
    return path


def benchmark_texts():
    """Every text the selector is or will be tested on: LoCoMo (all), LongMemEval-S (every haystack session), BEAM."""
    v0.stage_data()
    convs, lq = L.load_locomo(OUT / "locomo10.json")
    texts = [t["text"] for c in convs for t in c["turns"]] + [q["question"] for q in lq]
    n = {"locomo": len(texts)}
    lme = Path(os.environ.get("DAMA_LME_PATH", "/tmp/longmemeval_s_cleaned.json"))
    if SMOKE:                                           # the dry-run box cannot hold the 277 MB file in memory
        G["notes"].append("SMOKE: LongMemEval and BEAM left out of the guard")
        return texts, n
    if not lme.exists():
        urllib.request.urlretrieve(L.LME_URL, lme)
    seen = set()
    for it in json.loads(lme.read_text()):
        texts.append(it["question"])
        for sid, sess in zip(it["haystack_session_ids"], it["haystack_sessions"]):
            if sid not in seen:
                seen.add(sid)
                texts += [str(t.get("content", "")) for t in sess]
    n["lme_sessions"] = len(seen)
    for split in ([] if SMOKE else ["100K", "500K", "1M"]):
        for r in BE.load(BE.download(split, TMP)):
            texts += [m["content"] for b in r["chat"] for m in b]
    n["all_texts"] = len(texts)
    return texts, n


def fake_reply(history, episode):
    lines = TE.episode_lines(history, episode)
    w = [x for x in lines[0][1]["text"].split() if len(x) > 3][:3]
    return json.dumps([{"kind": "user_fact", "q": f"What did I say about {' '.join(w)}?", "a": " ".join(w), "ev": [1]}])


def main():
    log("environment", v0.environment())
    T.pip_install()
    M6.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    t = time.time()
    texts, n = benchmark_texts()
    guard = Guard(texts)
    del texts
    G["guard"] = {**n, "minutes": round((time.time() - t) / 60, 1)}
    log("guard:", G["guard"]); save()
    local = os.environ.get("DAMA_WC_PATH")
    shard = Path(local) if local else fetch(W.URL.format(rev=W.REVISION, k=0), TMP / "wildchat_0.parquet", W.SHARDS[0])
    convs = W.read_shard(shard)
    bad = set()
    for c in convs:
        if any(len(guard.leaked([x])) for _, x in c["msgs"]):
            bad.add(c["hash"])
    G["wildchat"] = {"kept_conversations": len(convs), "dropped_for_overlap": len(bad)}
    if len(bad) > 0.02 * len(convs):
        save(); raise ValueError(f"{len(bad)} of {len(convs)} WildChat conversations overlap benchmark text")
    convs = [c for c in convs if c["hash"] not in bad]
    hist = W.make_histories(convs, N_HIST, seed=SEED, sessions=SESSIONS, drop_repeats=False)   # as run on 2026-11-14
    G["histories"] = {"n": len(hist), "mean_lines": round(sum(len(h["turns"]) for h in hist) / max(1, len(hist)), 1),
                      "mean_sessions": round(sum(h["episodes"] for h in hist) / max(1, len(hist)), 1),
                      "modes": dict(Counter(h["mode"] for h in hist)), "mean_users": round(sum(h["users"] for h in hist) / max(1, len(hist)), 2)}
    log("wildchat:", G["wildchat"], "histories:", G["histories"]); save()
    with open(M6 / "histories.jsonl", "w") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    jobs = [(h, e) for h in hist for e in range(h["episodes"])]
    random.Random(SEED).shuffle(jobs)                    # a time-limited run still covers every history evenly
    qa, calls, empty, srv = [], 0, 0, None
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
                G["notes"].append(f"teacher stopped at {k} of {len(jobs)} sessions: time limit"); break
            batch = jobs[k:k + step]
            if B3.FAKE:
                outs = [fake_reply(h, e) for h, e in batch]
            else:
                outs, _, _ = cli([[{"role": "user", "content": TE.build_ua_prompt(h, e, N_Q)}] for h, e in batch], max_new=MAX_NEW)
            for (h, e), o in zip(batch, outs):
                calls += 1
                items = TE.parse_ua_questions(o, h, e)
                empty += not items
                for it in items:
                    qa.append({"qid": f"{h['hid']}:e{e}:q{len(qa)}", "hid": h["hid"], "episode": e, **it})
            G["teacher"] = {"calls": calls, "calls_without_a_valid_question": empty, "questions": len(qa),
                            "kinds": dict(Counter(x["kind"] for x in qa)), "hours": round(hours(), 2), "failed_requests": getattr(cli, "failed", 0)}
            save(); log("teacher:", G["teacher"])
    finally:
        if srv is not None:
            srv.stop()
    bad_q = set(guard.leaked([x["question"] for x in qa]))
    qa = [x for i, x in enumerate(qa) if i not in bad_q]
    G["questions_dropped_for_overlap"] = len(bad_q)
    with open(M6 / "qa.jsonl", "w") as f:
        for x in qa:
            f.write(json.dumps(x) + "\n")
    by = {h["hid"]: h for h in hist}
    G["sample"] = [{"kind": x["kind"], "q": x["question"], "a": x["answer"],
                    "ev": [f"({t['date']}) {t['speaker']}: {t['text'][:220]}" for t in by[x["hid"]]["turns"] if t["dia"] in set(x["evidence"])]}
                   for x in random.Random(SEED + 2).sample(qa, min(40, len(qa)))]
    G["final"] = {"questions": len(qa), "kinds": dict(Counter(x["kind"] for x in qa)),
                  "mean_evidence_lines": round(sum(len(x["evidence"]) for x in qa) / max(1, len(qa)), 2), "hours": round(hours(), 2)}
    save()
    log("m6 gen done:", G["final"], "errors:", v0.STATE["errors"] or "none")


if __name__ == "__main__":
    main()

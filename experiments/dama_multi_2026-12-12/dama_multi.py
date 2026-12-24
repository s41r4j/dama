"""Pillar 4, multi-agent (docs/ROADMAP.md §0, M3), 2026-12-12: DamaHub (code/dama_model/hub.py) with the shipped selector
on a T4, N agents (threads) firing packet requests at the same moment (a barrier).

Scopes: S LongMemEval-S dev histories (one scope each, ~500 turns), written once through the hub (index built on write).
Scenarios, for N in CONFIG["ns"], `rounds` barriers each:
- distinct: every agent asks a different (scope, question) pair; the cache is off, so every request runs the selector.
- team: the N agents ask only 2 different questions (the hub scores each once; the rest wait for it or hit the cache).
- baseline: N threads each calling its own DamaMemory.packet (the shipped object; no hub, no batching).
- writes: `distinct` while one writer appends turns to other scopes (reads must not wait for the writer).
Reported per scenario and N: request latency p50 / p95 / max, throughput (requests/s), selector calls, and the share of
packets whose ids equal the single-agent DamaMemory packet of the same (scope, question, state).
"""
import glob
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = {"scopes": 32, "ns": [1, 4, 8, 16], "rounds": 6, "half": False, "batch_wait_ms": 5.0, "max_batch": 32, "limit_h": 2.5,
          "fast": False, "device": "", "cpu_threads": 4,
          "fast_wait_ms": 0.0, "onnx": False}
_OVR = os.environ.get("DAMA_MA_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_MA_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_MA_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / "results_multi.json").write_text(json.dumps(R, indent=1, default=str))


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ijson"], check=False)
def code_root():
    hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
    return Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[2]


root = code_root()
code = root / "code" if (root / "code").exists() else root
sys.path.insert(0, str(code))
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(exp / "v2_2026-10-28"))
import numpy as np                                        # noqa: E402
import v2lib as L                                         # noqa: E402  the loader every run used
from dama_model.memory import (DamaMemory, base_id, unique_turn_ids, PACKET_HEAD, READER_MAX_NEW, ntok, pack, parse_answer, render,  # noqa: E402
                               strip_id)
from dama_model.hub import DamaHub                       # noqa: E402
from dama_model.selector import SelectorModel           # noqa: E402
import torch                                             # noqa: E402


def fetch(env, url, name):
    p = Path(os.environ.get(env, f"/tmp/{name}"))
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return p


def turns_of(ts):     # Rule R, as in the sealed run
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def data():
    s_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json")
    meta = L.lme_splits(s_path)
    qids = sorted(m["qid"] for m in meta if m["split"] == "dev")
    want = set(random.Random(7).sample(qids, int(CONFIG["scopes"])))
    meta = [m if m["qid"] in want else {**m, "split": "skip"} for m in meta]     # parse only the chosen histories (RAM)
    items = [it for it in L.load_lme(s_path, want=("dev",), meta=meta) if it["qid"] in want]
    log("scopes:", len(items)); return items


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 1) if xs else None


def fire(n, jobs):
    """n threads; thread k runs jobs[k]() after a common barrier. Returns (latencies ms, results, wall s)."""
    lat, res, errs = [None] * n, [None] * n, []
    bar = threading.Barrier(n + 1)

    def run(k):
        try:
            bar.wait()
            t = time.perf_counter()
            res[k] = jobs[k]()
            lat[k] = (time.perf_counter() - t) * 1000
        except Exception as e:
            errs.append(repr(e))
    ts = [threading.Thread(target=run, args=(k,)) for k in range(n)]
    [t.start() for t in ts]
    bar.wait(); t0 = time.perf_counter()
    [t.join() for t in ts]
    if errs:
        R["errors"].setdefault("fire", []).extend(errs[:3])
    return [x for x in lat if x is not None], res, time.perf_counter() - t0


def main():
    dev = CONFIG["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu":
        torch.set_num_threads(int(CONFIG["cpu_threads"]))
    R["env"] = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "cpus": os.cpu_count(), "torch": torch.__version__}
    items = data()
    onnx_dir = str(OUT / "onnx") if CONFIG["onnx"] and dev == "cpu" else None   # CPU query encoders in ONNX Runtime
    base = DamaMemory.load(None, device=dev, onnx_dir=onnx_dir)
    kw = {}
    if CONFIG["fast"]:                                   # DAMA-fast (dama_model.fast): no selector; the hub batches its scorer
        from dama_model.fast import FastSelector
        fdir = os.environ.get("DAMA_FAST_DIR") or str(Path(min(glob.glob("/kaggle/input/**/fastnet.json", recursive=True), key=len)).parent)
        kw["fast"] = FastSelector.load(fdir, device=dev)
        if onnx_dir:
            kw["fast"].colbert.use_onnx(Path(onnx_dir) / f"colbert_{kw['fast'].colbert.kind}_query.onnx")
        R["settings"]["fast_dir"] = fdir
        enc, memo = kw["fast"].encode_lines, {}            # the hub, nocache and single copies share each line's vectors
        memo_p = os.environ.get("DAMA_MA_MEMO")              # local reruns: line vectors from an earlier run (write_ms is then not real)
        if memo_p and Path(memo_p).exists():
            import pickle
            memo.update(pickle.load(open(memo_p, "rb"))); R["settings"]["memo_from_disk"] = True

        def encode_lines(texts):
            miss = [t for t in dict.fromkeys(texts) if t not in memo]
            if miss:
                memo.update(zip(miss, enc(miss)))
            return [memo[t] for t in texts]
        kw["fast"].encode_lines = encode_lines
        encode_lines.memo = memo
        selector = None
    else:
        sel_dir = os.environ.get("DAMA_LMEM_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
        R["settings"]["selector_dir"] = sel_dir
        model = SelectorModel.load(sel_dir, device=dev)
        if CONFIG["half"]:
            model.net.half()
        selector = lambda xs: model.score_many(xs, with_window=True)
    R["settings"]["device"] = dev
    hkw = {**kw, "fast_wait_ms": float(CONFIG["fast_wait_ms"])} if CONFIG["fast"] else kw
    mbs = CONFIG["max_batch"] if isinstance(CONFIG["max_batch"], list) else [CONFIG["max_batch"]]
    out = {}
    for mb in mbs:                                       # e.g. [1, 32]: unbatched and batched hubs on the same scopes
        run_hubs(base, selector, kw, hkw, items, mb, out, tag="" if len(mbs) == 1 else f"_mb{mb}", first=mb == mbs[0])
        if mb == mbs[0] and CONFIG["fast"] and os.environ.get("DAMA_MA_MEMO") and not R["settings"].get("memo_from_disk"):
            import pickle
            pickle.dump(memo_of(kw["fast"]), open(os.environ["DAMA_MA_MEMO"], "wb"))
    save(); log("multi done; errors:", R["errors"] or "none")


def memo_of(fast):
    return fast.encode_lines.memo


def run_hubs(base, selector, kw, hkw, items, mb, out, tag, first):
    hub = DamaHub(base.encode_docs, base.encode_query, selector, batch_wait_ms=CONFIG["batch_wait_ms"], max_batch=mb, **hkw)
    nocache = DamaHub(base.encode_docs, base.encode_query, selector, batch_wait_ms=CONFIG["batch_wait_ms"], max_batch=mb, cache_size=0, **hkw)
    single, write_ms = {}, []
    for it in items:                                     # write once (index on write), and a single-agent reference
        ts = turns_of(it["turns"])
        t = time.perf_counter(); hub.add(it["qid"], ts); write_ms.append((time.perf_counter() - t) * 1000)
        nocache.add(it["qid"], ts)
        m = DamaMemory(base.encode_docs, base.encode_query, selector, **kw); m.add(ts)
        with m._lock:                                    # index on write, as the hub does
            m._build()
        single[it["qid"]] = m
    if first:
        R["settings"]["write_ms_p50"] = pct(write_ms, 50)
    baseline = first
    qs = {it["qid"]: it["question"] for it in items}
    ref = {}

    def ref_ids(scope, q):
        if (scope, q) not in ref:
            ref[(scope, q)] = single[scope].packet(q)["ids"]
        return ref[(scope, q)]
    pairs = []                                           # 6 wordings per question: distinct requests without the cache
    for k in range(6):
        for s in qs:
            q = qs[s]
            pairs.append((s, [q, f"Question: {q}", f"{q} Please check my history.", f"Based on our chats: {q}",
                              f"{q} (be precise)", f"Remind me: {q}"][k]))
    for (s, q) in pairs[:len(qs)]:                       # warm-up, untimed
        nocache.packet(s, q)
    cursor = [len(qs)]
    wk = [0]

    def take(n):
        got = [pairs[(cursor[0] + i) % len(pairs)] for i in range(n)]
        cursor[0] += n
        return got
    for n in CONFIG["ns"]:
        for scen in (("baseline",) if baseline else ()) + ("distinct", "team", "writes"):
            if hours() > CONFIG["limit_h"]:
                R["notes"].append(f"stopped before {scen} N={n}: time"); break
            lats, same, wall, served = [], [], 0.0, 0
            wrote = [0]
            calls0 = nocache.batching().get("calls", 0) if scen != "baseline" else 0
            for _ in range(int(CONFIG["rounds"])):
                if scen == "team":
                    two = take(2)
                    job_pairs = [two[k % 2] for k in range(n)]
                else:
                    job_pairs = take(n)
                if scen == "baseline":
                    jobs = [lambda p=p: single[p[0]].packet(p[1]) for p in job_pairs]
                elif scen == "team":
                    hub._cache.clear()
                    jobs = [lambda p=p: hub.packet(p[0], p[1]) for p in job_pairs]
                else:
                    jobs = [lambda p=p: nocache.packet(p[0], p[1]) for p in job_pairs]
                stop = threading.Event()
                if scen == "writes":                     # a writer appending to the other scopes during the reads
                    other = [s for s in qs if s not in {p[0] for p in job_pairs}] or list(qs)
                    def writer():                        # note ids stay unique across rounds (wk is per hub run)
                        while not stop.is_set():
                            k = wk[0]
                            s = other[k % len(other)]
                            nocache.add(s, [{"dia": f"w{k}:{s}", "session": f"w{k}", "date": "2023/06/01 (Thu) 10:00",
                                             "speaker": "user", "text": f"Note {k}: nothing important."}], index_now=True)
                            hub.add(s, [{"dia": f"w{k}:{s}", "session": f"w{k}", "date": "2023/06/01 (Thu) 10:00",
                                         "speaker": "user", "text": f"Note {k}: nothing important."}], index_now=True)
                            single[s].add([{"dia": f"w{k}:{s}", "session": f"w{k}", "date": "2023/06/01 (Thu) 10:00",
                                            "speaker": "user", "text": f"Note {k}: nothing important."}])
                            with single[s]._lock:          # keep the baseline's index current (its reads must not pay for it)
                                single[s]._build()
                            ref.clear()
                            wk[0] += 1; wrote[0] += 1
                    def safe_writer():
                        try:
                            writer()
                        except Exception as e:           # a dead writer must show in the results, not only on stderr
                            R["errors"].setdefault("writer", []).append(repr(e)[:300])
                    wt = threading.Thread(target=safe_writer); wt.start()
                lat, res, w = fire(n, jobs)
                stop.set()
                if scen == "writes":
                    wt.join()
                lats += lat; wall += w; served += len(lat)
                for p, r in zip(job_pairs, res):
                    if r is not None:
                        same.append(r["ids"] == ref_ids(*p))
            calls = (nocache.batching().get("calls", 0) - calls0) if scen in ("distinct", "writes") else None
            out[f"{scen}_N{n}{'' if scen == 'baseline' else tag}"] = {"n": n, "requests": served, "p50": pct(lats, 50), "p95": pct(lats, 95), "max": pct(lats, 100),
                                    "throughput_rps": round(served / wall, 2) if wall else None, "same_packet": round(float(np.mean(same)), 4) if same else None,
                                    "selector_calls": calls, **({"writes": wrote[0]} if scen == "writes" else {})}
            log(scen + tag, n, json.dumps(out[f"{scen}_N{n}{'' if scen == 'baseline' else tag}"])); R["results"] = out; save()
    R.setdefault("stats", {})[f"mb{mb}"] = {"hub": hub.stats, "nocache": nocache.stats, "batching": nocache.batching()}
    save()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise

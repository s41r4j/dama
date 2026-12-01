"""DAMA release check (2026-11-27): the working model, dama_model.memory.DamaMemory with the synth_ua selector on a
T4, end to end on LoCoMo dev (300 questions) and LongMemEval dev (218), with no experiment pipeline in the read path.

1. Parity: every packet should equal, byte for byte, the packet e2e run 3 (arm ua1500) gave the reader
   (EXPECT: SHA-256 prefix of each saved packet, saved answer, bench, saved line ids). Where it does not, the line
   overlap (Jaccard) and the added/dropped ids are recorded (CPU fp32 vs the run's T4 fp16 moves near-tie lines).
2. Speed on one T4: index build per history, then per question the query embedding, pool, selector and packing.
3. Answers: DamaMemory.ask() through Qwen3.5-9B (vLLM, temperature 0, thinking off, as the runs) on ASK_N questions,
   compared with the run's saved answers.
Local mode (no /kaggle): CPU, LOCAL_N LoCoMo questions, no vLLM step; paths from DAMA_REL_* environment variables.
"""
import glob
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

CONFIG = {"limit_h": 1.5, "ask_n": 60, "score": "per_question"}
# score: "per_question" (DamaMemory as shipped: each question's windows scored on their own) or "batch_all" (rel2: every
# question's windows scored in one score_many call, windows of different questions packed together by length, as e2e
# run 3 scored them through train.py --score). Tests whether batch composition under fp16 explains the rel1 mismatches.
_OVR = os.environ.get("DAMA_REL_CONFIG") or r'''__CONFIG__'''                  # push_release.sh TAG '{"score": ...}'
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
EXPECT = json.loads(r'''__EXPECT__''')
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_REL_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_REL_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": []}


def log(*a):
    line = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def save():
    (OUT / "release_e2e.json").write_text(json.dumps(R, indent=1, default=str))


def code_root():
    hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
    return Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[2]


root = code_root()
code = root / "code" if (root / "code").exists() else root
sys.path.insert(0, str(code))
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(exp / "v2_2026-10-28"))
import v2lib as L                                        # noqa: E402  loaders only (the same turns the runs used)
from dama_model.memory import DamaMemory, base_id, unique_turn_ids  # noqa: E402


def data():
    import urllib.request
    loc = Path(os.environ.get("DAMA_REL_LOCOMO", OUT / "locomo10.json"))
    if not loc.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", loc)
    convs, lq = L.load_locomo(loc)
    loco = [q for q in lq if q["qid"] in EXPECT]
    lme = []
    if KAGGLE or os.environ.get("DAMA_REL_LME"):
        lp = Path(os.environ.get("DAMA_REL_LME", "/tmp/longmemeval_s_cleaned.json"))
        if not lp.exists():
            urllib.request.urlretrieve(L.LME_URL, lp)
        lme = [it for it in L.load_lme(lp, want=("dev",)) if it["qid"] in EXPECT]
    return convs, loco, lme


def turns_of(ts):     # Rule R (README of dama_release_2026-11-27): repeated sessions get their own IDs
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R["env"] = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "torch": torch.__version__}
    import transformers
    R["env"]["transformers"] = transformers.__version__
    sel = os.environ.get("DAMA_REL_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
    R["selector_dir"] = sel
    convs, loco, lme = data()
    if not KAGGLE:
        loco = loco[:int(os.environ.get("DAMA_REL_LOCAL_N", 3))]
    log("questions:", len(loco), "LoCoMo,", len(lme), "LongMemEval; device", dev)
    base = DamaMemory.load(sel, device=dev)
    if CONFIG["score"] == "batch_all":
        return batch_all(base, convs, loco, lme)
    jobs = []                                   # (bench, item, memory)
    index_ms, mems = [], {}
    for q in loco:
        if q["ci"] not in mems:
            m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
            m.add(turns_of(convs[q["ci"]]["turns"])); mems[q["ci"]] = m
        jobs.append(("locomo", q, mems[q["ci"]]))
    for it in lme:
        m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
        m.add(turns_of(it["turns"]))
        jobs.append(("lme", it, m))
    if jobs:                                      # warm-up (CUDA context, kernels) on a throwaway memory, untimed
        w = DamaMemory(base.encode_docs, base.encode_query, base.selector)
        w.add(turns_of(convs[loco[0]["ci"]]["turns"][:80] if loco else lme[0]["turns"][:80]))
        w.packet("What did they talk about first?")
    rows, ms = [], {"index": [], "embed_query": [], "pool": [], "select": [], "pack": [], "total": []}
    for k, (bench, q, m) in enumerate(jobs):
        t = time.perf_counter()
        pk = m.packet(q["question"])
        total = (time.perf_counter() - t) * 1000
        h = hashlib.sha256(pk["text"].encode()).hexdigest()[:16]
        was = set(EXPECT[q["qid"]][3])
        jac = len(was & set(map(base_id, pk["ids"]))) / max(1, len(was | set(map(base_id, pk["ids"]))))
        rows.append({"qid": q["qid"], "bench": bench, "identical": h == EXPECT[q["qid"]][0], "jaccard": round(jac, 3),
                     "added": sorted(set(map(base_id, pk["ids"])) - was), "dropped": sorted(was - set(map(base_id, pk["ids"]))), "lines": len(pk["ids"]),
                     "tokens": pk["tokens"], "evidence_p": pk["evidence_p"], "ms": pk["ms"], "total_ms": total})
        for s in ("embed_query", "pool", "select", "pack"):
            ms[s].append(pk["ms"][s])
        ms["total"].append(total - pk["ms"]["index"])          # per question, index excluded
        if pk["ms"]["index"]:
            ms["index"].append(pk["ms"]["index"])
        if time.time() - T0 > CONFIG["limit_h"] * 3600 * 0.6:
            R["notes"].append(f"parity stopped at {k + 1} of {len(jobs)}: time"); break
    R["parity"] = {b: {"identical": sum(r["identical"] for r in rows if r["bench"] == b), "of": sum(r["bench"] == b for r in rows),
                       "mean_jaccard": round(statistics.mean([r["jaccard"] for r in rows if r["bench"] == b] or [0]), 4),
                       "min_jaccard": min([r["jaccard"] for r in rows if r["bench"] == b] or [0])}
                   for b in ("locomo", "lme")}
    R["latency_ms"] = {s: {"median": pct(v, 0.5), "p90": pct(v, 0.9), "max": pct(v, 1.0), "n": len(v)} for s, v in ms.items()}
    R["latency_ms"]["note"] = "index = building one history's index after it is added (bge-small over every turn)"
    log("parity:", R["parity"]); log("latency ms:", R["latency_ms"])
    with open(OUT / "release_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    save()
    if KAGGLE and CONFIG["ask_n"]:
        ask(jobs, base)
    save()
    log("release check done; errors:", R["errors"] or "none")


def batch_all(base, convs, loco, lme):
    """Two passes: record every question's (question, lines) item, score them all in one call, then build packets."""
    real, seen = base.selector, []
    record = lambda items: (seen.extend(items), ([__import__("numpy").zeros(len(l)) for _, l in items], [0.0] * len(items)))[1]
    mems, jobs = {}, []
    for q in loco:
        if q["ci"] not in mems:
            m = DamaMemory(base.encode_docs, base.encode_query, record); m.add(turns_of(convs[q["ci"]]["turns"])); mems[q["ci"]] = m
        jobs.append(("locomo", q, mems[q["ci"]]))
    for it in lme:
        m = DamaMemory(base.encode_docs, base.encode_query, record); m.add(turns_of(it["turns"])); jobs.append(("lme", it, m))
    for _, q, m in jobs:
        m.packet(q["question"])
    t = time.perf_counter()
    probs, win = real(seen)
    R["batch_all_select_s"] = round(time.perf_counter() - t, 1)
    lookup = {(q, tuple(l)): (p, w) for (q, l), p, w in zip(seen, probs, win)}
    cached = lambda items: tuple(map(list, zip(*[lookup[(q, tuple(l))] for q, l in items])))
    rows = []
    for b, q, m in jobs:
        m.selector = cached
        pk = m.packet(q["question"])
        was = set(EXPECT[q["qid"]][3])
        h = hashlib.sha256(pk["text"].encode()).hexdigest()[:16]
        rows.append({"qid": q["qid"], "bench": b, "identical": h == EXPECT[q["qid"]][0],
                     "jaccard": round(len(was & set(map(base_id, pk["ids"]))) / max(1, len(was | set(map(base_id, pk["ids"])))), 3)})
    R["parity_batch_all"] = {bb: {"identical": sum(r["identical"] for r in rows if r["bench"] == bb), "of": sum(r["bench"] == bb for r in rows),
                                  "mean_jaccard": round(statistics.mean([r["jaccard"] for r in rows if r["bench"] == bb] or [0]), 4)}
                             for bb in ("locomo", "lme")}
    log("parity, batch_all scoring:", R["parity_batch_all"])
    with open(OUT / "release_rows_batch_all.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    save()


def ask(jobs, base):
    """ASK_N questions (half LoCoMo, half LongMemEval, in file order) through DamaMemory.ask with the runs' reader."""
    import gc
    import torch
    sys.path.insert(0, str(exp / "v3b_2026-11-01"))
    import dama_paper_v3b as B3
    if not B3.Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; return
    n = CONFIG["ask_n"] // 2
    pick = [j for j in jobs if j[0] == "locomo"][:n] + [j for j in jobs if j[0] == "lme"][:n]
    # the selector stays on the GPU inside each memory; free it before the reader takes both T4s
    packets = [(b, q, m.packet(q["question"])) for b, q, m in pick]
    for _, _, m in jobs:                     # every memory shares base's selector: drop all references
        m.selector = None
    base.selector = None
    gc.collect(); torch.cuda.empty_cache()
    R["gpu_mb_before_reader"] = round(torch.cuda.memory_allocated() / 2**20)
    srv = B3.Srv("Qwen/Qwen3.5-9B", "0,1", 8016, max_len=40960, util=0.92, max_seqs=64)
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; return
    try:
        cli = B3.Cli("Qwen/Qwen3.5-9B", 8016, conc=32)
        out = []
        for (b, q, pk), (_, _, m) in zip(packets, pick):
            style = "two_people" if b == "locomo" else "assistant"
            msgs = m.messages(q["question"], style, q.get("date") if b == "lme" else None, pk)
            out.append((b, q, msgs, style))
        from dama_model.memory import READER_MAX_NEW, parse_answer
        texts = [None] * len(out)
        for style in ("two_people", "assistant"):                # the runs' caps: 600 LoCoMo, 400 LongMemEval
            idx = [i for i, x in enumerate(out) if x[3] == style]
            got, _, _ = cli([out[i][2] for i in idx], max_new=READER_MAX_NEW[style])
            for i, t in zip(idx, got):
                texts[i] = t
        res = []
        for (b, q, msgs, style), t in zip(out, texts):
            a = parse_answer(t)
            res.append({"qid": q["qid"], "bench": b, "answer": a, "saved": EXPECT[q["qid"]][1], "same": a.strip() == EXPECT[q["qid"]][1].strip()})
        R["ask"] = {"n": len(res), "same_answer": sum(r["same"] for r in res),
                    "by_bench": {bb: f"{sum(r['same'] for r in res if r['bench'] == bb)}/{sum(r['bench'] == bb for r in res)}" for bb in ("locomo", "lme")}}
        with open(OUT / "release_answers.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        log("ask:", R["ask"])
    finally:
        srv.stop()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-2000:]
        log("ERROR", type(e).__name__, e)
        save()
        raise

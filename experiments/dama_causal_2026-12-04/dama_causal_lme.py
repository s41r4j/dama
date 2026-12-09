"""DAMA C1/R2 (2026-12-04): causal evidence test and second reader on LongMemEval-S dev. Copy of
../dama_fuse_2026-12-03/dama_fuse_lme.py with arms gold1500 (DAMA packet with every gold evidence line the selector
reads forced in) and drop1500 (all gold lines forced out), and CONFIG["reader"]. Rules: README.md next to this file.

Earlier docstring: DAMA sprint F1 (2026-12-03): fused selector on LongMemEval-S dev. Copy of ../dama_sealed_2026-12-03/dama_sealed_lme.py
with arm fuse1500 (synth_ua and the untrained reranker, 50/50 mean of within-question percentile ranks over the lines the
selector reads) and reading arms ua1500, fuse1500, ce0_1500 only (no rag). Dev only. Rules: README.md next to this file.

Original docstring: DAMA sealed run, LongMemEval-S (docs/ROADMAP.md Phase 1-2; built 2026-12-03 from ../dama_lmem_2026-11-29/dama_lmem.py).

split "holdout": the 282 sealed holdout questions (only with CONFIG["unseal"] == SEAL_KEY, set by the sealed kernel after
the freeze tag). split "dev": the dress rehearsal, N_DEV fixed dev questions, with packet parity against e2e run 3.
Arms (reading order): ua1500 (DamaMemory + synth_ua, the shipped model), rrf1500 (same pool, no selector), rag1500
(Qwen3-Embedding-0.6B over every turn), dense1500 (bge-small over every turn: the index's own vectors), ce0_1500 (the
untrained base reranker in the selector's place, pointwise, same read cap). Reader Qwen3.5-9B (P4, assistant style,
thinking off, temperature 0), judges Qwen2.5-7B + Llama-3.1-8B. Rule R for repeated sessions. Each arm reads its
questions in one fixed shuffled order (seed 13) with a time check, so an arm cut by time reads a random subset.
Local dry run (no /kaggle): DAMA_LMEM_S path, DAMA_LMEM_N questions, CPU, no reader or judges.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = {"split": "dev", "n_dev": 40, "unseal": "", "limit_h": 8.0, "rag_stop_h": 4.0, "reader_by_h": 6.4,
          "reader": "Qwen/Qwen3.5-9B", "reader_len": 40960, "arms": "ua1500,gold1500,drop1500",
          "rag_id": "Qwen/Qwen3-Embedding-0.6B", "ce_id": "Alibaba-NLP/gte-reranker-modernbert-base"}
SEAL_KEY = "dama-v1-freeze"
_OVR = os.environ.get("DAMA_LMEM_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
# dev rehearsal only: {qid: {arm: sha256(packet text)[:16]}} of e2e run 3's packets (ua1500, rrf1500, rag1500); {} for holdout
_EXP = os.environ.get("DAMA_LMEM_EXPECT")
EXPECT = json.loads(Path(_EXP).read_text()) if _EXP else (lambda t: {} if t.startswith("__") else json.loads(t))(r'''__EXPECT__''')
if CONFIG["split"] != "dev" or CONFIG["unseal"]:                # F1 is a dev test: never the holdout
    raise ValueError(CONFIG["split"])
if CONFIG["split"] == "holdout" and (CONFIG["unseal"] != SEAL_KEY or EXPECT):
    raise PermissionError("the LongMemEval holdout is sealed until the freeze (CONFIG['unseal'] only in the sealed kernel)")
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_LMEM_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_LMEM_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}
ARMS = tuple(CONFIG["arms"].split(","))


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / f"results_sealed_lme_{CONFIG['split']}.json").write_text(json.dumps(R, indent=1, default=str))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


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


def fetch(env, url, name):
    p = Path(os.environ.get(env, f"/tmp/{name}"))
    if not p.exists():
        t = time.time()
        urllib.request.urlretrieve(url, p)
        log(f"downloaded {name}: {p.stat().st_size / 2**30:.2f} GiB in {(time.time() - t) / 60:.1f} min")
    return p


def data():
    """S's questions of CONFIG["split"]: holdout = all 282; dev = N_DEV fixed dev questions (sorted qids, seed 5 sample)."""
    import random
    s_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json")
    R["settings"]["sha256"] = {"s": sha256(s_path)}
    meta = L.lme_splits(s_path)
    split = CONFIG["split"]
    qids = sorted(m["qid"] for m in meta if m["split"] == split)
    if split == "dev":
        if KAGGLE and len(qids) != 218:
            raise ValueError(f"S dev split has {len(qids)} questions, not run 3's 218")
        qids = sorted(random.Random(5).sample(qids, min(int(CONFIG["n_dev"]), len(qids))))
    elif len(qids) != 282:
        raise ValueError(f"holdout has {len(qids)} questions, not 282")
    qids = qids[:int(os.environ.get("DAMA_LMEM_N", 10**9))]
    items = [it for it in L.load_lme(s_path, want=(split,), meta=meta) if it["qid"] in set(qids)]
    if any(it["split"] != split for it in items) or len(items) != len(qids):
        raise ValueError("split mismatch")
    R["settings"]["data"] = {"split": split, "questions": len(items), "qids_sha": hashlib.sha256(" ".join(qids).encode()).hexdigest()[:16],
                             "turns": {"median": int(np.median([len(i["turns"]) for i in items])), "max": max(len(i["turns"]) for i in items)},
                             "types": {t: sum(i["type"] == t for i in items) for t in sorted({i["type"] for i in items})}}
    log("data:", R["settings"]["data"]); save()
    return items


def turns_of(ts):     # Rule R (README of dama_release_2026-11-27): repeated sessions get their own IDs
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def packet_text(by, ids):
    return PACKET_HEAD + "\n".join(render(by[d], True) for d in ids)


def dama_arms(items, dev):
    """ua1500 and rrf1500 from one index per history (the selector set to None reuses the built pool)."""
    import torch
    sel = os.environ.get("DAMA_LMEM_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
    R["settings"]["selector_dir"] = sel
    base = DamaMemory.load(sel, device=dev)
    w = DamaMemory(base.encode_docs, base.encode_query, base.selector)       # warm-up, untimed
    w.add(turns_of(items[0]["turns"][:80])); w.packet("What did we talk about first?")
    P, info = {"ua1500": {}, "rrf1500": {}, "dense1500": {}, "ce0_1500": {}}, {}
    ce0 = ce0_selector(dev)
    GOLD = {"set": set()}                                   # gold line texts (as the selector sees them) of the current question
    s_gold, s_drop = forced(base.selector, GOLD, 2.0), forced(base.selector, GOLD, -2.0)
    P["gold1500"], P["drop1500"] = {}, {}
    for k, it in enumerate(items):
        m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
        m.add(turns_of(it["turns"]))
        by = {t["dia"]: t for t in m.turns}
        t = time.perf_counter()
        ua = m.packet(it["question"])
        total = (time.perf_counter() - t) * 1000
        m.selector = None
        rrf = m.packet(it["question"])
        m.selector = ce0
        ce = m.packet(it["question"])
        ev0 = set(it["evidence"])
        GOLD["set"] = {strip_id(m._reader.texts[i]) for i, t in enumerate(m.turns) if base_id(t["dia"]) in ev0}
        m.selector = s_gold
        gd = m.packet(it["question"])
        m.selector = s_drop
        dr = m.packet(it["question"])
        ng = len(GOLD["set"])
        GOLD["set"] = set()
        r = m._reader                                      # dense1500: bge cosine over every turn (the index's vectors)
        d_ids = sorted(int(i) for i in pack(r.vectors @ np.asarray(m.encode_query([it["question"]])[0], dtype=np.float32), [int(c) for c in r.ntok[:r.n]], 1500))
        dn = {"ids": [m.turns[i]["dia"] for i in d_ids]}
        dn.update(text=packet_text(by, dn["ids"]), tokens=sum(ntok(render(by[d])) + 1 for d in dn["ids"]))
        ev = set(it["evidence"])
        for arm, pk in (("ua1500", ua), ("rrf1500", rrf), ("ce0_1500", ce), ("dense1500", dn), ("gold1500", gd), ("drop1500", dr)):
            P[arm][it["qid"]] = {"text": pk["text"], "ids": pk["ids"], "tokens": pk["tokens"],
                                 "evidence_all": (ev <= set(map(base_id, pk["ids"]))) if ev else None}
        info[it["qid"]] = {"lines": len(m.turns), "history_tokens": sum(ntok(render(t)) + 1 for t in m.turns),
                           "index_ms": ua["ms"]["index"], "per_question_ms": total - ua["ms"]["index"], "evidence_p": ua["evidence_p"], "gold_lines": ng}
        del m, by
        if k % 10 == 0:
            log(f"dama {k + 1}/{len(items)}: lines {info[it['qid']]['lines']}, index {info[it['qid']]['index_ms'] / 1000:.1f} s, "
                f"question {info[it['qid']]['per_question_ms']:.0f} ms"); save()
        if hours() > CONFIG["rag_stop_h"]:
            R["notes"].append(f"dama arms stopped at {k + 1} of {len(items)}: time"); break
    base.selector = None
    del base, w, ce0, s_gold, s_drop
    import gc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return P, info


def ce0_selector(dev):
    """The untrained base reranker as a DamaMemory selector: pointwise sigmoid scores on the lines the selector would
    read (same pool, same read cap), as e2e run 3's ce0_1500."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from dama_model.selector import _config
    tok = AutoTokenizer.from_pretrained(CONFIG["ce_id"])
    m = AutoModelForSequenceClassification.from_pretrained(CONFIG["ce_id"], config=_config(CONFIG["ce_id"])).to(dev).eval()
    if dev == "cuda":
        m.half()

    def score(items):
        probs = []
        for q, lines in items:
            out = []
            for s in range(0, len(lines), 128):
                b = tok([q] * len(lines[s:s + 128]), lines[s:s + 128], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out += m(**b).logits.float().view(-1).cpu().tolist()
            probs.append(1 / (1 + np.exp(-np.asarray(out, dtype=float))))
        return probs, [None] * len(items)
    return score


def prank(x):
    """Percentile ranks in [0, 1] (ties share their mean rank)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv] / (len(x) - 1)


def forced(sel, GOLD, value):
    """C1: the shipped selector's scores, with every line whose text is a gold evidence line of the current question
    set to `value` (2.0: packed first; -2.0: below every pool line, never packed)."""
    def score(items):
        probs, win = sel(items)
        out = []
        for (q, lines), p in zip(items, probs):
            p = np.array(p, dtype=np.float64)
            for j, l in enumerate(lines):
                if l in GOLD["set"]:
                    p[j] = value
            out.append(p)
        return out, win
    return score


def fuse_selector(ua, ce0):
    """F1: the mean of synth_ua's and the untrained reranker's percentile ranks per question (no tuned weight);
    the evidence probability (window) stays synth_ua's."""
    def score(items):
        pu, win = ua(items)
        pc, _ = ce0(items)
        return [0.5 * prank(a) + 0.5 * prank(b) for a, b in zip(pu, pc)], win
    return score


def rag_arm(items, dev, s_check=()):
    """Run 3's rag_lines over the M histories, on both GPUs (one model per GPU, half of the questions each)."""
    import torch
    from sentence_transformers import SentenceTransformer
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if dev == "cuda" else ["cpu"]
    out, lock, done = {}, threading.Lock(), [0]

    check = {}

    def work(d, part, extra=()):
        m = SentenceTransformer(CONFIG["rag_id"], device=d)
        if d.startswith("cuda"):
            m.half()
        m.max_seq_length = 512
        for it in extra:                          # S parity: run 3's rag1500 packets on the same S histories
            turns = unique_turn_ids(it["turns"])      # Rule R
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            check[it["qid"]] = {"identical": None}
        for it in part:
            if hours() > CONFIG["rag_stop_h"]:
                return
            turns = unique_turn_ids(it["turns"])      # Rule R
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            by, ev = {t["dia"]: t for t in turns}, set(it["evidence"])
            with lock:
                out[it["qid"]] = {"text": packet_text(by, ids), "ids": ids, "tokens": sum(ntok(render(by[x])) + 1 for x in ids),
                                  "evidence_all": (ev <= set(map(base_id, ids))) if ev else None}
                done[0] += 1
                if done[0] % 10 == 0:
                    log(f"rag {done[0]}/{len(items)}")
    t = time.time()
    def safe(*a):
        try:
            work(*a)
        except Exception as e:                                  # recorded, not mistaken for a time stop
            R["errors"][f"rag_{a[0]}"] = f"{type(e).__name__}: {str(e)[:300]}"
    th = [threading.Thread(target=safe, args=(d, items[i::len(devs)], s_check if i == 0 else ())) for i, d in enumerate(devs)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    R["settings"]["rag"] = {"model": CONFIG["rag_id"], "done": len(out), "of": len(items), "minutes": round((time.time() - t) / 60, 1), "devices": devs,
                            "s_parity": {"identical": sum(v["identical"] for v in check.values()), "of": len(check),
                                         "min_jaccard": min([v["jaccard"] for v in check.values()] or [None]), "rows": check}}
    log("rag S parity:", R["settings"]["rag"]["s_parity"]["identical"], "of", len(check))
    if len(out) < len(items):
        R["notes"].append(f"rag1500 finished {len(out)} of {len(items)} questions: time")
    gc_cuda()
    return out


def gc_cuda():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_and_judge(items, P):
    import random
    global ORDER
    ORDER = list(items)
    random.Random(13).shuffle(ORDER)
    sys.path.insert(0, str(exp / "v3b_2026-11-01"))
    import dama_paper_v3b as B3
    if not B3.Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; return {}
    tmpl = DamaMemory(None, None)
    ROWS = {}
    srv = B3.Srv(CONFIG["reader"], "0,1", 8016, max_len=int(CONFIG["reader_len"]), util=0.92, max_seqs=64)
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; return {}
    try:
        cli = B3.Cli(CONFIG["reader"], 8016, conc=48)
        for arm in ARMS:
            if hours() > CONFIG["reader_by_h"]:
                R["notes"].append(f"{arm} not read: time"); continue
            qs = [it for it in ORDER if it["qid"] in P.get(arm, {})]
            t, got, done_qs = time.time(), [], []
            for k in range(0, len(qs), 96):                       # time check inside the arm: a cut arm reads a random subset
                if hours() > CONFIG["reader_by_h"]:
                    R["notes"].append(f"{arm} stopped at {len(done_qs)} of {len(qs)}: time"); break
                part = qs[k:k + 96]
                g, _, _ = cli([tmpl.messages(it["question"], "assistant", it["date"], P[arm][it["qid"]]) for it in part], max_new=READER_MAX_NEW["assistant"])
                got += g; done_qs += part
            qs = done_qs
            ROWS[arm] = [{"method": arm, "qid": it["qid"], "bench": "lme", "type": it["type"], "abs": it["abs"], "question": it["question"],
                          "gold": it["gold"], "raw": g, "answer": parse_answer(g), "parsed": "ANSWER:" in (g or ""),
                          "input_tokens": P[arm][it["qid"]]["tokens"], "evidence_all": P[arm][it["qid"]]["evidence_all"]}
                         for it, g in zip(qs, got)]
            R["settings"].setdefault("read_minutes", {})[arm] = round((time.time() - t) / 60, 1)
            log(f"read {arm}: {len(qs)} questions in {(time.time() - t) / 60:.1f} min"); write_rows(ROWS); save()
    finally:
        srv.stop()
    judges = {"qwen": B3.JUDGE_ID, "llama": "unsloth/Llama-3.1-8B-Instruct"}
    for jk, model in judges.items():
        if hours() > CONFIG["limit_h"] - 0.25:
            R["notes"].append(f"judge {jk} skipped: time"); continue
        j = B3.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=128)
        if not j.start():
            R["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            jc = B3.Cli(model, 8016, conc=64)
            for rs in ROWS.values():
                B3.Bm.judge(jc, rs)
                for r in rs:
                    r[f"{jk}_label"] = bool(r["qwen_correct"])
        finally:
            j.stop()
    for rs in ROWS.values():
        for r in rs:
            got = [r[f"{jk}_label"] for jk in judges if f"{jk}_label" in r]
            r["correct_mean"] = float(np.mean(got)) if got else None
    R["settings"]["judges"] = judges
    return ROWS


def write_rows(ROWS):
    for arm, rs in ROWS.items():
        with open(OUT / f"sealed_lme_{CONFIG['split']}_{arm}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")


def parity(P):
    """Dress rehearsal only: each arm's packet text against e2e run 3's (SHA-256 prefix). Report only."""
    if not EXPECT:
        return
    out = {}
    for arm in ("ua1500", "rrf1500"):
        got = {q: hashlib.sha256(v["text"].encode()).hexdigest()[:16] for q, v in P.get(arm, {}).items()}
        same = [q for q in got if EXPECT.get(q, {}).get(arm) == got[q]]
        out[arm] = {"identical": len(same), "of": len(got), "differ": [q for q in got if q not in same][:10]}
    R["checks"] = {"run3_packet_parity": out}
    log("parity with run 3:", {a: f"{v['identical']}/{v['of']}" for a, v in out.items()}); save()


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R["env"] = {"device": dev, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__}
    items = data()
    P, info = dama_arms(items, dev)
    with open(OUT / "sealed_lme_info.jsonl", "w") as f:
        for q, v in info.items():
            f.write(json.dumps({"qid": q, **v}) + "\n")
    R["settings"]["dama_minutes"] = round(hours() * 60, 1)
    R["settings"]["per_question_ms"] = {k: round(float(np.percentile([v["per_question_ms"] for v in info.values()], p)), 1) for k, p in (("p50", 50), ("p90", 90))}
    log("dama arms done:", {a: len(v) for a, v in P.items()}, R["settings"]["per_question_ms"]); save()
    parity(P)
    with open(OUT / "sealed_lme_packets.jsonl", "w") as f:       # ids only (the texts are rebuilt from the ids)
        for arm, v in P.items():
            for q, x in v.items():
                f.write(json.dumps({"arm": arm, "qid": q, "ids": x["ids"], "tokens": x["tokens"], "evidence_all": x["evidence_all"]}) + "\n")
    R["settings"]["evidence_all"] = {a: round(float(np.mean([x["evidence_all"] for x in v.values() if x["evidence_all"] is not None])), 4)
                                     for a, v in P.items() if v}
    log("evidence in packet:", R["settings"]["evidence_all"]); save()
    if KAGGLE:
        ROWS = read_and_judge(items, P)
        write_rows(ROWS)
        report(ROWS)
    save()
    log("sealed lme done; errors:", R["errors"] or "none")


def report(ROWS):
    """Per arm accuracy (judge mean and each judge) and paired differences against ua1500 (95% bootstrap, seed 0)."""
    base = {r["qid"]: r for r in ROWS.get("ua1500", [])}
    lines = [f"# DAMA C1/R2 ({CONFIG['reader']}), LongMemEval-S {CONFIG['split']} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
             "| arm | n | correct_mean | qwen | llama | ua1500 minus arm [95%] |", "|---|---|---|---|---|---|"]
    for arm, rs in ROWS.items():
        ok = [r for r in rs if r.get("correct_mean") is not None]
        mean = lambda k: round(100 * float(np.mean([float(r[k]) for r in ok])), 1) if ok and k in ok[0] else None
        d = np.array([base[r["qid"]]["correct_mean"] - r["correct_mean"] for r in ok if r["qid"] in base and base[r["qid"]].get("correct_mean") is not None])
        ci = ""
        if arm != "ua1500" and len(d):
            bt = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
            ci = f"{100 * d.mean():+.1f} [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}] (n {len(d)})"
        lines.append(f"| {arm} | {len(ok)} | {mean('correct_mean')} | {mean('qwen_label')} | {mean('llama_label')} | {ci} |")
    lines += ["", f"- evidence in packet: `{json.dumps(R['settings'].get('evidence_all'))}`",
              f"- per-question packet ms (ua1500): `{json.dumps(R['settings'].get('per_question_ms'))}`",
              f"- parity with run 3: `{json.dumps({a: (v['identical'], v['of']) for a, v in R.get('checks', {}).get('run3_packet_parity', {}).items()})}`",
              f"- read minutes: `{json.dumps(R['settings'].get('read_minutes'))}`", f"- notes: `{json.dumps(R['notes'])}`", f"- errors: `{json.dumps(R['errors'], default=str)[:1500]}`"]
    text = "\n".join(lines) + "\n"
    (OUT / f"RESULTS_SEALED_LME_{CONFIG['split'].upper()}.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise

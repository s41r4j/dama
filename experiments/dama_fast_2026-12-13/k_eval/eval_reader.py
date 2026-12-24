"""DAMA-fast reader gate (Phase 3 speed, CPU tier; built 2026-12-14 from ../dama_sealed_2026-12-03/dama_sealed_lme.py).

LongMemEval-S dev, all 218 questions, one arm: fast1500 = DamaMemory with the DAMA-fast selector (fine-tuned
ColBERT-small + FastNet, CONFIG["fast"] or the fastnet.json found under /kaggle/input), same pool, same 1,500-token packing.
Reader Qwen3.5-9B (P4, assistant style, thinking off), judges Qwen2.5-7B + Llama-3.1-8B, exactly as the sealed dev run, so
its rows pair with ../dama_sealed_2026-12-03/out_lme_dev/sealed_lme_dev_ua1500.jsonl (gate: within 2 points of ua1500).
Dev only: the holdout is not readable here.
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

CONFIG = {"split": "dev", "n_dev": 218, "unseal": "", "limit_h": 8.0, "rag_stop_h": 4.0, "reader_by_h": 6.4, "fast": "",
          "tag": "fast1500"}
SEAL_KEY = "dama-v1-freeze"
_OVR = os.environ.get("DAMA_LMEM_CONFIG") or r'''{"fast": "/kaggle/input/**/dama-fast-ft/cache/fastnet_ft/fastnet.json", "tag": "fast1500"}'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
# dev rehearsal only: {qid: {arm: sha256(packet text)[:16]}} of e2e run 3's packets (ua1500, rrf1500, rag1500); {} for holdout
_EXP = os.environ.get("DAMA_LMEM_EXPECT")
EXPECT = json.loads(Path(_EXP).read_text()) if _EXP else (lambda t: {} if t.startswith("__") else json.loads(t))(r'''__EXPECT__''')
if CONFIG["split"] not in ("dev", "holdout"):
    raise ValueError(CONFIG["split"])
if CONFIG["split"] != "dev":
    raise PermissionError("DAMA-fast gate: dev only")
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_LMEM_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_LMEM_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}
ARMS = (CONFIG["tag"],)


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / f"results_fast_lme_{CONFIG['split']}.json").write_text(json.dumps(R, indent=1, default=str))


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
    """S's questions of CONFIG["split"]: holdout = all 272; dev = N_DEV fixed dev questions (sorted qids, seed 5 sample)."""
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
    elif len(qids) != 272:
        raise ValueError(f"holdout has {len(qids)} questions, not 272")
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
    """The DAMA-fast arm: one index per history, one packet per question (timed: the question part only)."""
    fd = CONFIG["fast"] or "/kaggle/input/**/fastnet.json"
    if "*" in fd:                                              # a glob for the fastnet.json (the shortest hit)
        fd = str(Path(min(glob.glob(fd, recursive=True), key=len)).parent)
    R["settings"]["fast_dir"] = fd
    base = DamaMemory.load(None, device=dev, fast_dir=fd)
    mk = lambda: DamaMemory(base.encode_docs, base.encode_query, None, fast=base.fast)
    w = mk()                                                    # warm-up, untimed
    w.add(turns_of(items[0]["turns"][:80])); w.packet("What did we talk about first?")
    arm, P, info = CONFIG["tag"], {CONFIG["tag"]: {}}, {}
    for k, it in enumerate(items):
        m = mk()
        m.add(turns_of(it["turns"]))
        t = time.perf_counter()
        pk = m.packet(it["question"])
        total = (time.perf_counter() - t) * 1000
        ev = set(it["evidence"])
        P[arm][it["qid"]] = {"text": pk["text"], "ids": pk["ids"], "tokens": pk["tokens"],
                             "evidence_all": (ev <= set(map(base_id, pk["ids"]))) if ev else None}
        info[it["qid"]] = {"lines": len(m.turns), "index_ms": pk["ms"]["index"], "per_question_ms": total - pk["ms"]["index"]}
        del m
        if k % 10 == 0:
            log(f"fast {k + 1}/{len(items)}: lines {info[it['qid']]['lines']}, index {info[it['qid']]['index_ms'] / 1000:.1f} s, "
                f"question {info[it['qid']]['per_question_ms']:.0f} ms"); save()
        if hours() > CONFIG["rag_stop_h"]:
            R["notes"].append(f"fast arm stopped at {k + 1} of {len(items)}: time"); break
    base.fast = None                                            # free the GPU for the reader (vLLM wants 92% of it)
    del base, w, mk
    gc_cuda()
    return P, info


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
    srv = B3.Srv("Qwen/Qwen3.5-9B", "0,1", 8016, max_len=40960, util=0.92, max_seqs=64)
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; return {}
    try:
        cli = B3.Cli("Qwen/Qwen3.5-9B", 8016, conc=48)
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
        with open(OUT / f"fast_lme_{CONFIG['split']}_{arm}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")


def parity(P):
    """Dress rehearsal only: each arm's packet text against e2e run 3's (SHA-256 prefix). Report only."""
    if not EXPECT:
        return
    out = {}
    for arm in ("ua1500", "rrf1500", "rag1500"):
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
    with open(OUT / "fast_lme_info.jsonl", "w") as f:
        for q, v in info.items():
            f.write(json.dumps({"qid": q, **v}) + "\n")
    R["settings"]["dama_minutes"] = round(hours() * 60, 1)
    R["settings"]["per_question_ms"] = {k: round(float(np.percentile([v["per_question_ms"] for v in info.values()], p)), 1) for k, p in (("p50", 50), ("p90", 90))}
    log("dama arms done:", {a: len(v) for a, v in P.items()}, R["settings"]["per_question_ms"]); save()
    with open(OUT / "fast_lme_packets.jsonl", "w") as f:       # ids only (the texts are rebuilt from the ids)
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
    log("fast lme done; errors:", R["errors"] or "none")


def report(ROWS):
    """Per arm accuracy (judge mean and each judge) and paired differences against ua1500 (95% bootstrap, seed 0)."""
    base = {r["qid"]: r for r in ROWS.get("ua1500", [])}
    lines = [f"# DAMA-fast reader gate, LongMemEval-S {CONFIG['split']} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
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
    (OUT / f"RESULTS_FAST_LME_{CONFIG['split'].upper()}.md").write_text(text)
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

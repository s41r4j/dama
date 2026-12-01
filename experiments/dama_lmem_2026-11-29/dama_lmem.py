"""DAMA on LongMemEval-M dev (2026-11-29): the 218 dev questions over their ~500-session M histories (README rules).

Arms ua1500 (DamaMemory + synth_ua), rrf1500 (the same pool, no selector), rag1500 (Qwen3-Embedding-0.6B over every
turn, as e2e run 3). Reader Qwen3.5-9B (P4, assistant style), judges Qwen2.5-7B + Llama-3.1-8B (benchmark prompts).
Local dry run (no /kaggle): DAMA_LMEM_M / DAMA_LMEM_S paths, DAMA_LMEM_N questions, CPU, no reader or judges.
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

CONFIG = {"limit_h": 11.0, "rag_stop_h": 8.5, "reader_by_h": 9.6, "rag_id": "Qwen/Qwen3-Embedding-0.6B"}
_OVR = os.environ.get("DAMA_LMEM_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
RAG_EXPECT = json.loads(r'''__RAGEXP__''') if not os.environ.get("DAMA_LMEM_RAGEXP") else json.loads(Path(os.environ["DAMA_LMEM_RAGEXP"]).read_text())
DEV = json.loads(r'''__DEV__''') if not os.environ.get("DAMA_LMEM_DEV") else json.loads(Path(os.environ["DAMA_LMEM_DEV"]).read_text())
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_LMEM_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_LMEM_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}
M_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json"
ARMS = ("ua1500", "rrf1500", "rag1500")


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / "results_lmem.json").write_text(json.dumps(R, indent=1, default=str))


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
    """Rules 0-1: S's dev split and items, M's items for the same questions, field checks, leakage audit."""
    s_path, m_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json"), fetch("DAMA_LMEM_M", M_URL, "longmemeval_m_cleaned.json")
    R["settings"]["sha256"] = {"s": sha256(s_path), "m": sha256(m_path)}
    meta = L.lme_splits(s_path)
    dev_s = {m["qid"] for m in meta if m["split"] == "dev"}
    if dev_s != set(DEV) and KAGGLE:
        raise ValueError(f"S dev split differs from the 218 qids of run 3: {len(dev_s ^ set(DEV))}")
    want = [q for q in DEV if q in dev_s][:int(os.environ.get("DAMA_LMEM_N", 10**9))]
    s_items = {it["qid"]: it for it in L.load_lme(s_path, want=("dev",), meta=meta) if it["qid"] in want}
    mmeta = [{"qid": q, "split": "dev", "l12_split": None, "answers": next(m["answers"] for m in meta if m["qid"] == q)} for q in want]
    t = time.time()
    m_items = L.load_lme(m_path, want=("dev",), meta=mmeta)
    log(f"M parsed in {(time.time() - t) / 60:.1f} min: {len(m_items)} items")
    keep, bad, date_diff = [], [], []
    for it in m_items:
        s = s_items.get(it["qid"])
        if s is None or any(s[k] != it[k] for k in ("question", "gold", "type")):      # rule 0's fields (m1 also compared date)
            bad.append(it["qid"]); continue
        if s["date"] != it["date"]:
            date_diff.append((it["qid"], s["date"], it["date"]))
        keep.append(it)
    hold_ans = {a for m in meta if m["split"] == "holdout" for a in m["answers"]}
    m_sess = {t["session"] for it in keep for t in it["turns"]}
    s_sess = {t["session"] for it in s_items.values() for t in it["turns"]}
    R["settings"]["data"] = {
        "questions": len(keep), "field_mismatch_dropped": bad,
        "question_date_differs": len(date_diff), "question_date_day_differs": sum(a[:10] != b[:10] for _, a, b in date_diff),
        "question_date_examples": date_diff[:5],
        "turns_m": {"median": int(np.median([len(i["turns"]) for i in keep])), "min": min(len(i["turns"]) for i in keep), "max": max(len(i["turns"]) for i in keep)},
        "turns_s": {"median": int(np.median([len(i["turns"]) for i in s_items.values()]))},
        "evidence_turns_equal_to_s": sum(sorted(it["evidence"]) == sorted(s_items[it["qid"]]["evidence"]) for it in keep),
        "leak_holdout_questions_with_answer_session_in_m_dev_histories": sum(1 for m in meta if m["split"] == "holdout" and set(m["answers"]) & m_sess),
        "leak_same_audit_on_s_dev_histories": sum(1 for m in meta if m["split"] == "holdout" and set(m["answers"]) & s_sess),
        "holdout_answer_sessions": len(hold_ans)}
    log("data:", R["settings"]["data"]); save()
    return keep, [s_items[q] for q in RAG_EXPECT if q in s_items]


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
    P, info = {"ua1500": {}, "rrf1500": {}}, {}
    for k, it in enumerate(items):
        m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
        m.add(turns_of(it["turns"]))
        by = {t["dia"]: t for t in m.turns}
        t = time.perf_counter()
        ua = m.packet(it["question"])
        total = (time.perf_counter() - t) * 1000
        m.selector = None
        rrf = m.packet(it["question"])
        ev = set(it["evidence"])
        for arm, pk in (("ua1500", ua), ("rrf1500", rrf)):
            P[arm][it["qid"]] = {"text": pk["text"], "ids": pk["ids"], "tokens": pk["tokens"],
                                 "evidence_all": (ev <= set(map(base_id, pk["ids"]))) if ev else None}
        info[it["qid"]] = {"lines": len(m.turns), "history_tokens": sum(ntok(render(t)) + 1 for t in m.turns),
                           "index_ms": ua["ms"]["index"], "per_question_ms": total - ua["ms"]["index"], "evidence_p": ua["evidence_p"]}
        del m, by
        if k % 10 == 0:
            log(f"dama {k + 1}/{len(items)}: lines {info[it['qid']]['lines']}, index {info[it['qid']]['index_ms'] / 1000:.1f} s, "
                f"question {info[it['qid']]['per_question_ms']:.0f} ms"); save()
        if hours() > CONFIG["rag_stop_h"]:
            R["notes"].append(f"dama arms stopped at {k + 1} of {len(items)}: time"); break
    base.selector = None
    del base, w
    import gc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return P, info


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
            exp_ids = RAG_EXPECT[it["qid"]]
            bids = [base_id(x) for x in ids]
            check[it["qid"]] = {"identical": bids == exp_ids, "jaccard": round(len(set(bids) & set(exp_ids)) / max(1, len(set(bids) | set(exp_ids))), 3)}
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
    th = [threading.Thread(target=work, args=(d, items[i::len(devs)], s_check if i == 0 else ())) for i, d in enumerate(devs)]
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
            qs = [it for it in items if it["qid"] in P.get(arm, {})]
            msgs = [tmpl.messages(it["question"], "assistant", it["date"], P[arm][it["qid"]]) for it in qs]
            t = time.time()
            got, _, _ = cli(msgs, max_new=READER_MAX_NEW["assistant"])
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
        with open(OUT / f"lmem_{arm}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R["env"] = {"device": dev, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__}
    items, s_check = data()
    P, info = dama_arms(items, dev)
    with open(OUT / "lmem_info.jsonl", "w") as f:
        for q, v in info.items():
            f.write(json.dumps({"qid": q, **v}) + "\n")
    R["settings"]["dama_minutes"] = round(hours() * 60, 1)
    log("dama arms done:", {a: len(v) for a, v in P.items()}); save()
    P["rag1500"] = rag_arm(items, dev, s_check)
    with open(OUT / "lmem_packets.jsonl", "w") as f:            # ids only (the texts are rebuilt from the ids)
        for arm, v in P.items():
            for q, x in v.items():
                f.write(json.dumps({"arm": arm, "qid": q, "ids": x["ids"], "tokens": x["tokens"], "evidence_all": x["evidence_all"]}) + "\n")
    R["settings"]["evidence_all"] = {a: round(float(np.mean([x["evidence_all"] for x in v.values() if x["evidence_all"] is not None])), 4)
                                     for a, v in P.items() if v}
    log("evidence in packet:", R["settings"]["evidence_all"]); save()
    if KAGGLE:
        ROWS = read_and_judge(items, P)
        write_rows(ROWS)
    save()
    log("lmem done; errors:", R["errors"] or "none")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise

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
_OVR = os.environ.get("DAMA_LMEM_CONFIG") or r''''''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
RAG_EXPECT = json.loads(r'''{"1e043500": ["sharegpt_85Y0l0J_365:1", "01bd9def:0", "answer_3e012175:2", "answer_3e012175:3", "answer_3e012175:4", "answer_3e012175:6", "answer_3e012175:8", "2d0d0004:0", "2d0d0004:2", "sharegpt_Clr6oyu_0:2", "sharegpt_Clr6oyu_0:6", "sharegpt_Clr6oyu_0:8", "sharegpt_Clr6oyu_0:10", "sharegpt_Clr6oyu_0:12", "8020d945_2:0", "8020d945_2:8"], "f8c5f88b": ["54e9197a:10", "sharegpt_KRzee18_0:2", "1ede478b:8", "answer_c3567066:2", "answer_c3567066:4", "answer_c3567066:5", "answer_c3567066:6", "answer_c3567066:8", "answer_c3567066:10", "answer_c3567066:11", "15232887_1:10"], "5d3d2817": ["sharegpt_P6UZzFA_9:3", "sharegpt_P6UZzFA_9:7", "e93efd9a_1:2", "answer_235eb6fb:4", "answer_235eb6fb:8", "sharegpt_BKl952A_23:1", "sharegpt_BKl952A_23:9", "ultrachat_86927:7", "4785e1f2_1:8", "e00298a6_1:0", "e00298a6_1:4", "e00298a6_1:6", "f0ecaea5_1:4", "sharegpt_ebWP6Hz_0:0", "sharegpt_ebWP6Hz_0:2"], "3b6f954b": ["4ed9cd1b_1:10", "34590cab_1:0", "answer_94030872:8", "answer_94030872:9", "ultrachat_294369:4", "ultrachat_294369:6", "6d3f5c68_4:0", "6d3f5c68_4:10", "ultrachat_168976:4", "ultrachat_64326:4", "98012b1d_6:0", "98012b1d_6:6", "c271c071:0", "c271c071:4", "c271c071:6", "c271c071:8", "c271c071:10", "c85ef24e_3:0", "c85ef24e_3:6"], "66f24dbb": ["answer_fea2e4d3:1", "answer_fea2e4d3:2", "answer_fea2e4d3:3", "answer_fea2e4d3:4", "answer_fea2e4d3:5", "answer_fea2e4d3:7", "answer_fea2e4d3:8", "answer_fea2e4d3:11", "89452526_2:0", "89452526_2:10"], "21436231": ["answer_1e6d4567:0", "answer_1e6d4567:1", "answer_1e6d4567:2", "answer_1e6d4567:3", "answer_1e6d4567:4", "answer_1e6d4567:6", "answer_1e6d4567:8", "ultrachat_159732:8", "ultrachat_236469:2", "ultrachat_115100:4"], "0862e8bf": ["answer_c6fd8ebd:0", "answer_c6fd8ebd:2", "answer_c6fd8ebd:3", "answer_c6fd8ebd:4", "answer_c6fd8ebd:6", "answer_c6fd8ebd:7", "answer_c6fd8ebd:8", "answer_c6fd8ebd:10", "sharegpt_G8j6c8J_23:5"], "853b0a1d": ["c70f9f9c:0", "c70f9f9c:6", "answer_69811d4a:4", "answer_69811d4a:5", "answer_69811d4a:6", "answer_69811d4a:7", "answer_69811d4a:8", "answer_69811d4a:10", "answer_69811d4a:11"], "a06e4cfe": ["answer_6fe9fb49:0", "answer_6fe9fb49:2", "answer_6fe9fb49:3", "answer_6fe9fb49:4", "answer_6fe9fb49:5", "answer_6fe9fb49:6", "answer_6fe9fb49:8", "answer_6fe9fb49:10"], "25e5aa4f": ["sharegpt_6MPnc5F_9:13", "answer_986de8c3:0", "answer_986de8c3:1", "answer_986de8c3:2", "answer_986de8c3:4", "answer_986de8c3:10", "answer_986de8c3:11", "48f804a3:6", "18807892_4:4", "18807892_4:6", "18807892_4:8"]}''') if not os.environ.get("DAMA_LMEM_RAGEXP") else json.loads(Path(os.environ["DAMA_LMEM_RAGEXP"]).read_text())
DEV = json.loads(r'''["1e043500", "f8c5f88b", "5d3d2817", "3b6f954b", "66f24dbb", "21436231", "0862e8bf", "853b0a1d", "a06e4cfe", "25e5aa4f", "86b68151", "ccb36322", "b320f3f8", "4fd1909e", "8e9d538c", "4100d0a0", "faba32e5", "c14c00dd", "bc8a6e93_abs", "29f2956b_abs", "0a995998", "dd2973ad", "c4a1ceb8", "gpt4_a56e767c", "60bf93ed", "9d25d4e0", "a9f6b44c", "c2ac3c61", "gpt4_2f91af09", "80ec1f4f_abs", "edced276_abs", "8a2466db", "06878be2", "75832dbd", "0edc2aef", "35a27287", "32260d93", "afdc33df", "caf03d32", "54026fce", "6b7dfb22", "09d032c9", "d24813b1", "57f827a0", "505af2f5", "75f70248", "d6233ab6", "a89d7624", "1d4e3b97", "1c0ddc50", "0a34ad58", "cc06de0d", "3fdac837", "27016adc", "77eafa52", "92a0aa75", "60159905", "bc149d6b", "c18a7dc8", "2311e44b_abs", "gpt4_59149c77", "gpt4_fa19884c", "0bc8ad92", "af082822", "gpt4_4929293a", "gpt4_b5700ca9", "gpt4_e072b769", "0db4c65d", "gpt4_7f6b06db", "gpt4_8279ba02", "gpt4_18c2b244", "gpt4_a1b77f9c", "gpt4_7a0daae1", "gpt4_4fc4f797", "gpt4_61e13b3c", "gpt4_45189cb4", "gpt4_8e165409", "gpt4_74aed68e", "bcbe585f", "gpt4_21adecb5", "gpt4_98f46fc6", "eac54adc", "gpt4_a2d1d1f6", "gpt4_85da3956", "gpt4_68e94287", "gpt4_e414231e", "gpt4_e061b84g", "71017277", "b46e15ee", "gpt4_d6585ce9", "gpt4_1e4a8aec", "gpt4_59149c78", "gpt4_e414231f", "gpt4_4929293b", "4dfccbf8", "0bc8ad93", "gpt4_8279ba03", "gpt4_2655b836", "gpt4_2487a7cb", "gpt4_2312f94c", "0bb5a684", "gpt4_385a5000", "bbf86515", "gpt4_5dcc0aab", "f0853d11", "gpt4_6ed717ea", "a3838d2b", "gpt4_65aabe59", "e4e14d04", "gpt4_2c50253f", "dcfa8644", "gpt4_9a159967", "gpt4_d9af6064", "993da5e2", "a3045048", "gpt4_d31cdae3", "b29f3365", "gpt4_213fd887", "gpt4_c27434e8", "982b5123_abs", "6a1eabeb", "6aeb4375", "830ce83f", "852ce960", "945e3d21", "d7c942c3", "71315a70", "89941a93", "ce6d2d27", "9ea5eabc", "07741c44", "a1eacc2a", "184da446", "031748ae", "4d6b87c8", "0f05491a", "08e075c7", "f9e8c073", "41698283", "2698e78f", "b6019101", "45dc21b6", "5a4f22c0", "6071bd76", "e493bb7c", "618f13b2", "72e3ee87", "c4ea545c", "01493427", "6a27ffc2", "2133c1b5", "18bc8abd", "db467c8c", "7a87bd0c", "e61a7584", "1cea1afa", "ed4ddc30", "8fb83627", "b01defab", "22d2cb42", "0e4e4c46", "4b24c848", "7e974930", "603deb26", "59524333", "5831f84d", "eace081b", "affe2881", "50635ada", "e66b632c", "0ddfec37", "f685340e", "cc5ded98", "dfde3500", "69fee5aa", "7401057b", "cf22b7bf", "a2f3aa27", "c7dc5443", "06db6396", "3ba21379", "9bbe84a2", "10e09553", "dad224aa", "ba61f0b9", "42ec0761", "5c40ec5b", "c6853660", "26bdc477", "0977f2af", "6aeb4375_abs", "031748ae_abs", "2698e78f_abs", "2133c1b5_abs", "0ddfec37_abs", "f685340e_abs", "89941a94", "07741c45", "89527b6b", "4c36ccef", "6ae235be", "1903aded", "0e5e2d1a", "fea54f57", "cc539528", "18dcd5a5", "1d4da289", "71a3fd6b", "1568498a", "6222b6eb", "e982271f", "352ab8bd", "a40e080f", "41275add", "4baee567", "c8f1aeed", "eaca4986", "e48988bc"]''') if not os.environ.get("DAMA_LMEM_DEV") else json.loads(Path(os.environ["DAMA_LMEM_DEV"]).read_text())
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
from dama_model.memory import (DamaMemory, PACKET_HEAD, READER_MAX_NEW, ntok, pack, parse_answer, render,  # noqa: E402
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


def turns_of(ts):
    return [{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts]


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
                                 "evidence_all": (ev <= set(pk["ids"])) if ev else None}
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
            turns = it["turns"]
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            exp_ids = RAG_EXPECT[it["qid"]]
            check[it["qid"]] = {"identical": ids == exp_ids, "jaccard": round(len(set(ids) & set(exp_ids)) / max(1, len(set(ids) | set(exp_ids))), 3)}
        for it in part:
            if hours() > CONFIG["rag_stop_h"]:
                return
            turns = it["turns"]
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            by, ev = {t["dia"]: t for t in turns}, set(it["evidence"])
            with lock:
                out[it["qid"]] = {"text": packet_text(by, ids), "ids": ids, "tokens": sum(ntok(render(by[x])) + 1 for x in ids),
                                  "evidence_all": (ev <= set(ids)) if ev else None}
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

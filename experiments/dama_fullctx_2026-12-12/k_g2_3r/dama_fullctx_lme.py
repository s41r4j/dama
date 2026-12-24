"""Goal 1 (docs/ROADMAP.md §0, G0-G2): the same reader on the WHOLE LongMemEval-S history ("full context"), built from
../dama_sealed_2026-12-03/dama_sealed_lme.py on 2026-12-12.

Arm `full`: every turn of the history (Rule R ids), rendered with time notes in date order exactly as DAMA's packet lines,
with the same P4 "assistant" rules, CURRENT DATE and reader settings (Qwen3.5-9B, thinking off, temperature 0). As in every
arm, each turn is cut at v2lib.LME_TURN_CHARS (2,000 chars). Judges Qwen2.5-7B + Llama-3.1-8B, as in the sealed run.
DAMA itself is NOT rerun: its rows are the saved ua1500 rows (dev: out_lme_dev; holdout: out_sealed_lme).

CONFIG: split dev | holdout (holdout only with prereg == "G2", after the G2 rules are written); shard "i/n" takes every n-th
question of the sorted qids from i; probe N > 0 reads only the first N (G0); sample N > 0 first draws N qids at random
(seed 0) and then shards them (G1). conc 1 from G1: G0 at conc 4 queued requests behind ~11-minute prefills, so 3 of 8 hit
the client's 30-minute timeout and came back empty. max_len is vLLM's window (Qwen3.5-9B: 262K
native; 8 of 32 layers full attention, so about 32 KB of KV cache per token).
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CONFIG = {"split": "dev", "n_dev": 218, "prereg": "", "shard": "0/1", "probe": 0, "sample": 0, "part": "", "max_len": 163840, "conc": 1,
          "limit_h": 11.0, "reader_by_h": 9.5}
_OVR = os.environ.get("DAMA_FC_CONFIG") or r'''{"split": "holdout", "prereg": "G2", "shard": "3/7", "conc": 1, "limit_h": 11.5, "reader_by_h": 10.6, "part": "1,2,3/4"}'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
if CONFIG["split"] not in ("dev", "holdout"):
    raise ValueError(CONFIG["split"])
if CONFIG["split"] == "holdout" and CONFIG["prereg"] != "G2":
    raise PermissionError("the holdout full-context arm runs only after the G2 rules are written (CONFIG['prereg'])")
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_FC_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_FC_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}
TAG = (f"fullctx_{CONFIG['split']}_{CONFIG['shard'].replace('/', 'of')}" + (f"_probe{CONFIG['probe']}" if CONFIG["probe"] else "")
       + (f"_sample{CONFIG['sample']}" if CONFIG["sample"] else "")
       + (f"_part{CONFIG['part'].replace('/', 'of').replace(',', '')}" if CONFIG["part"] else ""))


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / f"results_{TAG}.json").write_text(json.dumps(R, indent=1, default=str))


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
    """The split's questions (dev: all 218, as the saved ua1500 dev rows; holdout: all 272), then this shard."""
    s_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json")
    R["settings"]["sha256"] = {"s": sha256(s_path)}
    meta = L.lme_splits(s_path)
    split = CONFIG["split"]
    qids = sorted(m["qid"] for m in meta if m["split"] == split)
    if len(qids) != {"dev": 218, "holdout": 272}[split]:
        raise ValueError(f"{split} has {len(qids)} questions")
    if CONFIG["sample"]:
        import random
        qids = sorted(random.Random(0).sample(qids, int(CONFIG["sample"])))
    i, n = map(int, CONFIG["shard"].split("/"))
    qids = qids[i::n]
    if CONFIG["part"]:                                           # same questions, one shard run split in parts (quota only)
        a, b = CONFIG["part"].split("/")                         # "a/b" or "a,c,.../b": every b-th from a (and c, ...)
        qids = sorted(q for k in a.split(",") for q in qids[int(k)::int(b)])
    if CONFIG["probe"]:
        qids = qids[:int(CONFIG["probe"])]
    want = set(qids)
    items = [it for it in L.load_lme(s_path, want=(split,), meta=meta) if it["qid"] in want]
    if len(items) != len(qids):
        raise ValueError("split mismatch")
    R["settings"]["data"] = {"split": split, "shard": CONFIG["shard"], "part": CONFIG["part"], "sample": CONFIG["sample"], "questions": len(items),
                             "qids_sha": hashlib.sha256(" ".join(qids).encode()).hexdigest()[:16]}
    log("data:", R["settings"]["data"]); save()
    return items


def turns_of(ts):     # Rule R, as in the sealed run
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def full_packets(items):
    P = {}
    for it in items:
        m = DamaMemory(None, None)
        m.add(turns_of(it["turns"]))
        ts = m.turns
        P[it["qid"]] = {"text": PACKET_HEAD + "\n".join(render(t, True) for t in ts), "ids": [t["dia"] for t in ts],
                        "tokens": sum(ntok(render(t)) + 1 for t in ts), "evidence_all": True if it["evidence"] else None}
    tok = [v["tokens"] for v in P.values()]
    R["settings"]["history_tokens"] = {"p50": int(np.median(tok)), "max": int(max(tok)), "chars_max": max(len(v["text"]) for v in P.values())}
    log("full packets:", R["settings"]["history_tokens"]); save()
    return P


def read_and_judge(items, P):
    import random
    order = list(items)
    random.Random(13).shuffle(order)
    sys.path.insert(0, str(exp / "v3b_2026-11-01"))
    import dama_paper_v3b as B3
    if not B3.Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; return []
    tmpl = DamaMemory(None, None)
    srv = B3.Srv("Qwen/Qwen3.5-9B", "0,1", 8016, max_len=int(CONFIG["max_len"]), util=0.95, max_seqs=int(CONFIG["conc"]))
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; return []
    rows, t = [], time.time()
    try:
        cli = B3.Cli("Qwen/Qwen3.5-9B", 8016, conc=int(CONFIG["conc"]))
        step = max(1, int(CONFIG["conc"]) * 2)
        for k in range(0, len(order), step):                     # time check inside the arm: a cut arm reads a random subset
            if hours() > CONFIG["reader_by_h"]:
                R["notes"].append(f"full stopped at {len(rows)} of {len(order)}: time"); break
            part = order[k:k + step]
            t1 = time.time()
            g, _, _ = cli([tmpl.messages(it["question"], "assistant", it["date"], P[it["qid"]]) for it in part], max_new=READER_MAX_NEW["assistant"])
            sec = (time.time() - t1) / len(part)
            for it, x in zip(part, g):
                rows.append({"method": "full", "qid": it["qid"], "bench": "lme", "type": it["type"], "abs": it["abs"], "question": it["question"],
                             "gold": it["gold"], "raw": x, "answer": parse_answer(x), "parsed": "ANSWER:" in (x or ""), "empty": not x,
                             "input_tokens": P[it["qid"]]["tokens"], "evidence_all": P[it["qid"]]["evidence_all"], "sec_per_q": round(sec, 1)})
            log(f"read {len(rows)}/{len(order)}: {sec:.0f} s per question, empty so far {sum(r['empty'] for r in rows)}"); write_rows(rows); save()
    finally:
        srv.stop()
    R["settings"]["read_minutes"] = round((time.time() - t) / 60, 1)
    R["settings"]["sec_per_q"] = round((time.time() - t) / max(1, len(rows)), 1)
    judges = {"qwen": B3.JUDGE_ID, "llama": "unsloth/Llama-3.1-8B-Instruct"}
    for jk, model in judges.items():
        if hours() > CONFIG["limit_h"] - 0.25:
            R["notes"].append(f"judge {jk} skipped: time"); continue
        j = B3.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=128)
        if not j.start():
            R["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            B3.Bm.judge(B3.Cli(model, 8016, conc=64), rows)
            for r in rows:
                r[f"{jk}_label"] = bool(r["qwen_correct"])
        finally:
            j.stop()
    for r in rows:
        got = [r[f"{jk}_label"] for jk in judges if f"{jk}_label" in r]
        r["correct_mean"] = float(np.mean(got)) if got else None
    R["settings"]["judges"] = judges
    return rows


def write_rows(rows):
    with open(OUT / f"{TAG}_full.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    import torch
    R["env"] = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__}
    items = data()
    P = full_packets(items)
    if KAGGLE:
        rows = read_and_judge(items, P)
        write_rows(rows)
        ok = [r for r in rows if r.get("correct_mean") is not None]
        R["settings"]["full_accuracy"] = round(100 * float(np.mean([r["correct_mean"] for r in ok])), 1) if ok else None
        log("full context accuracy:", R["settings"]["full_accuracy"], "n", len(ok), "empty", sum(r["empty"] for r in rows))
    save()
    log("fullctx done; errors:", R["errors"] or "none")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise

"""Pillar 1, speed (docs/ROADMAP.md §0, S0-S1), 2026-12-12: per-stage packet time of the shipped DamaMemory on LongMemEval-S
dev, and faster settings of the SAME selector, each checked for identical packets against the shipped (fp32) packets.

GPU variants (T4): fp32 (shipped), fp16 autocast, fp16 weights (net.half()), fp16 weights + larger batches.
CPU variants (the kernel's own CPU, torch threads = CONFIG["cpu_threads"]): fp32, int8 dynamic quantisation of the Linear
layers. CPU runs a subset (CONFIG["cpu_n"]) because fp32 CPU selection takes seconds per question.
Stages (DamaMemory.lines()["ms"]): embed_query, pool, select, pack; index (building it after new turns) is reported apart:
it runs on the write path, after the reply. Reported per variant: p50 / p95 of read time (embed_query + pool + select +
pack), the stage p50s, and the share of questions whose packet ids equal the shipped packet's. No reader, no judge.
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

CONFIG = {"n": 218, "cpu_n": 20, "cpu_threads": 4, "limit_h": 3.0, "caps": [7000, 4000, 2000]}
_OVR = os.environ.get("DAMA_SP_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_SP_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_SP_OUT", "out_local"))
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
    (OUT / "results_speed.json").write_text(json.dumps(R, indent=1, default=str))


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
from dama_model.selector import SelectorModel           # noqa: E402
import torch                                             # noqa: E402


def fetch(env, url, name):
    p = Path(os.environ.get(env, f"/tmp/{name}"))
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return p


def data():
    s_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json")
    meta = L.lme_splits(s_path)
    qids = sorted(m["qid"] for m in meta if m["split"] == "dev")[:int(CONFIG["n"])]
    want = set(qids)
    items = [it for it in L.load_lme(s_path, want=("dev",), meta=meta) if it["qid"] in want]
    log("data:", len(items)); return items


def turns_of(ts):     # Rule R, as in the sealed run
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def variants(sel_dir, device):
    """name -> selector callable (items -> (probs, window probs)), all built from the same saved weights."""
    out = {}
    m32 = SelectorModel.load(sel_dir, device=device)
    out["fp32"] = lambda items, m=m32: m.score_many(items, with_window=True)
    if device == "cuda":
        def autocast(items, m=m32):
            with torch.autocast("cuda", dtype=torch.float16):
                return m.score_many(items, with_window=True)
        out["fp16_autocast"] = autocast
        m16 = SelectorModel.load(sel_dir, device=device); m16.net.encoder.half()      # heads stay fp32
        out["fp16_weights"] = lambda items, m=m16: m.score_many(items, with_window=True)
        out["fp16_weights_bt64k"] = lambda items, m=m16: m.score_many(items, batch_tokens=65536, with_window=True)
        R["settings"]["attn_implementation"] = getattr(m16.net.encoder.config, "_attn_implementation", None)
    else:
        eng = [e for e in ("x86", "fbgemm", "qnnpack") if e in torch.backends.quantized.supported_engines]
        if eng:
            torch.backends.quantized.engine = eng[0]
            mq = SelectorModel.load(sel_dir, device="cpu")
            mq.net = torch.ao.quantization.quantize_dynamic(mq.net, {torch.nn.Linear}, dtype=torch.qint8)
            out["int8_dynamic"] = lambda items, m=mq: m.score_many(items, with_window=True)
            R["settings"]["quant_engine"] = eng[0]
        else:
            R["notes"].append("no quantized engine: int8 skipped")
    return out


def bench(items, device, sel_dir):
    base = DamaMemory.load(None, device=device)            # bge-small for the pool; selectors set per variant
    V = variants(sel_dir, device)
    w = DamaMemory(base.encode_docs, base.encode_query, None)
    w.add(turns_of(items[0]["turns"][:120]))
    for f in V.values():                                   # warm-up, untimed
        w.selector = f; w.lines(["What did we talk about first?"])
    caps = {k: None for k in V}
    if "fp16_weights" in V:
        for c in CONFIG["caps"]:
            V[f"fp16_cap{c}"] = V["fp16_weights"]; caps[f"fp16_cap{c}"] = c
    rows = {k: [] for k in V}
    for i, it in enumerate(items):
        m = DamaMemory(base.encode_docs, base.encode_query, None)
        m.add(turns_of(it["turns"]))
        idx = m.lines([it["question"]])[0]["ms"]["index"]    # builds the index (write path); pool-order read
        ref = None
        ev = set(it["evidence"])
        for k, f in V.items():
            m.selector = f
            m.pool_cap = caps[k] or 14000
            if device == "cuda":
                torch.cuda.synchronize()
            g = m.lines([it["question"]])[0]
            ms = g["ms"]
            read = ms["embed_query"] + ms["pool"] + ms["select"] + ms["pack"]
            ref = g["ids"] if k == "fp32" else ref
            rows[k].append({"qid": it["qid"], "read_ms": read, **{s: ms[s] for s in ("embed_query", "pool", "select", "pack")},
                            "index_ms": idx, "lines": len(m.turns), "read_lines": g["read"], "same": g["ids"] == ref,
                            "evidence_all": (ev <= {base_id(d) for d in g["ids"]}) if ev else None,
                            "ids_sha": hashlib.sha256(" ".join(g["ids"]).encode()).hexdigest()[:12]})
        if i % 20 == 0:
            log(device, i, {k: round(v[-1]["read_ms"]) for k, v in rows.items()})
        if hours() > CONFIG["limit_h"]:
            R["notes"].append(f"{device} stopped at {i + 1}: time"); break
    summ = {}
    for k, rs in rows.items():
        a = lambda key, p: round(float(np.percentile([r[key] for r in rs], p)), 1)
        summ[k] = {"n": len(rs), "read_p50": a("read_ms", 50), "read_p95": a("read_ms", 95), "read_max": a("read_ms", 100),
                   "stage_p50": {s: a(s, 50) for s in ("embed_query", "pool", "select", "pack")},
                   "index_p50": a("index_ms", 50), "same_packet": round(float(np.mean([r["same"] for r in rs])), 4),
                   "evidence_all": round(float(np.mean([r["evidence_all"] for r in rs if r["evidence_all"] is not None])), 4)}
    with open(OUT / f"speed_{device}.jsonl", "w") as f:
        for k, rs in rows.items():
            for r in rs:
                f.write(json.dumps({"variant": k, **r}) + "\n")
    return summ


def main():
    sel = os.environ.get("DAMA_LMEM_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
    R["settings"]["selector_dir"] = sel
    items = data()
    R["env"] = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__,
                "cpus": os.cpu_count()}
    if torch.cuda.is_available():
        R["gpu"] = bench(items, "cuda", sel); log("gpu:", json.dumps(R["gpu"])); save()
    torch.set_num_threads(int(CONFIG["cpu_threads"]))
    R["cpu"] = bench(items[:int(CONFIG["cpu_n"])], "cpu", sel); log("cpu:", json.dumps(R["cpu"])); save()
    log("speed done; errors:", R["errors"] or "none")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise

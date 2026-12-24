"""DAMA-fast S3b (2026-12-13), one Kaggle run (T4): fine-tune ColBERT-small to copy the shipped selector, then rebuild
the rows with it, train FastNet on them and score the LongMemEval dev gate.

Why: with the released ColBERT, FastNet reaches 0.78 all-evidence coverage on LME dev (raw MaxSim 0.80) against the
shipped selector's 0.91. The selector's judgement must move into the token vectors themselves.
Steps:
  1. targets: the shipped selector's keep-probabilities on M1 + M6 (anonymousus3r/dama-fast-teacher) + gold evidence
  2. fine-tune both ColBERT sides: listwise KL to the selector's softmax over each question's lines (gold lines,
     its top 16, random others; at most CONFIG["lines"]) + multi-positive cross-entropy on gold lines
  3. rows (pool + MaxSim) for m6, m1, lme_dev with the fine-tuned ColBERT (build_rows.build)
  4. FastNet with and without distillation (train_fast.py), each scored on LME dev
Training data is the generated data only; LME dev is read only for the gate (as in S0).
CONFIG["kind"] "gte" (S3c, 2026-12-14): the same with GTE-ModernColBERT-v1 (zero-shot raw MaxSim 0.845 against the
small model's 0.789 on a third of LME dev); gradient checkpointing, fine-tuning capped at CONFIG["ft_max_h"], rows built
on both GPUs at once.
"""
import glob
import json
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

CONFIG = {"lr": 2e-5, "bq": 4, "lines": 32, "epochs": 1.0, "limit_h": 8.5, "fast_epochs": 4, "scale": 4.0, "device": "cuda",
          "max_examples": 0, "sets": ["lme_dev", "m6", "m1"], "kind": "small", "ft_max_h": 0}
_OVR = os.environ.get("DAMA_FT_CONFIG") or r'''{"kind": "gte", "epochs": 0.5, "ft_max_h": 3.5, "limit_h": 11.0, "lines": 24, "bq": 4}'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_FT_OUT", "out_ft"))
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DAMA_FAST_CACHE", str(OUT / "cache"))
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}

_K = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
ROOT = Path(min(_K, key=len)).parents[1] if _K else Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments" / "dama_fast_2026-12-13"
sys.path.insert(0, str(ROOT / "code" if (ROOT / "code").exists() else ROOT)); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments" / "v2_2026-10-28"))


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / "results_ft.json").write_text(json.dumps(R, indent=1, default=str))


def hours():
    return (time.time() - T0) / 3600


def examples():
    import build_rows as B
    from dama_model.contract import strip_id
    from dama_model.memory import DamaMemory, base_id, render
    tp = {}
    files = sorted(glob.glob("/kaggle/input/**/teacher_*of*.jsonl", recursive=True)) or sorted(glob.glob(os.environ.get("DAMA_TEACHER", "")))
    for p in files:
        for l in open(p):
            x = json.loads(l); tp[x["qid"]] = (x["idx"], x["p"])
    R["settings"]["teacher"] = {"files": len(files), "questions": len(tp)}
    log("teacher targets:", R["settings"]["teacher"])
    texts, ex = {}, []
    for s in ("m6", "m1"):
        hist = {h["hid"]: h for h in map(json.loads, open(B.SETS[s] / "histories.jsonl"))}
        for x in map(json.loads, open(B.SETS[s] / "qa.jsonl")):
            t = tp.get(x["qid"])
            if t is None:
                continue
            h = x["hid"]
            if h not in texts:
                m = DamaMemory(None, None); m.add(B.turns_of(hist[h]["turns"]))
                texts[h] = ([strip_id(render(u)) for u in m.turns], [u["dia"] for u in m.turns])
            dias = texts[h][1]
            ev = set(x["evidence"])
            gold = [i for i, d in enumerate(dias) if d in ev or base_id(d) in ev]
            ex.append({"hid": h, "q": x["question"], "idx": t[0], "p": t[1], "gold": gold})
    log(f"examples: {len(ex)} on {len(texts)} histories")
    return ex, texts


def finetune(ex, texts):
    import numpy as np
    import torch
    from dama_model.fast import ColBERT
    torch.manual_seed(13); random.seed(13)
    dev = CONFIG["device"]
    cb = ColBERT(dev, kind=CONFIG["kind"])
    if CONFIG["kind"] == "gte":
        cb.bert.gradient_checkpointing_enable()
    cb.bert.train(); cb.lin.train()
    scale = torch.nn.Parameter(torch.tensor(float(CONFIG["scale"]), device=dev))
    params = list(cb.bert.parameters()) + list(cb.lin.parameters())
    opt = torch.optim.AdamW([{"params": params, "lr": CONFIG["lr"]}, {"params": [scale], "lr": 1e-3}], weight_decay=0.01)
    tr = [e for e in ex if zlib.crc32(e["hid"].encode()) % 20 != 0]
    if CONFIG["max_examples"]:
        tr = tr[:int(CONFIG["max_examples"])]
    steps = int(CONFIG["epochs"] * len(tr) / CONFIG["bq"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CONFIG["lr"], 1e-3], total_steps=steps, pct_start=0.05)
    amp = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    log(f"fine-tune: {len(tr)} examples, {steps} steps")
    order = tr[:]; random.shuffle(order)
    t0, losses = time.time(), []
    for st in range(steps):
        if hours() > CONFIG["limit_h"] - 3.0 or (CONFIG["ft_max_h"] and (time.time() - t0) / 3600 > CONFIG["ft_max_h"]):
            R["notes"].append(f"fine-tune stopped at step {st} of {steps}: time"); break
        i0 = (st * CONFIG["bq"]) % len(order)
        batch = order[i0:i0 + CONFIG["bq"]]
        lines, owners, tl, gl = [], [], [], []
        for b, e in enumerate(batch):
            pmap = dict(zip(e["idx"], e["p"]))
            top = sorted(e["idx"], key=lambda i: -pmap[i])[:16]
            pick = list(dict.fromkeys(e["gold"] + top))
            rest = [i for i in e["idx"] if i not in set(pick)]
            random.shuffle(rest)
            pick = (pick + rest)[:CONFIG["lines"]]
            for i in pick:
                lines.append(texts[e["hid"]][0][i]); owners.append(b)
                tl.append(pmap.get(i, 0.98 if i in e["gold"] else 1e-3)); gl.append(int(i in e["gold"]))
        qi, qa = cb.q_batch([e["q"] for e in batch])
        di, da, _ = cb.d_batch(lines)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            Q = cb.forward(qi, qa)                                  # (bq, 32, dim)
            D = cb.forward(di, da)                                  # (n, T, 96)
        own = torch.tensor(owners, device=dev)
        sim = torch.einsum("nqd,ntd->nqt", Q.float()[own], D.float())
        sim = sim.masked_fill(da.to(dev)[:, None, :] == 0, -1e4)
        s = sim.max(-1).values.sum(-1) / 32 * scale                 # (n,)
        t = torch.logit(torch.tensor(tl, device=dev).clamp(1e-4, 1 - 1e-4))
        g = torch.tensor(gl, device=dev, dtype=torch.bool)
        loss = 0
        for b in range(len(batch)):
            m = own == b
            loss = loss + torch.nn.functional.kl_div(torch.log_softmax(s[m], 0), torch.softmax(t[m], 0), reduction="sum")
            if g[m].any():
                loss = loss + 0.5 * (torch.logsumexp(s[m], 0) - torch.logsumexp(s[m][g[m]], 0))
        loss = loss / len(batch)
        opt.zero_grad(); amp.scale(loss).backward(); amp.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0); amp.step(opt); amp.update(); sched.step()
        losses.append(float(loss))
        if (st + 1) % 500 == 0:
            log(f"step {st + 1}/{steps} loss {np.mean(losses[-500:]):.4f} scale {float(scale):.2f} {(time.time() - t0) / 60:.1f} min")
    cb.bert.eval(); cb.lin.eval()
    cb.save(OUT / "colbert_ft")
    R["settings"]["finetune"] = {"steps": len(losses), "loss_first": float(np.mean(losses[:200])), "loss_last": float(np.mean(losses[-200:])),
                                 "scale": float(scale), "minutes": round((time.time() - t0) / 60, 1)}
    log("fine-tune done:", R["settings"]["finetune"]); save()


def main():
    ex, texts = examples()
    if not ex:
        R["errors"]["teacher"] = "no teacher targets found"; save(); return
    finetune(ex, texts)
    del ex, texts
    import torch
    torch.cuda.empty_cache()
    import build_rows as B
    from dama_model.fast import ColBERT
    os.environ["DAMA_COLBERT_KIND"] = CONFIG["kind"]

    def rows_on(device, sets):
        cb = ColBERT(device, OUT / "colbert_ft")
        for s in sets:
            if hours() > CONFIG["limit_h"] - 1.2:
                R["notes"].append(f"rows {s} skipped: time"); continue
            try:
                t = time.time(); d = B.build(s, device, limit=int(CONFIG.get("rows_limit", 0)), cb=cb)
                R["settings"][f"rows_{s}"] = {"rows": len(d["rows"]), "minutes": round((time.time() - t) / 60, 1), "device": device}
                log(f"rows {s}:", R["settings"][f"rows_{s}"]); save(); del d
            except Exception:
                import traceback
                R["errors"][f"rows_{s}"] = traceback.format_exc()[-2000:]; log("ERROR rows", s, R["errors"][f"rows_{s}"]); save()

    sets = list(CONFIG["sets"])
    if CONFIG["device"] == "cuda" and torch.cuda.device_count() > 1:       # two GPUs: m6 on the second, the rest on the first
        import threading
        b = [x for x in sets if x == "m6"]; a = [x for x in sets if x != "m6"]
        th = threading.Thread(target=rows_on, args=("cuda:1", b)); th.start()
        rows_on("cuda:0", a); th.join()
    else:
        rows_on(CONFIG["device"], sets)
    sets = ",".join(s for s in ("m1", "m6") if (Path(os.environ["DAMA_FAST_CACHE"]) / f"{s}.pkl").exists())
    teach = str(Path(sorted(glob.glob("/kaggle/input/**/teacher_0of*.jsonl", recursive=True))[0]).parent / "teacher_*of*.jsonl") if KAGGLE else os.environ.get("DAMA_TEACHER", "")
    for tag, extra in (("ft_distill", ["--teacher", teach, "--distill", "1.0"]), ("ft", [])):
        if hours() > CONFIG["limit_h"] - 0.4:
            R["notes"].append(f"{tag} skipped: time"); continue
        cmd = [sys.executable, str(HERE / "train_fast.py"), "--device", CONFIG["device"], "--tag", tag, "--sets", sets,
               "--epochs", str(CONFIG["fast_epochs"]), *extra]
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        res = Path(os.environ["DAMA_FAST_CACHE"]) / f"train_{tag}.json"
        R["settings"][tag] = json.loads(res.read_text()) if res.exists() else {"rc": rc}
        d = Path(os.environ["DAMA_FAST_CACHE"]) / f"fastnet_{tag}"
        if d.exists():
            import shutil
            shutil.copytree(OUT / "colbert_ft", d / "colbert", dirs_exist_ok=True)
        log(tag, json.dumps(R["settings"][tag].get("fast")), json.dumps(R["settings"][tag].get("baselines"))); save()
    for s in ("m1", "m6"):                                          # big; the models and results are what is kept
        p = Path(os.environ["DAMA_FAST_CACHE"]) / f"{s}.pkl"
        if p.exists():
            p.unlink()
    log("ft done; errors:", R["errors"] or "none"); save()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"]); save()
        raise

"""Carbon 4 T4x2 v2 validation: fixed GTE ft_colbert (350 steps), parallel lme_dev + m6 build_rows,
train_fast --sets m6 --win-head 1, win_head AUROC, pool_factor=2 compression/coverage, and e2e_24 ablations.
"""
import gc
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
OUT = Path("/kaggle/working") if KAGGLE else Path("out_carbon4_val_v2")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["DAMA_FAST_CACHE"] = str(CACHE)
T0 = time.time()

hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
ROOT = Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[3]
CODE = ROOT / "code" if (ROOT / "code").exists() else ROOT
HERE = ROOT / "experiments" / "dama_fast_2026-12-13"
for p in (CODE, HERE, ROOT / "experiments" / "v2_2026-10-28"):
    sys.path.insert(0, str(p))

R = {
    "env": {},
    "finetune": {},
    "rows": {},
    "train_fast": {},
    "ablations": {},
    "errors": {},
    "notes": [],
}


def hours():
    return (time.time() - T0) / 3600


def save():
    (OUT / "results_val.json").write_text(json.dumps(R, indent=1, default=str))


def log(*a):
    msg = f"[{(time.time() - T0) / 60:6.2f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def auroc(labels, scores):
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return round(float(wins / (len(pos) * len(neg))), 4)


# ------------------------------------------------------------------ Phase 0: Env
try:
    import transformers
    ngpu = torch.cuda.device_count()
    R["env"] = {
        "root": str(ROOT),
        "code": str(CODE),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_count": ngpu,
        "gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)],
    }
    log("ENV:", json.dumps(R["env"]))
except Exception:
    R["errors"]["phase0"] = traceback.format_exc()[-2500:]
    log("ERROR phase0:", R["errors"]["phase0"])
save()


# ------------------------------------------------------------------ Phase 1: Fixed GTE ColBERT fine-tune (350 steps)
try:
    import ft_colbert as FT

    FT.CONFIG.update({
        "kind": "gte",
        "device": "cuda",
        "max_examples": 1400,
        "epochs": 1.0,
        "bq": 4,
        "lines": 24,
        "grad_ckpt": True,
        "ft_max_h": 0.28,
        "limit_h": 1.15,
        "rows_reserve_h": 0.70,
        "fast_epochs": 4,
        "sets": ["lme_dev", "m6"],
    })
    ex, texts = FT.examples()
    R["finetune"]["teacher"] = FT.R["settings"].get("teacher")
    R["finetune"]["n_examples"] = len(ex)
    FT.finetune(ex, texts)
    R["finetune"]["result"] = FT.R["settings"].get("finetune")
    R["finetune"]["notes"] = FT.R.get("notes")
    del ex, texts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log("FINETUNE DONE:", json.dumps(R["finetune"]["result"]))
except Exception:
    R["errors"]["finetune"] = traceback.format_exc()[-3000:]
    log("ERROR finetune:", R["errors"]["finetune"])
save()


# ------------------------------------------------------------------ Phase 2: Parallel build_rows on T4x2 (lme_dev + m6)
try:
    import build_rows as B
    from dama_model.fast import ColBERT

    os.environ["DAMA_COLBERT_KIND"] = "gte"

    def build_one(name, dev_name):
        try:
            t = time.time()
            cb = ColBERT(dev_name, OUT / "colbert_ft", kind="gte")
            d = B.build(name, dev_name, cb=cb)
            R["rows"][name] = {"rows": len(d["rows"]), "minutes": round((time.time() - t) / 60, 2), "device": dev_name}
            log(f"rows {name}:", json.dumps(R["rows"][name]))
            del d, cb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            R["errors"][f"rows_{name}"] = traceback.format_exc()[-2500:]
            log(f"ERROR rows_{name}:", R["errors"][f"rows_{name}"])

    if torch.cuda.device_count() > 1:
        th = threading.Thread(target=build_one, args=("m6", "cuda:1"))
        th.start()
        build_one("lme_dev", "cuda:0")
        th.join()
    else:
        build_one("lme_dev", "cuda:0")
        build_one("m6", "cuda:0")
except Exception:
    R["errors"]["rows_main"] = traceback.format_exc()[-2500:]
    log("ERROR rows_main:", R["errors"]["rows_main"])
save()


# ------------------------------------------------------------------ Phase 3: train_fast (--sets m6 --win-head 1)
try:
    tf_hits = sorted(glob.glob("/kaggle/input/**/teacher_0of*.jsonl", recursive=True))
    teach = str(Path(tf_hits[0]).parent / "teacher_*of*.jsonl") if tf_hits else os.environ.get("DAMA_TEACHER", "")
    for tag, extra in (("ft_distill", ["--teacher", teach, "--distill", "1.0"]), ("ft", [])):
        if hours() > 1.10:
            R["notes"].append(f"{tag} skipped: time ({hours():.2f} h)")
            continue
        cmd = [
            sys.executable, str(HERE / "train_fast.py"),
            "--device", "cuda", "--tag", tag, "--sets", "m6",
            "--epochs", "4", "--win-head", "1", *extra,
        ]
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        res_p = CACHE / f"train_{tag}.json"
        R["train_fast"][tag] = json.loads(res_p.read_text()) if res_p.exists() else {"rc": rc}
        log(f"TRAIN {tag}:", json.dumps(R["train_fast"][tag].get("fast")), json.dumps(R["train_fast"][tag].get("baselines")))
    dist_dir = CACHE / "fastnet_ft_distill"
    if (OUT / "colbert_ft").exists() and dist_dir.exists():
        shutil.copytree(OUT / "colbert_ft", dist_dir / "colbert", dirs_exist_ok=True)
except Exception:
    R["errors"]["train_fast"] = traceback.format_exc()[-2500:]
    log("ERROR train_fast:", R["errors"]["train_fast"])
save()


# ------------------------------------------------------------------ Phase 4: LME dev ablations (if within 1.10 h cap)
try:
    if hours() >= 1.10:
        R["notes"].append(f"ablations skipped: time ({hours():.2f} h)")
    else:
        import build_rows as B
        import train_fast as TF
        from dama_model.contract import strip_id
        from dama_model.fast import ColBERT, FastSelector, batch_tensors, maxsim
        from dama_model.memory import DamaMemory, base_id, render

        dev_pkl = pickle.loads((CACHE / "lme_dev.pkl").read_bytes())
        dev_rows, dev_means = dev_pkl["rows"], dev_pkl["line_means"]
        dist_dir = CACHE / "fastnet_ft_distill"
        sel = FastSelector.load(dist_dir, device="cuda")

        # 4.1 win_head AUROC over all 218 LME dev rows
        try:
            win_probs, win_labels = [], []
            sel.net.eval()
            with torch.no_grad():
                for s in range(0, len(dev_rows), 32):
                    part = dev_rows[s:s + 32]
                    Fe, S, I, C, K, _, M = batch_tensors(part, "cuda", dev_means)
                    _, wlg = sel.net(Fe, S, I, C, K, M, return_win=True)
                    win_probs.extend(torch.sigmoid(wlg).float().cpu().numpy().tolist())
                    for r in part:
                        win_labels.append(1 if (r["evidence"] and r["missing"] == 0) else 0)
            arr_p = np.asarray(win_probs, dtype=np.float64)
            arr_y = np.asarray(win_labels, dtype=np.int32)
            R["ablations"]["win_head"] = {
                "n": len(dev_rows),
                "n_pos": int((arr_y == 1).sum()),
                "n_neg": int((arr_y == 0).sum()),
                "mean_p_pos": round(float(arr_p[arr_y == 1].mean()), 4) if (arr_y == 1).any() else None,
                "mean_p_neg": round(float(arr_p[arr_y == 0].mean()), 4) if (arr_y == 0).any() else None,
                "auroc": auroc(arr_y, arr_p),
            }
            log("ABL 4.1 win_head:", json.dumps(R["ablations"]["win_head"]))
        except Exception:
            R["errors"]["abl_win_head"] = traceback.format_exc()[-2000:]
            log("ERROR abl_win_head:", R["errors"]["abl_win_head"])
        save()

        # 4.2 pool_factor=2 (2x adjacent token pooling) on first 40 LME dev rows
        try:
            lme_40 = B.groups("lme_dev", 40)
            texts_by_hid = {
                hid: [strip_id(render(t)) for t in B.turns_of(turns)]
                for hid, turns, _ in lme_40
            }
            cb1 = ColBERT("cuda:0", dist_dir / "colbert", kind="gte", pool_factor=1)
            cb2 = ColBERT("cuda:0", dist_dir / "colbert", kind="gte", pool_factor=2)
            rows_40 = [r for r in dev_rows if r["hid"] in texts_by_hid]
            tok1, tok2 = 0, 0
            ms1_cov, ms2_cov, fn1_cov, fn2_cov = [], [], [], []
            sel.net.eval()
            for r in rows_40:
                tx = [texts_by_hid[r["hid"]][int(i)] for i in r["idx"]]
                cq = cb1.queries([r["question"]])
                d1 = cb1.docs(tx)
                d2 = cb2.docs(tx)
                tok1 += sum(len(v) for v in d1)
                tok2 += sum(len(v) for v in d2)
                ms1 = maxsim(cq[0], d1).astype(np.float32)
                ms2 = maxsim(cq[0], d2).astype(np.float32)
                if r["evidence"] and not r["missing"]:
                    ms1_cov.append(TF.covered(r, ms1.sum(1)))
                    ms2_cov.append(TF.covered(r, ms2.sum(1)))
                elif r["evidence"]:
                    ms1_cov.append(False); ms2_cov.append(False)

                def _fn_score(dvs, ms_arr):
                    n_full = len(dev_means[r["hid"]])
                    fake_lm = np.zeros((n_full, cb1.dim), dtype=np.float32)
                    for idx_i, v in zip(r["idx"], dvs):
                        fake_lm[int(idx_i)] = v.astype(np.float32).mean(0) if len(v) else np.zeros(cb1.dim, np.float32)
                    row_cp = {**r, "ms": ms_arr, "qmean": cq[0].mean(0)}
                    Fe, S, I, C, K, _, M = batch_tensors([row_cp], "cuda", {r["hid"]: fake_lm})
                    with torch.no_grad():
                        return sel.net(Fe, S, I, C, K, M)[0].float().cpu().numpy()

                s1 = _fn_score(d1, ms1)
                s2 = _fn_score(d2, ms2)
                if r["evidence"] and not r["missing"]:
                    fn1_cov.append(TF.covered(r, s1))
                    fn2_cov.append(TF.covered(r, s2))
                elif r["evidence"]:
                    fn1_cov.append(False); fn2_cov.append(False)
            R["ablations"]["pool_factor_2"] = {
                "n_q": len(rows_40),
                "tokens_pf1": int(tok1),
                "tokens_pf2": int(tok2),
                "reduction_pct": round(100.0 * (1.0 - tok2 / max(1, tok1)), 2),
                "maxsim_pf1": [round(float(np.mean(ms1_cov)), 4), len(ms1_cov)],
                "maxsim_pf2": [round(float(np.mean(ms2_cov)), 4), len(ms2_cov)],
                "fastnet_pf1": [round(float(np.mean(fn1_cov)), 4), len(fn1_cov)],
                "fastnet_pf2": [round(float(np.mean(fn2_cov)), 4), len(fn2_cov)],
            }
            del cb1, cb2
            torch.cuda.empty_cache()
            log("ABL 4.2 pool_factor_2:", json.dumps(R["ablations"]["pool_factor_2"]))
        except Exception:
            R["errors"]["abl_pool_factor"] = traceback.format_exc()[-2000:]
            log("ERROR abl_pool_factor:", R["errors"]["abl_pool_factor"])
        save()

        # 4.3 e2e_24 ablations using fine-tuned fastnet_ft_distill checkpoint
        try:
            lme_24 = B.groups("lme_dev", 24)
            base_u = DamaMemory.load(fast_dir=dist_dir, device="cuda", unified_dense=True, adaptive_dense_k=True)
            base_bge = DamaMemory.load(fast_dir=dist_dir, device="cuda", unified_dense=False)

            def _eval_mode(base_mem, *, unified: bool, adapt_k: bool, prune: bool):
                pool_ok, pkt_ok, total_ms, read_ms, idx_ms, tok_list = [], [], [], [], [], []
                for hid, turns, qs in lme_24:
                    ts = B.turns_of(turns)
                    m = DamaMemory(
                        base_mem.encode_docs, base_mem.encode_query, None,
                        fast=base_mem.fast, unified_dense=unified, adaptive_dense_k=adapt_k, prune_turns=prune,
                    )
                    m.add(ts)
                    for _, q, ev, _ in qs:
                        t_read = time.perf_counter()
                        pk = m.packet(q, style="assistant")
                        total_ms.append((time.perf_counter() - t_read) * 1000)
                        st = pk["ms"]
                        idx_ms.append(float(st["index"]))
                        read_ms.append(float(st["embed_query"] + st["pool"] + st["select"] + st["pack"]))
                        tok_list.append(int(pk["tokens"]))
                        if not ev:
                            continue
                        ev_set = set(ev)
                        with m._lock:
                            qv = m.encode_query([q])
                            idx, _, _ = m._reader.pool(q, np.asarray(qv[0], dtype=np.float32))
                            pool_dias = {m._turns[int(i)]["dia"] for i in idx} | {base_id(m._turns[int(i)]["dia"]) for i in idx}
                        pkt_dias = set(pk["ids"]) | {base_id(d) for d in pk["ids"]}
                        pool_ok.append(all(e in pool_dias for e in ev_set))
                        pkt_ok.append(all(e in pkt_dias for e in ev_set))
                return {
                    "n_q": len(lme_24),
                    "n_eval": len(pkt_ok),
                    "pool_recall": round(float(np.mean(pool_ok)), 4) if pool_ok else None,
                    "packet_cov": round(float(np.mean(pkt_ok)), 4) if pkt_ok else None,
                    "mean_tokens": round(float(np.mean(tok_list)), 1) if tok_list else None,
                    "mean_index_ms": round(float(np.mean(idx_ms)), 1) if idx_ms else None,
                    "read_p50_ms": round(float(np.percentile(read_ms, 50)), 2) if read_ms else None,
                    "read_p95_ms": round(float(np.percentile(read_ms, 95)), 2) if read_ms else None,
                    "total_p50_ms": round(float(np.percentile(total_ms, 50)), 2) if total_ms else None,
                }

            R["ablations"]["e2e_24"] = {
                "bge_dama_fast": _eval_mode(base_bge, unified=False, adapt_k=False, prune=False),
                "unified_adapt_k": _eval_mode(base_u, unified=True, adapt_k=True, prune=False),
                "unified_adapt_k_prune": _eval_mode(base_u, unified=True, adapt_k=True, prune=True),
            }
            log("ABL 4.3 e2e_24:", json.dumps(R["ablations"]["e2e_24"]))
        except Exception:
            R["errors"]["abl_e2e"] = traceback.format_exc()[-2500:]
            log("ERROR abl_e2e:", R["errors"]["abl_e2e"])
except Exception:
    R["errors"]["ablations_main"] = traceback.format_exc()[-2500:]
    log("ERROR ablations_main:", R["errors"]["ablations_main"])
save()

# ------------------------------------------------------------------ Cleanup bulky pkl caches & duplicate ColBERT dirs
for pkl in (CACHE / "m6.pkl", CACHE / "lme_dev.pkl"):
    pkl.unlink(missing_ok=True)
if (CACHE / "fastnet_ft_distill" / "colbert").exists() and (OUT / "colbert_ft").exists():
    shutil.rmtree(OUT / "colbert_ft", ignore_errors=True)
save()
log(f"VALIDATION V2 COMPLETE in {hours() * 60:.1f} min; errors:", list(R["errors"].keys()) or "none")

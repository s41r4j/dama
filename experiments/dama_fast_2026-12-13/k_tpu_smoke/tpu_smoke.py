"""Kaggle TPU smoke test for Carbon 4 DAMA-fast & core fixes (anonymousus3r/dama-tpu-smoke)."""
import gc
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("out_tpu_smoke")
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DAMA_FAST_CACHE", str(OUT / "cache"))
T0 = time.time()
R = {"env": {}, "tests": {}, "finetune": {}, "build_rows_lme_dev": {}, "post_checks": {}, "errors": {}, "notes": []}


def save():
    (OUT / "results_smoke.json").write_text(json.dumps(R, indent=1, default=str))


def log(*a):
    msg = f"[{(time.time() - T0) / 60:6.2f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
ROOT = Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[3]
CODE = ROOT / "code" if (ROOT / "code").exists() else ROOT
for p in (CODE, ROOT / "experiments" / "dama_fast_2026-12-13", ROOT / "experiments" / "v2_2026-10-28"):
    sys.path.insert(0, str(p))
R["env"]["root"] = str(ROOT)
R["env"]["code"] = str(CODE)
save()


# ------------------------------------------------------------------ Phase 1: Environment & TPU check
try:
    import torch
    import transformers
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "transformers": transformers.__version__,
        "cpu_count": os.cpu_count(),
        "PJRT_DEVICE": os.environ.get("PJRT_DEVICE"),
        "TPU_NAME": os.environ.get("TPU_NAME"),
        "KAGGLE_KERNEL_RUN_TYPE": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
        "input_dirs": sorted(str(x) for x in Path("/kaggle/input").glob("*")) if Path("/kaggle/input").exists() else [],
    }
    try:
        import sentence_transformers
        env["sentence_transformers"] = sentence_transformers.__version__
    except Exception as e:
        env["sentence_transformers_err"] = repr(e)
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        env["torch_xla"] = getattr(torch_xla, "__version__", "installed")
        env["xla_device"] = str(xm.xla_device())
    except Exception as e:
        env["torch_xla_err"] = repr(e)
        R["errors"]["torch_xla"] = traceback.format_exc()[-2000:]
    R["env"].update(env)
    log("ENV:", json.dumps(env, default=str))
except Exception:
    R["errors"]["env"] = traceback.format_exc()[-2500:]
    log("ERROR env:", R["errors"]["env"])
save()


# ------------------------------------------------------------------ Phase 2: Package imports & offline pytest
try:
    import dama_model as dm
    from dama_model import ColBERT, DamaHub, DamaMemory, FastNet, FastSelector, FastStore, pack_diverse
    R["tests"]["imports_ok"] = True
    R["tests"]["all_exports"] = list(dm.__all__)
    test_file = CODE / "tests" / "test_carbon_fixes.py"
    if importlib.util.find_spec("pytest") is not None and test_file.exists():
        env_p = {**os.environ, "PYTHONPATH": str(CODE)}
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", str(test_file)],
                              capture_output=True, text=True, env=env_p)
        R["tests"]["pytest_rc"] = proc.returncode
        R["tests"]["pytest_out"] = (proc.stdout + "\n" + proc.stderr).strip()[-2000:]
        log("PYTEST rc=", proc.returncode, "\n" + R["tests"]["pytest_out"])
    else:
        R["notes"].append(f"pytest skipped (spec={importlib.util.find_spec('pytest') is not None}, file={test_file.exists()})")
        log(R["notes"][-1])
except Exception:
    R["errors"]["tests"] = traceback.format_exc()[-2500:]
    log("ERROR tests:", R["errors"]["tests"])
save()


# ------------------------------------------------------------------ Phase 3: GTE-ModernColBERT TPU fine-tune (20 steps)
try:
    import ft_colbert as FT
    FT.CONFIG.update({
        "kind": "gte",
        "device": "tpu",
        "max_examples": 80,
        "epochs": 1.0,
        "bq": 4,
        "lines": 24,
        "grad_ckpt": False,
        "limit_h": 8.5,
    })
    ex, texts = FT.examples()
    R["finetune"]["n_examples"] = len(ex)
    R["finetune"]["n_histories"] = len(texts)
    R["finetune"]["teacher"] = FT.R["settings"].get("teacher")
    try:
        FT.finetune(ex, texts)
        R["finetune"]["grad_ckpt_used"] = False
    except Exception as e:
        msg = str(e).lower()
        if any(tok in msg for tok in ("out of memory", "resource_exhausted", "oom", "memory")):
            R["finetune"]["grad_ckpt_fallback_reason"] = str(e)[-1000:]
            log("OOM with grad_ckpt=False; retrying with grad_ckpt=True:", str(e)[:300])
            gc.collect()
            FT.CONFIG["grad_ckpt"] = True
            FT.finetune(ex, texts)
            R["finetune"]["grad_ckpt_used"] = True
        else:
            raise
    R["finetune"]["result"] = FT.R["settings"].get("finetune")
    R["finetune"]["notes"] = FT.R.get("notes")
    cf = OUT / "colbert_ft" / "colbert.json"
    R["finetune"]["saved_colbert_json"] = json.loads(cf.read_text()) if cf.exists() else None
    R["finetune"]["saved_files"] = sorted(p.name for p in (OUT / "colbert_ft").rglob("*") if p.is_file())
    del ex, texts
    gc.collect()
    log("FINETUNE DONE:", json.dumps(R["finetune"]["result"]))
except Exception:
    R["errors"]["finetune"] = traceback.format_exc()[-3000:]
    log("ERROR finetune:", R["errors"]["finetune"])
save()


# ------------------------------------------------------------------ Phase 4: build_rows lme_dev (limit=16) on TPU
d_lme = None
try:
    import build_rows as B
    import ft_colbert as FT
    from dama_model.fast import ColBERT

    dev_xla, is_tpu = FT.resolve_device("tpu")
    os.environ["DAMA_COLBERT_KIND"] = "gte"
    cb_tpu = ColBERT(dev_xla, OUT / "colbert_ft", kind="gte")
    t_br = time.time()
    d_lme = B.build("lme_dev", "tpu", limit=16, cb=cb_tpu)
    R["build_rows_lme_dev"] = {
        "rows": len(d_lme["rows"]),
        "line_means": len(d_lme["line_means"]),
        "is_tpu": is_tpu,
        "minutes": round((time.time() - t_br) / 60, 3),
    }
    log("BUILD_ROWS DONE:", json.dumps(R["build_rows_lme_dev"]))
except Exception:
    R["errors"]["build_rows"] = traceback.format_exc()[-3000:]
    log("ERROR build_rows:", R["errors"]["build_rows"])
save()


# ------------------------------------------------------------------ Phase 5: Pool factor, unified dense, FastNet win_head, FastStore, DamaMemory
try:
    import numpy as np
    import torch
    import fastlib as FL
    from dama_model.fast import ColBERT, FastSelector, FastStore
    from dama_model.memory import DamaMemory

    cb1 = ColBERT("cpu", OUT / "colbert_ft", kind="gte", pool_factor=1)
    cb2 = ColBERT("cpu", OUT / "colbert_ft", kind="gte", pool_factor=2)
    sample_texts = [
        "Alice moved to Denver last autumn and brews Taiwanese high mountain oolong every morning before work.",
        "Bob enjoys hiking Colorado alpine trails and keeps spare espresso filters in the cabin pantry.",
    ]
    d1 = cb1.docs(sample_texts)
    d2 = cb2.docs(sample_texts)
    eq = cb2.embed_queries(["Where does Alice live?"])
    ed = cb2.embed_docs(sample_texts)

    net = FL.FastNet(d=64, layers=1, heads=2, dim=cb2.dim, win_head=True)
    batch_info = {}
    if d_lme and d_lme["rows"]:
        Fe, S, I, C, K, Y, M = FL.batch_tensors(d_lme["rows"][:4], "cpu", d_lme["line_means"])
        lg, wlg = net(Fe, S, I, C, K, M, return_win=True)
        loss = FL.loss_fn(lg, Y, M, win_logits=wlg)
        loss.backward()
        batch_info = {
            "logits_shape": list(lg.shape),
            "win_shape": list(wlg.shape),
            "loss": round(float(loss.detach()), 4),
        }

    net.eval()
    sel = FastSelector(cb2, net, "cpu")
    mem = DamaMemory(cb2.embed_docs, cb2.embed_queries, None, fast=sel, unified_dense=True)
    mem.add([
        {"session": "1", "date": "2026-01-01", "speaker": "user", "text": sample_texts[0]},
        {"session": "1", "date": "2026-01-02", "speaker": "assistant", "text": sample_texts[1]},
    ])
    pk = mem.packet("What tea does Alice drink?")
    gone = mem.delete(["1:2"])

    R["post_checks"] = {
        "dim": cb2.dim,
        "docs_len_pf1": [int(len(x)) for x in d1],
        "docs_len_pf2": [int(len(x)) for x in d2],
        "embed_queries_shape": list(eq.shape),
        "embed_queries_norm": round(float(np.linalg.norm(eq[0])), 5),
        "embed_docs_shape": list(ed.shape),
        "embed_docs_norm0": round(float(np.linalg.norm(ed[0])), 5),
        "fastnet_train": batch_info,
        "memory_evidence_p": pk.get("evidence_p"),
        "memory_degraded": pk.get("degraded"),
        "memory_ids": pk.get("ids"),
        "deleted": gone,
    }
    log("POST_CHECKS DONE:", json.dumps(R["post_checks"]))
except Exception:
    R["errors"]["post_checks"] = traceback.format_exc()[-3000:]
    log("ERROR post_checks:", R["errors"]["post_checks"])
save()
log("SMOKE COMPLETE; errors:", list(R["errors"].keys()) or "none")

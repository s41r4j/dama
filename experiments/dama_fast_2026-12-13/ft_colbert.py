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
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

CONFIG = {"lr": 2e-5, "bq": 4, "lines": 24, "epochs": 0.5, "fast_epochs": 4, "scale": 4.0, "device": "cuda",
          "max_examples": 0, "sets": ["lme_dev", "m6", "m1"], "train_sets": ["m6", "m1"], "kind": "gte",
          "retrieval": "bge", "pool_factor": 1, "adaptive_dense_k": False, "win_head": 0,
          "stages": ["finetune", "rows", "train"], "limit_h": 0, "ft_max_h": 0, "rows_max_h": 0, "train_max_h": 0,
          "grad_ckpt": True, "train_device": "", "ckpt_every": 500, "resume": True, "keep_cache": True,
          "expect_teacher_q": 0, "expect_train_ex": 0, "extra_sets": {}}
_OVR = os.environ.get("DAMA_FT_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_FT_OUT", "out_ft"))
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DAMA_FAST_CACHE", str(OUT / "cache"))
T0 = time.time()
START = time.monotonic()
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


def write_json(path, value):
    part = path.with_suffix(".part.json")
    part.write_text(json.dumps(value, indent=1, default=str))
    part.replace(path)


def stage_deadline(stage_limit):
    limits = [(START, CONFIG["limit_h"]), (time.monotonic(), CONFIG[stage_limit])]
    return min((start + float(h) * 3600 for start, h in limits if float(h) > 0), default=None)


def time_left(deadline):
    return None if deadline is None else max(0, deadline - time.monotonic())


def resolve_device(spec: str) -> tuple[object, bool]:
    import torch
    if spec == "tpu" or (spec in ("", "auto", "cuda") and not torch.cuda.is_available()
                         and (os.environ.get("PJRT_DEVICE") or os.environ.get("TPU_NAME"))):
        import torch_xla.core.xla_model as xm
        return xm.xla_device(), True
    if spec in ("", "auto"):
        return ("cuda" if torch.cuda.is_available() else "cpu"), False
    return spec, str(spec).startswith("xla")


def teacher_pattern():
    return (os.environ.get("DAMA_TEACHER") or
            ("/kaggle/input/**/teacher_*of*.jsonl" if KAGGLE else ""))


def examples():
    import build_rows as B
    from train_fast import load_teacher
    from dama_model.contract import strip_id
    from dama_model.memory import DamaMemory, base_id, render
    tp, files = load_teacher(teacher_pattern())
    R["settings"]["teacher"] = {"files": len(files), "questions": len(tp)}
    log("teacher targets:", R["settings"]["teacher"])
    texts, ex = {}, []
    if not tp:
        raise RuntimeError("No teacher targets found")
    expected = int(CONFIG["expect_teacher_q"])
    if expected > 0 and len(tp) != expected:
        raise RuntimeError(f"Expected {expected} teacher questions, got {len(tp)}")
    for s in CONFIG["train_sets"]:
        if s == "lme_dev":
            raise ValueError("lme_dev is reserved for evaluation")
        for hid, turns, qs in B.groups(s, 0, CONFIG["extra_sets"]):
            matched = [(q, ev, tp[s, qid]) for qid, q, ev, _ in qs if (s, qid) in tp]
            if not matched:
                continue
            h = (s, hid)
            m = DamaMemory(None, None)
            m.add(B.turns_of(turns))
            texts[h] = [strip_id(render(u)) for u in m.turns]
            dias = [u["dia"] for u in m.turns]
            for q, ev, targets in matched:
                ev = set(ev)
                gold = [i for i, d in enumerate(dias) if d in ev or base_id(d) in ev]
                ex.append({"hid": h, "q": q, "idx": list(targets), "p": list(targets.values()), "gold": gold})
    if not ex:
        raise RuntimeError("No training examples matched the teacher targets")
    log(f"examples: {len(ex)} on {len(texts)} histories")
    return ex, texts


def finetune(ex, texts):
    import numpy as np
    import torch
    from dama_model.fast import ColBERT, colbert_scores
    deadline = stage_deadline("ft_max_h")
    torch.manual_seed(13); random.seed(13); np.random.seed(13)
    dev, is_tpu = resolve_device(CONFIG["device"])
    xm = None
    if is_tpu:
        import torch_xla.core.xla_model as xm
    is_cuda = (not is_tpu) and str(dev).startswith("cuda")
    cb = ColBERT(dev, kind=CONFIG["kind"], pool_factor=1)
    if CONFIG["kind"] == "gte" and CONFIG.get("grad_ckpt", True):
        try:
            cb.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            cb.bert.gradient_checkpointing_enable()
    cb.bert.train(); cb.lin.train()
    scale = torch.nn.Parameter(torch.tensor(float(CONFIG["scale"]), device=dev))
    params = list(cb.bert.parameters()) + list(cb.lin.parameters())
    opt = torch.optim.AdamW([{"params": params, "lr": CONFIG["lr"]}, {"params": [scale], "lr": 1e-3}], weight_decay=0.01)
    tr = [e for e in ex if zlib.crc32(e["hid"][-1].encode() if isinstance(e["hid"], tuple)
                                     else e["hid"].encode()) % 20 != 0]
    if CONFIG["max_examples"]:
        tr = tr[:int(CONFIG["max_examples"])]
    bq, L = int(CONFIG["bq"]), int(CONFIG["lines"])
    expected = int(CONFIG["expect_train_ex"])
    if expected > 0 and len(tr) != expected:
        raise RuntimeError(f"Expected {expected} fine-tune examples, got {len(tr)}")
    steps = int(CONFIG["epochs"] * len(tr) / bq)
    if steps <= 0:
        raise RuntimeError(f"Fine-tuning requires at least one step, got {steps} from {len(tr)} examples")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CONFIG["lr"], 1e-3], total_steps=steps, pct_start=0.05)
    amp = None if is_tpu else torch.amp.GradScaler("cuda", enabled=is_cuda)
    log(f"fine-tune: {len(tr)} examples, {steps} steps, device={dev} (tpu={is_tpu})")
    order = tr[:]
    random.Random(13).shuffle(order)
    dataset = hashlib.sha256()
    for e in tr:
        dataset.update(json.dumps(e, sort_keys=True).encode())
    for h in dict.fromkeys(e["hid"] for e in tr):
        dataset.update(json.dumps((h, texts[h]), ensure_ascii=False).encode())
    key_fields = ("kind", "lr", "bq", "lines", "epochs", "scale", "grad_ckpt")
    config_key = {**{k: CONFIG[k] for k in key_fields}, "steps": steps, "dataset": dataset.hexdigest(),
                  "device_type": str(dev).split(":")[0]}
    ckpt_path = OUT / "ft_ckpt.pt"
    start_step = 0
    if CONFIG["resume"] and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt["config_key"] == config_key:
            cb.bert.load_state_dict(ckpt["bert_state"])
            cb.lin.weight.data.copy_(ckpt["lin_weight"])
            scale.data.copy_(ckpt["scale"])
            opt.load_state_dict(ckpt["opt_state"])
            sched.load_state_dict(ckpt["sched_state"])
            if amp is not None:
                amp.load_state_dict(ckpt["amp_state"])
            random.setstate(ckpt["py_rng"])
            np.random.set_state(ckpt["np_rng"])
            torch.set_rng_state(ckpt["torch_rng"])
            if is_cuda:
                torch.cuda.set_rng_state(ckpt["cuda_rng"], dev)
            if is_tpu:
                xm.set_rng_state(ckpt["xla_rng"], device=dev)
            start_step = ckpt["step"]
            log(f"resuming at step {start_step}/{steps}")
        del ckpt

    def checkpoint(step):
        np_rng = np.random.get_state()
        state = {"step": step, "bert_state": cb.bert.state_dict(), "lin_weight": cb.lin.weight.detach(),
                 "scale": scale.detach(), "opt_state": opt.state_dict(), "sched_state": sched.state_dict(),
                 "amp_state": amp.state_dict() if amp is not None else None, "py_rng": random.getstate(),
                 "np_rng": (np_rng[0], np_rng[1].tolist(), *np_rng[2:]), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state(dev) if is_cuda else None,
                 "xla_rng": xm.get_rng_state(device=dev) if is_tpu else None, "config_key": config_key}
        part = ckpt_path.with_suffix(".part.pt")
        if is_tpu:
            xm.save(state, str(part))
        else:
            torch.save(state, part)
        part.replace(ckpt_path)

    t0, losses = time.time(), []
    done_steps = start_step
    ckpt_every = int(CONFIG["ckpt_every"])
    log_every = 100 if steps <= 1000 else 500
    while done_steps < steps:
        if time_left(deadline) == 0:
            R["notes"].append(f"fine-tune stopped at step {done_steps} of {steps}: time")
            break
        st = done_steps
        i0 = (st * bq) % len(order)
        batch = [order[(i0 + k) % len(order)] for k in range(bq)]
        lines, owners, tl, gl, vl = [], [], [], [], []
        for b, e in enumerate(batch):
            pmap = dict(zip(e["idx"], e["p"]))
            top = sorted(e["idx"], key=lambda i: -pmap[i])[:16]
            pick = list(dict.fromkeys(e["gold"] + top))
            rest = [i for i in e["idx"] if i not in set(pick)]
            random.shuffle(rest)
            pick = (pick + rest)[:L]
            for i in pick:
                lines.append(texts[e["hid"]][i]); owners.append(b)
                tl.append(pmap.get(i, 0.98 if i in e["gold"] else 1e-3)); gl.append(int(i in e["gold"])); vl.append(1)
            for _ in range(L - len(pick)):
                lines.append(""); owners.append(b)
                tl.append(1e-3); gl.append(0); vl.append(0)
        qi, qa = cb.q_batch([e["q"] for e in batch])
        di, da, _ = cb.d_batch(lines, pad_to=(64, 160, 300) if is_tpu else None)
        own = torch.tensor(owners, device=dev, dtype=torch.long)
        if is_tpu:
            with torch.autocast("xla", dtype=torch.bfloat16):
                s = (colbert_scores(cb, qi, qa, di, da, own) * scale).view(bq, L)
        elif is_cuda:
            with torch.autocast("cuda", dtype=torch.float16):
                s = (colbert_scores(cb, qi, qa, di, da, own) * scale).view(bq, L)
        else:
            s = (colbert_scores(cb, qi, qa, di, da, own) * scale).view(bq, L)
        t = torch.logit(torch.tensor(tl, device=dev, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)).view(bq, L)
        g = torch.tensor(gl, device=dev, dtype=torch.bool).view(bq, L)
        v = torch.tensor(vl, device=dev, dtype=torch.bool).view(bq, L)
        s_m = s.masked_fill(~v, -1e4)
        t_m = t.masked_fill(~v, -1e4)
        kl = torch.nn.functional.kl_div(torch.log_softmax(s_m, -1), torch.softmax(t_m, -1), reduction="none").masked_fill(~v, 0.0).sum(-1)
        gv = g & v
        has_g = gv.any(-1)
        lse_all = torch.logsumexp(s_m, -1)
        lse_pos = torch.logsumexp(s.masked_fill(~gv, -1e4), -1)
        lst = torch.where(has_g, lse_all - lse_pos, torch.zeros_like(lse_all))
        loss = (kl + 0.5 * lst).mean()
        opt.zero_grad()
        if is_tpu:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            xm.optimizer_step(opt)
            sched.step()
            xm.mark_step()
        else:
            previous_scale = amp.get_scale()
            amp.scale(loss).backward(); amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0); amp.step(opt); amp.update()
            if amp.get_scale() < previous_scale:
                continue  # The scaler skipped this optimizer update.
            sched.step()
        done_steps += 1
        if ckpt_every > 0 and done_steps % ckpt_every == 0:
            checkpoint(done_steps)
        if (not is_tpu) or st < 5 or (st + 1) % 50 == 0 or st == steps - 1:
            losses.append(float(loss.detach().cpu()))
        if (st + 1) % log_every == 0 or st == steps - 1:
            log(f"step {st + 1}/{steps} loss {np.mean(losses[-log_every:]):.4f} scale {float(scale.detach().cpu()):.2f} {(time.time() - t0) / 60:.1f} min")
    checkpoint(done_steps)
    cb.bert.eval(); cb.lin.eval()
    if is_tpu:
        xm.mark_step()
        cb.bert.to("cpu"); cb.lin.to("cpu")
    cb.save(OUT / "colbert_ft")
    k_loss = min(200, max(1, len(losses) // 4))
    R["settings"]["finetune"] = {"steps": done_steps, "target_steps": steps, "completed": done_steps == steps,
                                 "loss_first": float(np.mean(losses[:k_loss])) if losses else 0.0,
                                 "loss_last": float(np.mean(losses[-k_loss:])) if losses else 0.0,
                                 "scale": float(scale.detach().cpu()), "minutes": round((time.time() - t0) / 60, 1)}
    log("fine-tune done:", R["settings"]["finetune"]); save()


def build_all_rows(sets, device, is_tpu, model_dir):
    import threading

    import torch
    import build_rows as B
    from dama_model.fast import ColBERT

    deadline = stage_deadline("rows_max_h")

    def rows_on(row_device, names):
        if not names:
            return
        token = B._deadline.set(deadline)
        current = names[0]
        try:
            if time_left(deadline) == 0:
                raise TimeoutError("row build time budget exceeded")
            cb_dev, _ = resolve_device(row_device)
            cb = ColBERT(cb_dev, model_dir, pool_factor=int(CONFIG["pool_factor"]))
            for current in names:
                if time_left(deadline) == 0:
                    raise TimeoutError("row build time budget exceeded")
                t = time.monotonic()
                d = B.build(current, row_device, limit=int(CONFIG.get("rows_limit", 0)), cb=cb,
                            retrieval=CONFIG["retrieval"], pool_factor=int(CONFIG["pool_factor"]),
                            adaptive_dense_k=bool(CONFIG["adaptive_dense_k"]), extra_sets=CONFIG.get("extra_sets"))
                if not d["rows"]:
                    raise ValueError("row cache is empty")
                settings = {"rows": len(d["rows"]), "minutes": round((time.monotonic() - t) / 60, 1),
                            "device": str(row_device)}
                R["settings"][f"rows_{current}"] = settings
                log(f"rows {current}:", settings)
                del d
        except Exception as exc:
            R["errors"][f"rows_{current}"] = str(exc)
        finally:
            B._deadline.reset(token)

    if not is_tpu and device == "cuda" and torch.cuda.device_count() > 1:
        other = [s for s in sets if s == "m6"]
        worker = threading.Thread(target=rows_on, args=("cuda:1", other))
        worker.start()
        rows_on("cuda:0", [s for s in sets if s != "m6"])
        worker.join()
    else:
        rows_on(device, sets)
    missing = [s for s in sets if f"rows_{s}" not in R["settings"]]
    if missing or R["errors"]:
        raise RuntimeError(f"Row builds failed or were skipped for {missing}: {R['errors']}")
    save()


def train_selectors(train_sets, train_dev, model_dir, meta):
    import shutil

    from train_fast import load, load_teacher, validate_cache_meta

    deadline = stage_deadline("train_max_h")
    cache = Path(os.environ["DAMA_FAST_CACHE"])
    keys = ("colbert_sha", "retrieval", "pool_factor", "adaptive_dense_k", "dim")
    for name in ["lme_dev", *train_sets]:
        validate_cache_meta(load(name).get("meta") or {}, meta, name, keys=keys)
    teach = teacher_pattern()
    targets, _ = load_teacher(teach)
    if not targets:
        raise RuntimeError("No teacher targets found for FastNet distillation")
    expected = int(CONFIG["expect_teacher_q"])
    if expected > 0 and len(targets) != expected:
        raise RuntimeError(f"Expected {expected} teacher questions, got {len(targets)}")
    for tag, extra in (("ft_distill", ["--teacher", teach, "--distill", "1.0"]), ("ft", [])):
        remaining = time_left(deadline)
        if remaining == 0:
            raise RuntimeError(f"FastNet training for {tag} skipped: time budget exceeded")
        cmd = [sys.executable, str(HERE / "train_fast.py"), "--device", train_dev, "--tag", tag,
               "--sets", ",".join(train_sets), "--epochs", str(CONFIG["fast_epochs"]),
               "--win-head", str(int(CONFIG["win_head"])), *extra]
        try:
            rc = subprocess.run(cmd, env=os.environ.copy(), timeout=remaining).returncode
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"FastNet training for {tag} stopped: time budget exceeded") from exc
        if rc != 0:
            raise RuntimeError(f"FastNet training for {tag} exited with status {rc}")
        res = cache / f"train_{tag}.json"
        R["settings"][tag] = json.loads(res.read_text())
        d = cache / f"fastnet_{tag}"
        info = json.loads((d / "fastnet.json").read_text())
        validate_cache_meta(info, meta, str(d), keys=keys)
        bundle = d / "colbert"
        shutil.copytree(model_dir, bundle, dirs_exist_ok=True)
        colbert_info = json.loads((bundle / "colbert.json").read_text())
        colbert_info.update(pool_factor=meta["pool_factor"], fingerprint=meta["colbert_sha"])
        write_json(bundle / "colbert.json", colbert_info)
        info.update(colbert_bundled=True, colbert_sha=meta["colbert_sha"])
        write_json(d / "fastnet.json", info)
        log(tag, json.dumps(info["fast"]), json.dumps(info["baselines"]))
        save()


def main():
    import torch
    from dama_model.fast import ColBERT

    stages = set(CONFIG["stages"])
    if not stages or stages - {"finetune", "rows", "train"}:
        raise ValueError(f"Invalid stages: {CONFIG['stages']}")
    sets = list(dict.fromkeys(CONFIG["sets"]))
    train_sets = list(dict.fromkeys(CONFIG["train_sets"]))
    if stages & {"finetune", "train"} and (not train_sets or "lme_dev" in train_sets):
        raise ValueError("train_sets must contain training datasets only")
    if "rows" in stages and not sets:
        raise ValueError("The rows stage requires at least one set")

    model_dir = OUT / "colbert_ft"
    manifest_path = OUT / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() and "finetune" not in stages else {}
    manifest = {k: CONFIG[k] for k in ("kind", "pool_factor", "retrieval", "adaptive_dense_k", "epochs", "lines",
                                       "bq", "win_head")}
    manifest.update(sets=sets, train_sets=train_sets, dim=None, colbert_sha=None, steps=previous.get("steps", 0),
                    target_steps=previous.get("target_steps", 0), completed=False)
    device, is_tpu = resolve_device(CONFIG["device"])
    try:
        if "finetune" in stages:
            ex, texts = examples()
            finetune(ex, texts)
            del ex, texts
            ft = R["settings"]["finetune"]
            manifest.update(steps=ft["steps"], target_steps=ft["target_steps"])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cb = ColBERT("cpu", model_dir, pool_factor=int(CONFIG["pool_factor"]))
        manifest.update(kind=cb.kind, dim=int(cb.dim), colbert_sha=cb.fingerprint(), pool_factor=int(cb.pool_factor))
        del cb
        if manifest["steps"] < manifest["target_steps"]:
            if stages & {"rows", "train"}:
                raise RuntimeError("Fine-tuning is incomplete. Resume it before building rows or training FastNet")
            return

        if "rows" in stages:
            build_all_rows(sets, device, is_tpu, model_dir)
        if "train" in stages:
            train_dev = CONFIG["train_device"] or ("cpu" if is_tpu else str(device))
            train_selectors(train_sets, train_dev, model_dir, manifest)
        if not CONFIG.get("keep_cache", True) and not R["errors"]:
            cache = Path(os.environ["DAMA_FAST_CACHE"])
            for s in sets:
                (cache / f"{s}.pkl").unlink(missing_ok=True)
        manifest["completed"] = True
        log("ft done; errors:", R["errors"] or "none")
    finally:
        write_json(manifest_path, manifest)
        save()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"]); save()
        raise

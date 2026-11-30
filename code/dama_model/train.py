"""Train the DAMA-M selector, and optionally score a file with the trained model.

    python -m dama_model.train --train train.jsonl --out DIR [--score held.jsonl] [--init DIR] [--base MODEL] ...

Rows (JSON lines): {"id": ..., "question": str, "lines": [str, ...], "labels": [0/1, ...]}; lines are in date order.
--score writes DIR/scores.jsonl: {"id": ..., "scores": [keep-probability per line]}.
--epochs 0 with --init (or only --base) scores without training.

Built for one free T4: fp16 autocast, batches capped by tokens, a wall-clock budget (--minutes) that stops training
cleanly and still saves and scores. Windows without a gold line are kept with probability --neg_keep per epoch.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from .selector import SelectorConfig, SelectorModel, collate, encode_windows, selector_loss


def read_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def build_windows(model: SelectorModel, rows, line_neg_keep=None, rng=None):
    """[(window, labels)] for every row; labels follow the window's own line order. line_neg_keep < 1 keeps each
    no-evidence line with that probability before the windows are built (pointwise training: one window per line of
    every pool does not fit in memory). Evidence lines are always kept."""
    out = []
    for r in rows:
        if line_neg_keep is not None and line_neg_keep < 1:
            keep = [i for i, y in enumerate(r["labels"]) if y or rng.random() < line_neg_keep]
            r = {**r, "lines": [r["lines"][i] for i in keep], "labels": [r["labels"][i] for i in keep]}
        for w in encode_windows(model.tok, r["question"], r["lines"], model.cfg):
            if r.get("neg_kind"):                    # a question whose answer is absent (dama_data.negatives): every
                w["keep"] = True                     # window is kept, so the window head learns "nothing here"
            out.append((w, [int(r["labels"][i]) for i in w["lines"]]))
    return out


def batches(wins, batch_tokens, rng, neg_keep):
    keep = [k for k, (w, y) in enumerate(wins) if any(y) or w.get("keep") or rng.random() < neg_keep]
    keep.sort(key=lambda k: len(wins[k][0]["ids"]) + rng.random() * 64)        # near-equal lengths together
    out, cur = [], []
    for k in keep:                                   # ascending length: the newest window is the longest of its batch
        if cur and (len(cur) + 1) * len(wins[k][0]["ids"]) > batch_tokens:
            out.append(cur); cur = []
        cur.append(k)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def fit_steps(total: int, minutes: float, sec_per_step: float, margin: float = 0.97, done: int = 0, elapsed_s: float = 0.0) -> int:
    """Total steps that fit in `minutes`: `done` steps after `elapsed_s` seconds, then the measured pace on what is
    left (at least done + 1, at most `total`)."""
    left = max(0.0, minutes * 60 - elapsed_s)
    return max(done + 1, min(total, done + int(margin * left / max(sec_per_step, 1e-9))))


def train(model: SelectorModel, rows, *, epochs=3.0, lr=3e-5, head_lr=1e-3, batch_tokens=8192, neg_keep=0.35, pos_weight=4.0,
          warmup=0.1, minutes=None, seed=13, log=print, data_parallel=False, line_neg_keep=None, fit_schedule=False, probe_steps=250):
    """fit_schedule (with minutes): after `probe_steps` steps, shrink the plan to the steps that fit in the time budget,
    so the learning-rate schedule finishes its decay instead of being cut by the clock (M6's `synth_ua` stopped at
    7,887 of 8,163 steps). The pace is measured from step probe_steps // 5 on (start-up excluded). Off by default:
    the frozen selectors were trained without it."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    wins = build_windows(model, rows, line_neg_keep, rng)
    n_pos = sum(any(y) for _, y in wins)
    log(f"train: {len(rows)} questions, {len(wins)} windows ({n_pos} with evidence), "
        f"mean lines/window {np.mean([len(w['lines']) for w, _ in wins]):.1f}")
    net, dev = model.net, model.device
    n_gpu = torch.cuda.device_count() if dev.startswith("cuda") else 0
    fwd = net
    if data_parallel and n_gpu > 1:              # one batch split over the GPUs; batch_tokens is per GPU
        fwd, batch_tokens = torch.nn.DataParallel(net), batch_tokens * n_gpu
        log(f"DataParallel over {n_gpu} GPUs, {batch_tokens} tokens per step")
    enc_params = list(net.encoder.parameters())
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr},
                             {"params": list(net.line_head.parameters()) + list(net.win_head.parameters()), "lr": head_lr}], weight_decay=0.01)
    plan = []
    for e in range(math.ceil(epochs)):
        b = batches(wins, batch_tokens, rng, neg_keep)
        plan += b if e + 1 <= epochs else b[:int(len(b) * (epochs - e))]
    total = max(1, len(plan))
    S = {"total": total}                       # mutable: fit_schedule may shrink it after the probe steps

    def lr_at(s):
        t = S["total"]
        return min((s + 1) / max(1, warmup * t), max(0.0, (t - s) / max(1, (1 - warmup) * t)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t0, losses = time.time(), []
    net.train()
    probe_from, t_from = probe_steps // 5, None
    for step, idx in enumerate(plan):
        if step >= S["total"]:
            break
        if step == probe_from:
            t_from = time.time()
        if fit_schedule and minutes is not None and step == probe_steps and S["total"] > probe_steps:
            now = time.time()
            pace = (now - t_from) / max(1, probe_steps - probe_from)
            S["total"] = fit_steps(total, minutes, pace, done=probe_steps, elapsed_s=now - t0)
            log(f"fit_schedule: {S['total']} of {total} planned steps fit in {minutes} min ({pace:.2f} s/step after start-up)")
        if minutes is not None and (time.time() - t0) / 60 > minutes:
            log(f"time budget reached at step {step}/{S['total']}"); break
        b = collate([wins[k][0] for k in idx], model.tok.pad_token_id, [wins[k][1] for k in idx])
        b = {k: v.to(dev) for k, v in b.items()}
        logits, win = fwd(b["input_ids"], b["attention_mask"], b["line_of"], b["mask"].shape[1])
        loss = selector_loss(logits.float(), win.float(), b["labels"], b["mask"], pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(float(loss))
        if step % 50 == 0 or step == S["total"] - 1:
            log(f"step {step}/{S['total']} loss {np.mean(losses[-50:]):.4f} {(time.time() - t0) / 60:.1f} min")
    net.eval()
    return {"steps": len(losses), "planned_steps": total, "schedule_steps": S["total"], "final_loss": float(np.mean(losses[-50:])) if losses else None, "minutes": round((time.time() - t0) / 60, 2),
            "windows": len(wins), "windows_with_evidence": n_pos, "negative_question_windows": sum(bool(w.get("keep")) for w, _ in wins)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--score"); ap.add_argument("--out", required=True)
    ap.add_argument("--init"); ap.add_argument("--base", default=SelectorConfig.base)
    ap.add_argument("--window", type=int, default=2048); ap.add_argument("--max_line", type=int, default=160)
    ap.add_argument("--epochs", type=float, default=3.0); ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch_tokens", type=int, default=8192); ap.add_argument("--neg_keep", type=float, default=0.35)
    ap.add_argument("--pos_weight", type=float, default=4.0); ap.add_argument("--minutes", type=float)
    ap.add_argument("--seed", type=int, default=13); ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--data_parallel", action="store_true")
    ap.add_argument("--max_lines", type=int, default=0, help="lines per window; 1 = pointwise twin (ablation M5)")
    ap.add_argument("--line_neg_keep", type=float, help="keep each no-evidence line with this probability before windowing")
    ap.add_argument("--fit_schedule", action="store_true", help="shrink the LR schedule to the steps that fit in --minutes")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if a.init:
        model = SelectorModel.load(a.init)
    else:
        model = SelectorModel.from_base(SelectorConfig(base=a.base, window_tokens=a.window, max_line_tokens=a.max_line, max_lines=a.max_lines))
    log("device", model.device, "base", a.init or a.base, "window", model.cfg.window_tokens, "max_lines", model.cfg.max_lines)
    info = {}
    if a.train and a.epochs > 0:
        info = train(model, read_rows(a.train), epochs=a.epochs, lr=a.lr, batch_tokens=a.batch_tokens, neg_keep=a.neg_keep,
                     pos_weight=a.pos_weight, minutes=a.minutes, seed=a.seed, log=log, data_parallel=a.data_parallel,
                     line_neg_keep=a.line_neg_keep, fit_schedule=a.fit_schedule)
        if not a.no_save:
            import hashlib
            h = hashlib.sha256()
            with open(a.train, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            prov = {"train_file": a.train, "train_sha256": h.hexdigest(),
                    "init": a.init or a.base, "args": vars(a), "result": info, "saved": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
            model.save(out / "model", provenance=prov)
    if a.score:
        rows = read_rows(a.score)
        t = time.time()
        scores, win = model.score_many([(r["question"], r["lines"]) for r in rows], with_window=True)
        info["score_ms_per_question"] = round((time.time() - t) * 1000 / max(1, len(rows)), 1)
        with open(out / "scores.jsonl", "w") as f:
            for r, s, w in zip(rows, scores, win):
                f.write(json.dumps({"id": r["id"], "scores": [round(float(x), 5) for x in s], "win_max": round(float(w), 5)}) + "\n")
        log(f"scored {len(rows)} questions, {info['score_ms_per_question']} ms each")
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    main()

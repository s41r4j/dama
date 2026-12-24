"""Train FastNet on the generated rows (m1 + m6) and score the LongMemEval dev gate (all-evidence packet coverage at
1,500 tokens, the S0 measure), against pool order (rrf), raw ColBERT MaxSim, and the shipped selector's S0 packets.

usage: python train_fast.py [--epochs 4] [--device mps] [--tag v1]
"""
import argparse
import json
import pickle
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import glob
import os
HERE = Path(__file__).resolve().parent
_K = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
ROOT = Path(min(_K, key=len)).parents[1] if _K else HERE.parents[1]
sys.path.insert(0, str(ROOT / "code" if (ROOT / "code").exists() else ROOT)); sys.path.insert(0, str(HERE))
CACHE = Path(os.environ.get("DAMA_FAST_CACHE", HERE / "cache"))
from dama_model.metrics import pack           # noqa: E402
import fastlib as F                           # noqa: E402

BUDGET = 1500
CACHE_KEYS = ("colbert_sha", "retrieval", "pool_factor", "dim")
S0_PATH = ROOT / "experiments/dama_speed_2026-12-12/out_s0v2/speed_cuda.jsonl"


def load(name):
    with open(CACHE / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def validate_cache_meta(meta, expected, source, *, keys=CACHE_KEYS):
    mismatch = {k: (meta.get(k), expected.get(k)) for k in keys
                if meta.get(k) is None or expected.get(k) is None or meta[k] != expected[k]}
    if mismatch:
        raise ValueError(f"{source} metadata mismatch (actual, expected): {mismatch}")


def load_teacher(pattern):
    targets = {}
    files = sorted(glob.glob(pattern, recursive=True))
    for path in files:
        with open(path) as f:
            for x in map(json.loads, f):
                if len(x["idx"]) != len(x["p"]):
                    raise ValueError(f"Misaligned teacher targets for {x['set']}/{x['qid']}")
                targets[x["set"], x["qid"]] = dict(zip(x["idx"], x["p"]))
    return targets, files


def attach_teacher(rows_by_set, targets):
    def summarize(counts):
        matched, total, supervised, candidates, retention, ranked_questions, gold_supervised, gold = counts
        return {"matched_questions": matched, "total_questions": total,
                "supervised_candidate_frac": supervised / candidates if candidates else 0.0,
                "teacher_top8_retention": retention / ranked_questions if ranked_questions else 0.0,
                "gold_in_teacher_frac": gold_supervised / gold if gold else 0.0}

    counts_by_set = {}
    for name, rows in rows_by_set.items():
        matched = supervised = candidates = ranked_questions = gold_supervised = gold = 0
        retention = 0.0
        for r in rows:
            targets_for_q = targets.get((name, r["qid"]))
            labels = np.asarray(r["labels"], dtype=bool)
            candidates += len(r["idx"])
            gold += int(labels.sum()) + r["missing"]
            if targets_for_q is None:
                r.pop("tp", None)
                continue
            matched += 1
            r["tp"] = np.array([targets_for_q.get(int(i), np.nan) for i in r["idx"]], dtype=np.float32)
            mask = ~np.isnan(r["tp"])
            supervised += int(mask.sum())
            gold_supervised += int((mask & labels).sum())
            ranked = sorted((i for i, p in targets_for_q.items() if not np.isnan(p)), key=targets_for_q.get, reverse=True)[:8]
            if ranked:
                retention += len(set(ranked).intersection(r["idx"])) / len(ranked)
                ranked_questions += 1
        counts_by_set[name] = (matched, len(rows), supervised, candidates, retention, ranked_questions,
                               gold_supervised, gold)
    overall = tuple(map(sum, zip(*counts_by_set.values())))
    return {"per_set": {name: summarize(counts) for name, counts in counts_by_set.items()},
            "overall": summarize(overall)}


def load_s0():
    with S0_PATH.open() as f:
        return {x["qid"]: x["evidence_all"] for x in map(json.loads, f) if x["variant"] == "fp32"}


def covered(r, scores):
    if r["missing"] or not r["evidence"]:
        return None if not r["evidence"] else False
    got = set(pack(scores, r["cost"], BUDGET))
    return all(any(j in got for j in range(len(r["idx"])) if _match(r["dia"][j], e)) for e in r["evidence"])


def _match(dia, e):
    from dama_model.memory import base_id
    return dia == e or base_id(dia) == e


def coverage(rows, score_fn):
    v = [covered(r, score_fn(r)) for r in rows]
    v = [x for x in v if x is not None]
    return (round(float(np.mean(v)), 4), len(v)) if v else (None, 0)


@torch.no_grad()
def predict(net, rows, means, device, bs=64):
    was_train = net.training
    net.eval()
    try:
        out = {}
        for s in range(0, len(rows), bs):
            part = rows[s:s + bs]
            Fe, S, I, C, K, Y, M = F.batch_tensors(part, device, means)
            lg = net(Fe, S, I, C, K, M).float().cpu().numpy()
            for b, r in enumerate(part):
                out[r.get("_eval_key", r["qid"])] = lg[b, :len(r["idx"])]
        return out
    finally:
        net.train(was_train)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=4); ap.add_argument("--device", default="mps"); ap.add_argument("--tag", default="v1")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--sets", default="m1,m6")
    ap.add_argument("--teacher", default="", help="glob of teacher_*.jsonl (teacher_scores.py output)")
    ap.add_argument("--distill", type=float, default=0.0, help="weight of the distillation loss")
    ap.add_argument("--min-teacher-cov", type=float, default=0.0, help="minimum fraction of candidates with teacher targets")
    ap.add_argument("--pos", type=int, default=0, help="1: FastNet with pool-order embeddings")
    ap.add_argument("--win-head", type=int, default=0, help="1: FastNet with pool-level window/answerability head")
    a = ap.parse_args()
    is_tpu = (a.device == "tpu") or str(a.device).startswith("xla")
    xm = None
    if is_tpu:
        import torch_xla.core.xla_model as xm
        dev_t = xm.xla_device() if a.device == "tpu" else a.device
    else:
        dev_t = a.device
    torch.manual_seed(13); random.seed(13)
    dev = load("lme_dev")
    meta = dev.get("meta") or {}
    keys = (*CACHE_KEYS, "adaptive_dense_k")
    validate_cache_meta(meta, meta, "lme_dev", keys=keys)
    rows_by_set, means = {}, {}
    for s in a.sets.split(","):
        d = load(s)
        validate_cache_meta(d.get("meta") or {}, meta, s, keys=keys)
        rows_by_set[s] = [{**r, "hid": (s, r["hid"]), "_eval_key": (s, r["qid"])} for r in d["rows"]]
        means.update({(s, h): value for h, value in d["line_means"].items()})
    rows = [r for set_rows in rows_by_set.values() for r in set_rows]
    distill_coverage = None
    if a.teacher:
        tp, _ = load_teacher(a.teacher)
        distill_coverage = attach_teacher(rows_by_set, tp)
        print("distill_coverage", json.dumps(distill_coverage), flush=True)
        actual = distill_coverage["overall"]["supervised_candidate_frac"]
        if a.min_teacher_cov > 0 and actual < a.min_teacher_cov:
            raise RuntimeError(f"Teacher candidate coverage {actual:.4f} is below {a.min_teacher_cov:.4f}")
    means.update(dev["line_means"])
    val_h = {h for h in {r["hid"] for r in rows} if zlib.crc32(h[1].encode()) % 20 == 0}
    tr = [r for r in rows if r["hid"] not in val_h and not r["missing"] and any(r["labels"])]
    va = [r for r in rows if r["hid"] in val_h]
    print(f"train {len(tr)} rows, val {len(va)} rows ({len(val_h)} histories), dev {len(dev['rows'])}", flush=True)

    a.dim = int(meta["dim"])
    a.kind = meta.get("kind") or ("gte" if a.dim == 128 else "small")
    a.pool_factor = int(meta["pool_factor"])
    net = F.FastNet(d=a.d, layers=a.layers, pos=bool(a.pos), dim=a.dim, win_head=bool(a.win_head))
    feats = np.concatenate([np.asarray(r["feats"], dtype=np.float32) for r in tr[:5000]])
    net.mu.copy_(torch.from_numpy(feats.mean(0))); net.sd.copy_(torch.from_numpy(feats.std(0) + 1e-6))
    net = net.to(dev_t)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, int(a.epochs * len(tr) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    print(f"params {sum(p.numel() for p in net.parameters()):,}, steps {steps}", flush=True)

    def dev_report():
        pd = predict(net, dev["rows"], means, dev_t)
        pv = predict(net, va, means, dev_t)
        return {"dev_cov": coverage(dev["rows"], lambda r: pd[r["qid"]]), "val_cov": coverage(va, lambda r: pv[r["_eval_key"]])}

    t0, step, best = time.time(), 0, None
    while step < steps:
        order = sorted(tr, key=lambda r: len(r["idx"]) + random.random() * 40)          # bucket by pool size
        batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
        random.shuffle(batches)
        net.train()
        for b in batches:
            if step >= steps:
                break
            Fe, S, I, C, K, Y, M = F.batch_tensors(b, dev_t, means)
            if a.win_head:
                lg, wlg = net(Fe, S, I, C, K, M, return_win=True)
            else:
                lg, wlg = net(Fe, S, I, C, K, M), None
            loss = F.loss_fn(lg, Y, M, win_logits=wlg)
            if a.distill > 0:
                loss = loss + a.distill * F.distill_loss(lg, b, dev_t)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if is_tpu:
                xm.optimizer_step(opt); sched.step(); xm.mark_step()
            else:
                opt.step(); sched.step()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps} loss {loss.detach().cpu().item():.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if step % 1000 == 0 or step == steps:
                rep = dev_report(); print(step, rep, flush=True)
    rep = dev_report()
    base = {"rrf": coverage(dev["rows"], lambda r: np.asarray(r["feats"], dtype=np.float32)[:, 2]),
            "maxsim": coverage(dev["rows"], lambda r: np.asarray(r["ms"], dtype=np.float32).sum(1)),
            "rrf_val": coverage(va, lambda r: np.asarray(r["feats"], dtype=np.float32)[:, 2]),
            "maxsim_val": coverage(va, lambda r: np.asarray(r["ms"], dtype=np.float32).sum(1))}
    if S0_PATH.exists():
        teacher = [covered for covered in load_s0().values() if covered is not None]
        base["shipped_selector_S0"] = (round(float(np.mean(teacher)), 4), len(teacher))
    else:
        base["shipped_selector_S0_missing"] = True
        base["shipped_selector_S0_reference"] = (0.9135, 208)
    res = {"tag": a.tag, "args": vars(a), "fast": rep, "baselines": base, "minutes": round((time.time() - t0) / 60, 1)}
    res.update({k: meta[k] for k in keys})
    res["colbert_bundled"] = False
    if distill_coverage is not None:
        res["distill_coverage"] = distill_coverage
    print(json.dumps(res, indent=1), flush=True)
    if is_tpu:
        xm.mark_step()
        net.cpu()
    F.save_net(net, CACHE / f"fastnet_{a.tag}", res)
    (CACHE / f"train_{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

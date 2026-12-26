"""Train frozen-backbone DAMA v2 residual FastNet selectors (res_base vs res_budget) on M1 + exchange-augmented M6.

Stages:
  extract_m6 <shard 0|1> : Parallel 2-GPU extraction of M6 with reconstructed message IDs and tail-calibrated exchange pools.
  precompute             : Load frozen Arm B backbone (c35454202432f8f4), join M1 + M6 + LME dev metadata, compute
                           base hidden states, base logits, and 24 residual features once.
  train <res_base|res_budget> : Train only the 7.4K-param residual MLP (frozen Arm B backbone) with stratified sampling
                           (40% M1, 30% M6 chunk, 30% M6 turn; 2x multi-evidence oversampling), evaluate on M1 multi-session,
                           M6 chunk, M6 turn, and LME dev, and save verified FastSelector-compatible checkpoints.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

WORK = Path(os.environ.get("DAMA_V2_WORK", "."))
CACHE = Path(os.environ.get("DAMA_FAST_CACHE", WORK / "cache"))
OUT = Path(os.environ.get("DAMA_V2_OUT", "/kaggle/working"))


def assign_m6_mids(turns: list[dict], mode: str) -> list[dict]:
    """Attach explicit `mid` to M6 turns without losing single-role-per-message invariant."""
    out = []
    if mode == "turn":
        for i, t in enumerate(turns):
            out.append({**t, "mid": f"t{i}"})
    elif mode == "chunk":
        run_id = -1
        prev_key = None
        for t in turns:
            sess = str(t.get("session", ""))
            spk = (t.get("speaker") or "").strip().casefold()
            if (sess, spk) != prev_key:
                run_id += 1
                prev_key = (sess, spk)
            out.append({**t, "mid": f"c{run_id}"})
    else:
        raise ValueError(f"Unknown M6 history mode: {mode!r}")
    # Assert every reconstructed message contains exactly one speaker role
    roles_by_mid: dict[tuple[str, str], set[str]] = {}
    for t in out:
        key = (str(t.get("session", "")), str(t["mid"]))
        roles_by_mid.setdefault(key, set()).add((t.get("speaker") or "").strip().casefold())
    assert all(len(rs) == 1 for rs in roles_by_mid.values()), "Reconstructed message spans multiple roles"
    return out


def extract_m6(shard: int):
    """Extract half of M6 histories (300 total -> 150 per GPU) with tail-calibrated exchange pools."""
    from build_rows import turns_of
    from dama_model.contract import strip_id
    from dama_model.fast import ColBERT, maxsim
    from dama_model.memory import BGE_PREFIX, EMBED_ID, DamaMemory, base_id
    from sentence_transformers import SentenceTransformer

    cb = ColBERT("cuda", WORK / "B/colbert", pool_factor=2)
    assert cb.fingerprint() == "ae4d8abf9434cba7", cb.fingerprint()
    emb = SentenceTransformer(EMBED_ID, device="cuda").eval()

    def encode_docs(xs):
        return emb.encode(list(xs), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)

    def encode_query(xs):
        return emb.encode([BGE_PREFIX + x for x in xs], normalize_embeddings=True, convert_to_numpy=True)

    m6_dir = WORK / "m6"
    with (m6_dir / "histories.jsonl").open() as f:
        hists = [json.loads(line) for line in f]
    by_hid = {}
    with (m6_dir / "qa.jsonl").open() as f:
        for x in map(json.loads, f):
            by_hid.setdefault(x["hid"], []).append((x["qid"], x["question"], x["evidence"], x["kind"]))

    hists = [h for h in sorted(hists, key=lambda x: x["hid"]) if h["hid"] in by_hid]
    part = [h for idx_h, h in enumerate(hists) if idx_h % 2 == shard]
    rows, means, turns_meta = [], {}, {}
    t0 = time.time()
    for gi, h in enumerate(part):
        hid = h["hid"]
        mode = h["mode"]
        raw_turns = turns_of(h["turns"])
        turns = assign_m6_mids(raw_turns, mode)
        m = DamaMemory(encode_docs, encode_query, None, exchange_retrieval=True, exchange_rrf_mode="tail")
        m.add(turns)
        m._build()
        dias = [t["dia"] for t in m.turns]
        qs = by_hid[hid]
        questions = [q for _, q, _, _ in qs]
        prep_rows, _ = m._prepare(questions, include_items=False)
        texts = m._reader.texts
        vecs = cb.docs([strip_id(t) for t in texts])
        lm = np.zeros((len(texts), cb.dim), dtype=np.float16)
        for i, v in enumerate(vecs):
            if len(v):
                lm[i] = v.astype(np.float32).mean(0)
        means[hid] = lm
        turns_meta[hid] = [
            {"dia": t["dia"], "session": str(t["session"]), "speaker": t["speaker"], "mid": t["mid"]}
            for t in turns
        ]
        cq = cb.queries(questions)
        for (qid, q, ev, kind), pr, cqv in zip(qs, prep_rows, cq):
            idx = pr["idx"]
            ms = maxsim(cqv, [vecs[int(i)] for i in idx])
            evs = set(ev)
            labels = [int(base_id(dias[int(i)]) in evs or dias[int(i)] in evs) for i in idx]
            got = {base_id(dias[int(i)]) for i in idx} | {dias[int(i)] for i in idx}
            sig = pr.get("_exchange_signals") or {}
            sig_arr = np.array(
                [sig.get(int(i), (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)) for i in idx.tolist()],
                dtype=np.float16,
            )
            rows.append({
                "qid": qid, "hid": hid, "mode": mode, "kind": kind, "question": q,
                "idx": idx.astype(np.int32), "dia": [dias[int(i)] for i in idx],
                "evidence": list(ev), "feats": pr["feats"].astype(np.float16),
                "cost": pr["cost"], "cap": pr["cap"], "labels": labels,
                "missing": len([e for e in evs if e not in got]),
                "ms": ms.astype(np.float16), "qmean": cqv.mean(0).astype(np.float16),
                "sig": sig_arr,
            })
        if (gi + 1) % 25 == 0 or (gi + 1) == len(part):
            print(f"[m6 shard {shard}] {gi+1}/{len(part)} hids, {len(rows)} rows, {(time.time()-t0)/60:.1f}m", flush=True)

    out_path = CACHE / f"m6_exch_{shard}.pkl"
    with out_path.open("wb") as f:
        pickle.dump({"rows": rows, "line_means": means, "turns_meta": turns_meta}, f, protocol=5)
    print(f"[m6 shard {shard}] saved {len(rows)} rows to {out_path}", flush=True)


def _load_teacher(pattern: str):
    targets = {}
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path) as f:
            for x in map(json.loads, f):
                targets[x["set"], x["qid"]] = dict(zip(x["idx"], x["p"]))
    return targets


def _load_lme_turns_meta() -> dict[str, list[dict]]:
    manifest_path, = Path("/kaggle/input").rglob("dev_index_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    out = {}
    for e in manifest["histories"]:
        if e["bench"] != "lme":
            continue
        turns, qs = json.loads((root / "dev_indexes" / e["directory"] / "inputs.json").read_text())
        assert len(qs) == 1
        qid = qs[0][0]
        out[qid] = [{"dia": t["dia"], "session": str(t["session"]), "speaker": t["speaker"]} for t in turns]
    assert len(out) == 218, len(out)
    return out


def _load_m1_turns_meta() -> dict[str, list[dict]]:
    out = {}
    with (WORK / "m1/histories.jsonl").open() as f:
        for h in map(json.loads, f):
            out[h["hid"]] = [
                {"dia": t["dia"], "session": str(t["session"]), "speaker": t["speaker"]}
                for t in h["turns"]
            ]
    return out


def precompute():
    """Run frozen Arm B backbone once over M1, M6-exchange, and LME dev; build compact feature bundle."""
    import fastlib as F
    from dama_model.exchange import RESIDUAL_DIM, compute_residual_features
    from dama_model.fast import FastNet, batch_tensors

    b_dir = WORK / "B"
    b_info = json.loads((b_dir / "fastnet.json").read_text())
    assert b_info["fastnet_sha"] == "c35454202432f8f4", b_info["fastnet_sha"]
    assert b_info["colbert_sha"] == "ae4d8abf9434cba7", b_info["colbert_sha"]
    net = FastNet(d=128, layers=2, dim=128)
    sd = torch.load(b_dir / "fastnet.pt", map_location="cpu", weights_only=True)
    assert F.fastnet_sha(sd) == "c35454202432f8f4"
    net.load_state_dict(sd)
    net.to("cuda").eval()

    tp = _load_teacher(str(WORK / "teacher_*of2.jsonl"))
    assert len(tp) == 31532, len(tp)

    # Load M1 (cached) + M6 (extracted) + LME dev (cached)
    with (CACHE / "m1.pkl").open("rb") as f:
        m1_data = pickle.load(f)
    with (CACHE / "lme_dev.pkl").open("rb") as f:
        lme_data = pickle.load(f)
    m6_rows, m6_means, m6_turns = [], {}, {}
    for shard in (0, 1):
        with (CACHE / f"m6_exch_{shard}.pkl").open("rb") as f:
            d = pickle.load(f)
        m6_rows.extend(d["rows"])
        m6_means.update(d["line_means"])
        m6_turns.update(d["turns_meta"])
    assert len(m6_rows) == 19359, len(m6_rows)
    assert len(m1_data["rows"]) == 12173, len(m1_data["rows"])
    assert len(lme_data["rows"]) == 218, len(lme_data["rows"])

    m1_turns = _load_m1_turns_meta()
    lme_turns = _load_lme_turns_meta()

    # Check teacher coverage separately for original vs injected candidates on M6
    cov_stats = {"m1_orig": [0, 0], "m6_orig": [0, 0], "m6_inj": [0, 0]}

    def pack_dataset(set_name: str, raw_rows: list[dict], line_means: dict, turns_lookup: dict):
        from dama_model.exchange import message_geometry
        geometry = {}
        items = []
        for s in range(0, len(raw_rows), 64):
            part = raw_rows[s:s + 64]
            Fe, S, I, C, K, _, M = batch_tensors(part, "cuda", line_means)
            with torch.no_grad():
                hid_t, base_t = net.encode_pool(Fe, S, I, C, K, M)
            hid_np = hid_t.half().cpu().numpy()
            base_np = base_t.float().cpu().numpy()
            for b, r in enumerate(part):
                n = len(r["idx"])
                h_key = r["qid"] if set_name == "lme_dev" else r["hid"]
                turns = turns_lookup[h_key]
                if h_key not in geometry:
                    geometry[h_key] = message_geometry(turns)
                sig_map = None
                if "sig" in r:
                    sig_arr = np.asarray(r["sig"], dtype=np.float32)
                    sig_map = {int(ci): tuple(sig_arr[k].tolist()) for k, ci in enumerate(r["idx"].tolist())}
                rf = compute_residual_features(
                    r["question"], r["idx"], np.asarray(r["feats"], dtype=np.float32),
                    r["cost"], base_np[b, :n], turns, signals=sig_map, budget=1500,
                    geometry=geometry[h_key],
                )
                assert rf.shape == (n, RESIDUAL_DIM) and np.isfinite(rf).all()
                # Teacher targets (NaN = masked, never manufactured negative)
                t_arr = np.full(n, np.nan, dtype=np.float32)
                if set_name in ("m1", "m6"):
                    tmap = tp.get((set_name, r["qid"]))
                    if tmap is not None:
                        for k, ci in enumerate(r["idx"].tolist()):
                            if ci in tmap:
                                t_arr[k] = float(tmap[ci])
                    for k in range(n):
                        has_t = not np.isnan(t_arr[k])
                        if set_name == "m1":
                            cov_stats["m1_orig"][0] += int(has_t); cov_stats["m1_orig"][1] += 1
                        else:
                            key = "m6_inj" if rf[k, 11] > 0.5 else "m6_orig"
                            cov_stats[key][0] += int(has_t); cov_stats[key][1] += 1

                stratum = "lme_dev" if set_name == "lme_dev" else ("m1" if set_name == "m1" else f"m6_{r['mode']}")
                ev_sessions = {str(d).split(":")[0] for d in r["evidence"]}
                items.append({
                    "set": set_name,
                    "stratum": stratum,
                    "qid": r["qid"],
                    "hid": r["hid"],
                    "kind": r["kind"],
                    "is_val": (set_name == "lme_dev") or (zlib.crc32(str(r["hid"]).encode()) % 20 == 0),
                    "cross_sess": len(ev_sessions) > 1,
                    "multi_ev": len(set(r["evidence"])) >= 2 or sum(r["labels"]) >= 2,
                    "dia": r["dia"],
                    "evidence": r["evidence"],
                    "missing": int(r["missing"]),
                    "cost": np.asarray(r["cost"], dtype=np.int32),
                    "labels": np.asarray(r["labels"], dtype=np.float32),
                    "tp": t_arr.astype(np.float16),
                    "hidden": hid_np[b, :n],
                    "base": base_np[b, :n].astype(np.float32),
                    "rf": rf.astype(np.float16),
                })
        return items

    t0 = time.time()
    all_items = []
    all_items.extend(pack_dataset("m1", m1_data["rows"], m1_data["line_means"], m1_turns))
    all_items.extend(pack_dataset("m6", m6_rows, m6_means, m6_turns))
    all_items.extend(pack_dataset("lme_dev", lme_data["rows"], lme_data["line_means"], lme_turns))
    cov_report = {k: {"covered": v[0], "total": v[1], "frac": round(v[0] / max(1, v[1]), 4)} for k, v in cov_stats.items()}
    print("TEACHER_COVERAGE:", json.dumps(cov_report), f"({(time.time()-t0):.1f}s)", flush=True)

    # Compute res_mu / res_sd strictly from eligible training rows
    train_rf = [
        it["rf"].astype(np.float32)
        for it in all_items
        if not it["is_val"] and it["missing"] == 0 and it["labels"].sum() > 0
    ]
    cat_rf = np.concatenate(train_rf, axis=0)
    res_mu = cat_rf.mean(axis=0).astype(np.float32)
    res_sd = np.maximum(cat_rf.std(axis=0), 1e-3).astype(np.float32)
    with (CACHE / "residual_bundle.pkl").open("wb") as f:
        pickle.dump({"items": all_items, "res_mu": res_mu, "res_sd": res_sd, "teacher_cov": cov_report}, f, protocol=5)
    print(f"Saved residual_bundle.pkl ({len(all_items)} items)", flush=True)


def _covered_item(item: dict, scores: np.ndarray, budget: int = 1500):
    from dama_model.memory import base_id
    from dama_model.metrics import pack

    if not item["evidence"]:
        return None
    if item["missing"] > 0:
        return False
    got = set(pack(scores, item["cost"].tolist(), budget))
    return all(any(j in got for j in range(len(item["dia"])) if item["dia"][j] == e or base_id(item["dia"][j]) == e)
               for e in item["evidence"])


def _budget_and_anchor_loss(logits: torch.Tensor, base: torch.Tensor, labels: torch.Tensor,
                            mask: torch.Tensor, costs: list[np.ndarray], budget: int = 1500):
    """Exact greedy-pack budget displacement loss + top-8 anchor preservation loss."""
    from dama_model.metrics import pack

    B = logits.shape[0]
    b_losses = []
    a_losses = []
    lg_det = logits.detach().float().cpu().numpy()
    base_det = base.detach().float().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    for b in range(B):
        n = int(mask[b].sum().item())
        c = costs[b].tolist()
        gold_idx = [j for j in range(n) if y_np[b, j] > 0.5]
        if not gold_idx:
            continue
        # Anchor loss: if frozen Arm B already covers all available gold lines, penalize top-8 drift
        orig_packed = set(pack(base_det[b, :n], c, budget))
        if all(g in orig_packed for g in gold_idx):
            top8 = np.argsort(-base_det[b, :n], kind="stable")[:min(8, n)].tolist()
            idx_t = torch.tensor(top8, device=logits.device, dtype=torch.long)
            a_losses.append(((logits[b, idx_t] - base[b, idx_t]) ** 2).mean())

        # Budget loss: skip if gold lines themselves cannot fit in 1500 tokens
        if sum(c[g] for g in gold_idx) > budget:
            continue
        cur_order = pack(lg_det[b, :n], c, budget)
        cur_set = set(cur_order)
        omitted = [g for g in gold_idx if g not in cur_set]
        if not omitted:
            continue
        used = sum(c[j] for j in cur_order)
        slack = max(0, budget - used)
        # Non-gold currently packed lines sorted ascending by current score (cheapest to displace first)
        nongold_packed = [j for j in cur_order if y_np[b, j] <= 0.5]
        nongold_packed.sort(key=lambda j: float(lg_det[b, j]))
        if not nongold_packed:
            continue
        q_terms = []
        for g in omitted:
            need = c[g] - slack
            if need <= 0:
                # Could have fit without displacement? Compare against lowest packed non-gold
                disp = [nongold_packed[0]]
            else:
                freed = 0
                disp = []
                for j in nongold_packed:
                    disp.append(j)
                    freed += c[j]
                    if freed >= need:
                        break
                if freed < need:
                    continue
            # Highest-scoring line in displacement set
            z_disp = logits[b, torch.tensor(disp, device=logits.device, dtype=torch.long)].max()
            q_terms.append(nn.functional.softplus(0.5 + z_disp - logits[b, g]))
        if q_terms:
            b_losses.append(torch.stack(q_terms).mean())

    zero = logits.sum() * 0.0
    l_budget = torch.stack(b_losses).mean() if b_losses else zero
    l_anchor = torch.stack(a_losses).mean() if a_losses else zero
    return l_budget, l_anchor


def _teacher_loss(logits: torch.Tensor, tp: torch.Tensor, mask: torch.Tensor):
    has = (~torch.isnan(tp)) & mask
    if not has.any():
        return logits.sum() * 0.0
    t = torch.nan_to_num(tp, nan=0.0).clamp(1e-4, 1.0 - 1e-4)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, t, reduction="none")
    bce = (bce * has).sum() / has.sum()
    tl = torch.logit(t).masked_fill(~has, -1e4)
    sl = logits.masked_fill(~has, -1e4)
    rows_has = has.any(-1)
    kl = nn.functional.kl_div(torch.log_softmax(sl[rows_has], -1), torch.softmax(tl[rows_has], -1), reduction="batchmean")
    return bce + 0.5 * kl


def train_arm(arm: str):
    """Train residual MLP (res_base or res_budget) on frozen Arm B hidden states."""
    import fastlib as F
    from dama_model.exchange import RESIDUAL_DIM
    from dama_model.fast import FastNet

    assert arm in ("res_base", "res_budget")
    torch.manual_seed(13)
    random.seed(13)
    np.random.seed(13)

    with (CACHE / "residual_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    items = bundle["items"]
    res_mu = bundle["res_mu"]
    res_sd = bundle["res_sd"]

    b_dir = WORK / "B"
    b_info = json.loads((b_dir / "fastnet.json").read_text())
    base_sd = torch.load(b_dir / "fastnet.pt", map_location="cpu", weights_only=True)
    net = FastNet(d=128, layers=2, dim=128, residual_dim=RESIDUAL_DIM, residual_hidden=48)
    net.load_state_dict(base_sd, strict=False)
    net.res_mu.copy_(torch.from_numpy(res_mu))
    net.res_sd.copy_(torch.from_numpy(res_sd))
    # Freeze entire Arm B backbone; train ONLY residual MLP (~7.4K params)
    for name, param in net.named_parameters():
        param.requires_grad = name.startswith("res_mlp.")
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"[{arm}] trainable params={n_trainable:,} / total={sum(p.numel() for p in net.parameters()):,}", flush=True)
    net.to("cuda")

    # Build training strata (40% M1, 30% M6 chunk, 30% M6 turn; 2x multi-evidence oversampling)
    strata = {"m1": [], "m6_chunk": [], "m6_turn": []}
    val_items = []
    for it in items:
        if it["is_val"]:
            val_items.append(it)
        elif it["missing"] == 0 and it["labels"].sum() > 0:
            strata[it["stratum"]].append(it)
            if it["multi_ev"]:
                strata[it["stratum"]].append(it)

    epoch_size = 32000
    n_m1 = int(epoch_size * 0.40)
    n_m6c = int(epoch_size * 0.30)
    n_m6t = epoch_size - n_m1 - n_m6c
    epochs = 4
    bs = 32
    total_steps = (epoch_size // bs) * epochs
    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total_steps, pct_start=0.05)

    def evaluate():
        net.eval()
        groups = {
            "m1_val": [], "m1_val_multi_sess": [],
            "m6_chunk_val": [], "m6_turn_val": [], "lme_dev": [],
        }
        with torch.no_grad():
            for s in range(0, len(val_items), 64):
                part = val_items[s:s + 64]
                B_s = len(part)
                N_s = max(len(it["base"]) for it in part)
                H = torch.zeros(B_s, N_s, 128)
                BL = torch.zeros(B_s, N_s)
                RF = torch.zeros(B_s, N_s, RESIDUAL_DIM)
                for b, it in enumerate(part):
                    n = len(it["base"])
                    H[b, :n] = torch.from_numpy(it["hidden"].astype(np.float32))
                    BL[b, :n] = torch.from_numpy(it["base"])
                    RF[b, :n] = torch.from_numpy(it["rf"].astype(np.float32))
                lg = net.apply_residual(H.to("cuda"), BL.to("cuda"), RF.to("cuda")).float().cpu().numpy()
                for b, it in enumerate(part):
                    n = len(it["base"])
                    c_base = _covered_item(it, it["base"])
                    c_v2 = _covered_item(it, lg[b, :n])
                    if c_base is None:
                        continue
                    pair = (int(c_base), int(c_v2))
                    if it["stratum"] == "m1":
                        groups["m1_val"].append(pair)
                        if it["cross_sess"]:
                            groups["m1_val_multi_sess"].append(pair)
                    elif it["stratum"] == "m6_chunk":
                        groups["m6_chunk_val"].append(pair)
                    elif it["stratum"] == "m6_turn":
                        groups["m6_turn_val"].append(pair)
                    elif it["stratum"] == "lme_dev":
                        groups["lme_dev"].append(pair)
        summary = {}
        for gname, pairs in groups.items():
            if not pairs:
                continue
            b_sum = sum(x for x, _ in pairs)
            v_sum = sum(y for _, y in pairs)
            summary[gname] = {"n": len(pairs), "base": b_sum, "v2": v_sum, "delta": v_sum - b_sum}
        return summary

    print(f"[{arm}] init eval:", json.dumps(evaluate()), flush=True)
    rng = random.Random(13)
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        ep_rows = (
            rng.choices(strata["m1"], k=n_m1)
            + rng.choices(strata["m6_chunk"], k=n_m6c)
            + rng.choices(strata["m6_turn"], k=n_m6t)
        )
        rng.shuffle(ep_rows)
        net.train()
        for s in range(0, len(ep_rows) - bs + 1, bs):
            part = ep_rows[s:s + bs]
            B_s = len(part)
            N_s = max(len(it["base"]) for it in part)
            H = torch.zeros(B_s, N_s, 128)
            BL = torch.zeros(B_s, N_s)
            RF = torch.zeros(B_s, N_s, RESIDUAL_DIM)
            Y = torch.zeros(B_s, N_s)
            TP = torch.full((B_s, N_s), float("nan"))
            M = torch.zeros(B_s, N_s, dtype=torch.bool)
            costs = []
            for b, it in enumerate(part):
                n = len(it["base"])
                H[b, :n] = torch.from_numpy(it["hidden"].astype(np.float32))
                BL[b, :n] = torch.from_numpy(it["base"])
                RF[b, :n] = torch.from_numpy(it["rf"].astype(np.float32))
                Y[b, :n] = torch.from_numpy(it["labels"])
                TP[b, :n] = torch.from_numpy(it["tp"].astype(np.float32))
                M[b, :n] = True
                costs.append(it["cost"])
            H, BL, RF, Y, TP, M = (t.to("cuda") for t in (H, BL, RF, Y, TP, M))
            lg = net.apply_residual(H, BL, RF)
            loss = F.loss_fn(lg, Y, M) + 1.0 * _teacher_loss(lg, TP, M)
            if arm == "res_budget":
                l_bud, l_anc = _budget_and_anchor_loss(lg, BL, Y, M, costs, budget=1500)
                loss = loss + 0.20 * l_bud + 0.05 * l_anc
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 500 == 0 or step == total_steps:
                ev = evaluate()
                net.train()
                print(f"[{arm}] ep={ep+1} step={step}/{total_steps} loss={loss.item():.4f} {(time.time()-t0):.0f}s eval={json.dumps(ev)}", flush=True)

    final_eval = evaluate()
    net.cpu().eval()
    info = {
        "tag": arm,
        "base_fastnet_sha": "c35454202432f8f4",
        "colbert_sha": "ae4d8abf9434cba7",
        "retrieval": "bge",
        "pool_factor": 2,
        "dim": 128,
        "kind": "gte",
        "adaptive_dense_k": False,
        "colbert_bundled": False,
        "residual_dim": RESIDUAL_DIM,
        "residual_hidden": 48,
        "args": {
            "d": 128, "layers": 2, "dim": 128, "pos": False, "win_head": False,
            "kind": "gte", "pool_factor": 2, "retrieval": "bge",
            "residual_dim": RESIDUAL_DIM, "residual_hidden": 48,
            "lr": 1e-3, "epochs": epochs, "bs": bs, "seed": 13,
            "budget_weight": 0.20 if arm == "res_budget" else 0.0,
            "anchor_weight": 0.05 if arm == "res_budget" else 0.0,
        },
        "teacher_coverage": bundle["teacher_cov"],
        "val_summary": final_eval,
        "minutes": round((time.time() - t0) / 60.0, 2),
    }
    F.save_net(net, OUT / f"fastnet_{arm}", info)
    print(f"[{arm}] SAVED fastnet_sha={info['fastnet_sha']} eval={json.dumps(final_eval)}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract_m6":
        extract_m6(int(sys.argv[2]))
    elif cmd == "precompute":
        precompute()
    elif cmd == "train":
        train_arm(sys.argv[2])
    else:
        raise ValueError(cmd)

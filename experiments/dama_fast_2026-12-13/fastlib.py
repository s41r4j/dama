"""DAMA-fast (S3, docs/ROADMAP.md §0), 2026-12-13: a selector cheap enough for ~100 ms on CPU.

Why: the shipped selector cross-encodes the whole 14K-token read cap at question time (ModernBERT-base, ~600 ms on a T4,
~30 s on 4 CPU threads). No kernel trick closes that (S0: fp16 already on; int8 slower). So the token work moves to the
write path, and question time keeps only cheap steps:
  write   each new turn -> ColBERT-small token vectors (answerai-colbert-small-v1, 33M, 96 dims), stored per turn
  read    question -> 32 ColBERT query vectors (~5 ms) + bge-small (already in DamaMemory) -> the usual pool ->
          per pool line: 32 MaxSim values + the pool's 13 features + (line mean * query mean) -> a 2-layer transformer
          over the pool lines (listwise, ~0.1M parameters) -> keep score -> the usual 1,500-token packing.
Trained on the generated data only (M1 Conversation Chronicles + M6 WildChat, as synth_ua), gold-evidence labels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from dama_model.fast import (COLBERT_ID, DIM, D_MAX, N_FEATS, Q_LEN, ColBERT, FastNet,  # noqa: E402,F401  one copy of the model
                             batch_tensors, maxsim)


def loss_fn(logits, labels, mask, pos_weight=4.0, list_weight=0.5, win_logits=None, win_weight=0.2):
    """As selector.selector_loss with optional window head: per-line BCE + multi-positive softmax over the pool."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none",
                                                         pos_weight=torch.tensor(pos_weight, device=logits.device))
    bce = (bce * mask).sum() / mask.sum().clamp(min=1)
    lg = logits.masked_fill(~mask, -1e4)
    pos = (labels > 0) & mask
    has = pos.any(-1)
    if has.any():
        lse_all = torch.logsumexp(lg[has], -1)
        lse_pos = torch.logsumexp(lg[has].masked_fill(~pos[has], -1e4), -1)
        lst = (lse_all - lse_pos).mean()
    else:
        lst = logits.sum() * 0
    loss = bce + list_weight * lst
    if win_logits is not None:
        loss = loss + win_weight * nn.functional.binary_cross_entropy_with_logits(win_logits, has.float())
    return loss


def distill_loss(logits, rows, device):
    """BCE toward the shipped selector's keep-probabilities on the lines it read (row["tp"]: pool-aligned, NaN = no target),
    plus a listwise KL toward its softmax over those lines."""
    B, N = logits.shape
    T = torch.full((B, N), float("nan"))
    for b, r in enumerate(rows):
        if r.get("tp") is not None:
            T[b, :len(r["tp"])] = torch.from_numpy(np.asarray(r["tp"], dtype=np.float32))
    T = T.to(device)
    has = ~torch.isnan(T)
    if not has.any():
        return logits.sum() * 0
    t = torch.nan_to_num(T, nan=0.0)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, t, reduction="none")
    bce = (bce * has).sum() / has.sum()
    tl = torch.logit(t.clamp(1e-4, 1 - 1e-4)).masked_fill(~has, -1e4)
    sl = logits.masked_fill(~has, -1e4)
    rows_has = has.any(-1)
    kl = nn.functional.kl_div(torch.log_softmax(sl[rows_has], -1), torch.softmax(tl[rows_has], -1), reduction="batchmean")
    return bce + 0.5 * kl


def fastnet_sha(state):
    """Use the same state-dict fingerprint as FastSelector.fingerprint."""
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        sha.update(json.dumps((name, list(tensor.shape))).encode())
        sha.update(tensor.detach().cpu().float().numpy().tobytes())
    return sha.hexdigest()[:16]


def save_net(net, d, info):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    info["fastnet_sha"] = fastnet_sha(state)
    weights = d / "fastnet.part.pt"
    metadata = d / "fastnet.part.json"
    torch.save(state, weights)
    metadata.write_text(json.dumps(info, indent=1, default=str))
    weights.replace(d / "fastnet.pt")
    metadata.replace(d / "fastnet.json")

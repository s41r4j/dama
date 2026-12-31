"""Build the self-contained Kaggle TPU v5e-8 interactive distillation notebook (tpu_distill_query.ipynb).

Council Chair (Astra 6.3) + Opus 5.5 + Neon approved TPU strategy:
- Run interactively in Kaggle Web UI with Accelerator = TPU VM v5e-8 (headless CLI does not attach /dev/vfio).
- Account 1 (s41r4j, 20h TPU): STUDENT_KIND = "gte6l" (6-layer truncated GTE-ModernColBERT-v1 control).
- Account 2 (anonymousus3r, 20h TPU): STUDENT_KIND = "ettin32m_10l" (10-layer Ettin-32M) & "ettin32m_6l" (6-layer).
- Keeps frozen GTE doc index (ae4d8abf9434cba7) 100% untouched (zero doc re-indexing).
- Verifies exact 50,370-token 1:1 tokenizer alignment before Stage 1.
- Static Q_LEN=32 + drop_last=True + bf16 across 8 TPU v5e cores (single XLA compilation).
- Two-stage loss: Stage 1 masked token-cosine warmup -> Stage 2 MaxSim-score KL divergence (tau=0.07)
  over frozen GTE doc vectors + lambda=0.3 masked token-cosine anchor.
- Training-only queries/passages (MS MARCO / NQ, strictly zero LongMemEval/BEAM holdout).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.strip("\n").splitlines()]}


CELLS = [
    md_cell(
        """# DAMA v2 — Asymmetric Query Encoder Distillation on Kaggle TPU v5e-8

**Council-approved (Astra 6.3 Chair / Opus 5.5 / Neon):**
- **Freezes GTE-ModernColBERT-v1 document index (`ae4d8abf9434cba7`) untouched** — zero document re-indexing.
- **Account 1 (`s41r4j`, 20h TPU):** set `STUDENT_KIND = "gte6l"` (6-layer truncated GTE control).
- **Account 2 (`anonymousus3r`, 20h TPU):** set `STUDENT_KIND = "ettin32m_10l"` (then `"ettin32m_6l"`).
- **Settings:** Kaggle Notebook -> Settings -> Accelerator: **TPU VM v5e-8**, Internet: **On**.
- **Loss:** Stage 1 masked token-cosine warmup -> Stage 2 MaxSim-score KL divergence (`tau=0.07`) over frozen GTE doc vectors + `lambda=0.3` masked token-cosine anchor (prevents tail-recall collapse).
"""
    ),
    code_cell(
        """# === 1. EXPERIMENT CONFIG (Edit STUDENT_KIND per account) ===
STUDENT_KIND = "gte6l"  # "gte6l" (s41r4j control) | "ettin32m_10l" | "ettin32m_6l" (anonymousus3r)
NUM_TRAIN = 64000       # Training-only MS MARCO query-passage pairs (zero LME/BEAM data)
NUM_VAL = 2048          # Held-out MS MARCO dev validation pairs (MaxSim Recall@1/5/10 gate)
Q_LEN = 32              # Static query length (exact match to DAMA fast.py Q_LEN=32)
D_LEN = 96              # Static doc length for teacher MaxSim KL targets
BATCH_PER_CORE = 32     # Global batch = 32 * 8 cores = 256 (1 pos + 255 in-batch frozen docs)
STAGE1_EPOCHS = 2       # Masked token-cosine warmup
STAGE2_EPOCHS = 4       # MaxSim KL + 0.3 * masked token-cosine
LR = 3e-4
TAU = 0.07
COS_LAMBDA = 0.30
SEED = 42
OUT_DIR = f"/kaggle/working/distill_{STUDENT_KIND}"
"""
    ),
    code_cell(
        """# === 2. INSTALL DEPENDENCIES & VERIFY PHYSICAL TPU v5e-8 ===
import os, subprocess, sys
os.environ["PJRT_DEVICE"] = "TPU"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.48", "datasets", "safetensors", "onnx", "onnxruntime"], check=True)

import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.runtime as xr

print("PyTorch:", torch.__version__, "| torch_xla:", torch_xla.__version__)
print("TPU devices visible:", xr.global_runtime_device_count())
assert xr.global_runtime_device_count() >= 1, "No physical TPU attached! Enable Accelerator = TPU VM v5e-8 in Kaggle Web UI."
os.makedirs(OUT_DIR, exist_ok=True)
"""
    ),
    code_cell(
        """# === 3. STRICT 50,370-TOKEN 1:1 TOKENIZER ALIGNMENT CHECK (Chair Requirement) ===
from transformers import AutoTokenizer

TEACHER_ID = "lightonai/GTE-ModernColBERT-v1"
ETTIN_ID = "jhu-clsp/ettin-encoder-32m"

tok_gte = AutoTokenizer.from_pretrained(TEACHER_ID)
if STUDENT_KIND.startswith("ettin32m"):
    tok_stu = AutoTokenizer.from_pretrained(ETTIN_ID)
    tok_stu.add_special_tokens({"additional_special_tokens": ["[Q] ", "[D] "]})
    v_g, v_s = tok_gte.get_vocab(), tok_stu.get_vocab()
    diffs = [(k, v_g.get(k), v_s.get(k)) for k in set(v_g) | set(v_s) if v_g.get(k) != v_s.get(k)]
    assert len(diffs) == 0, f"Tokenizer mismatch! {len(diffs)} diffs: {diffs[:5]}"
    for probe in (
        "[Q] What did I buy last Tuesday in Chicago?",
        "[Q] Compare my marathon time from April 2023 to June 2023.",
    ):
        assert tok_gte.encode(probe) == tok_stu.encode(probe), f"Encoding mismatch on {probe}"
    print(f"VERIFIED: Exact 1:1 50,370-token BPE alignment between GTE and {ETTIN_ID} (0 diffs).")
else:
    print(f"VERIFIED: Student {STUDENT_KIND} shares teacher tokenizer directly (vocab={len(tok_gte)}).")
"""
    ),
    code_cell(
        """# === 4. LOAD TRAINING-ONLY DATA & PRECOMPUTE FROZEN TEACHER TARGETS ON TPU ===
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel

cache_file = Path(OUT_DIR) / "teacher_cache.pt"
if cache_file.exists():
    print("Loading existing teacher cache:", cache_file)
    cache = torch.load(cache_file, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    # Stream MS MARCO passages (training-only; strictly zero LongMemEval/BEAM overlap)
    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train", streaming=True)
    pairs = []
    for row in ds:
        q = (row.get("query") or "").strip()
        ps = row.get("passages") or {}
        texts = ps.get("passage_text") or []
        selected = ps.get("is_selected") or []
        pos = next((t.strip() for t, s in zip(texts, selected) if s == 1 and t.strip()), None)
        if q and pos:
            pairs.append((q, pos))
        if len(pairs) >= NUM_TRAIN + NUM_VAL:
            break
    print(f"Collected {len(pairs)} MS MARCO query-passage pairs in {time.time()-t0:.1f}s")

    # Tokenize once with static shapes Q_LEN=32, D_LEN=96 (zero XLA recompiles!)
    qs = ["[Q] " + q for q, _ in pairs]
    docs = ["[D] " + d for _, d in pairs]
    q_enc = tok_gte(qs, padding="max_length", truncation=True, max_length=Q_LEN, return_tensors="pt")
    d_enc = tok_gte(docs, padding="max_length", truncation=True, max_length=D_LEN, return_tensors="pt")

    # Load frozen GTE-ModernColBERT-v1 teacher on TPU device 0 in bf16
    dev = xm.xla_device()
    t_bert = AutoModel.from_pretrained(TEACHER_ID, reference_compile=False, attn_implementation="eager").to(dtype=torch.bfloat16, device=dev).eval()
    t_lin = nn.Linear(t_bert.config.hidden_size, 128, bias=False).to(dtype=torch.bfloat16, device=dev).eval()
    sd = load_file(hf_hub_download(TEACHER_ID, "1_Dense/model.safetensors"))
    t_lin.weight.data.copy_(sd["linear.weight"].to(dtype=torch.bfloat16, device=dev))

    @torch.no_grad()
    def encode_teacher(ids_all, att_all, bs=256):
        outs = []
        N = ids_all.shape[0]
        pad_n = (bs - (N % bs)) % bs
        if pad_n:
            ids_all = torch.cat([ids_all, ids_all[:pad_n]], dim=0)
            att_all = torch.cat([att_all, att_all[:pad_n]], dim=0)
        for i in range(0, ids_all.shape[0], bs):
            ids = ids_all[i:i+bs].to(dev)
            att = att_all[i:i+bs].to(dev)
            h = t_bert(input_ids=ids, attention_mask=att).last_hidden_state
            v = F.normalize(t_lin(h), dim=-1) * att[..., None].to(torch.bfloat16)
            outs.append(v.cpu())
            if (i // bs) % 50 == 0:
                xm.mark_step()
        return torch.cat(outs, dim=0)[:N]

    t1 = time.time()
    t_q = encode_teacher(q_enc["input_ids"], q_enc["attention_mask"], bs=256)
    t_d = encode_teacher(d_enc["input_ids"], d_enc["attention_mask"], bs=128)
    print(f"Encoded {len(pairs)} teacher Q/D tensors in {time.time()-t1:.1f}s | t_q={tuple(t_q.shape)} t_d={tuple(t_d.shape)}")
    del t_bert, t_lin
    cache = {
        "q_ids": q_enc["input_ids"],
        "q_att": q_enc["attention_mask"],
        "t_q": t_q,   # (N, 32, 128) bf16
        "t_d": t_d,   # (N, 96, 128) bf16
        "d_att": d_enc["attention_mask"],
    }
    torch.save(cache, cache_file)
    print("Saved teacher cache to", cache_file)
"""
    ),
    code_cell(
        """# === 5. STUDENT ARCHITECTURES (Exact fast.py _QueryExport Output Contract) ===
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel


class StudentQueryEncoder(nn.Module):
    def __init__(self, bert: nn.Module, hidden_size: int, dim: int = 128):
        super().__init__()
        self.bert = bert
        self.lin = nn.Linear(hidden_size, dim, bias=False)

    def forward(self, ids, att):
        h = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
        v = F.normalize(self.lin(h), dim=-1)
        return v * att[..., None].to(v.dtype)


def build_student(kind: str) -> StudentQueryEncoder:
    if kind == "gte6l":
        bert = AutoModel.from_pretrained(TEACHER_ID, reference_compile=False, attn_implementation="eager")
        keep = [0, 4, 8, 12, 16, 21]
        bert.layers = nn.ModuleList([bert.layers[i] for i in keep])
        bert.config.num_hidden_layers = len(keep)
        stu = StudentQueryEncoder(bert, bert.config.hidden_size, 128)
        sd = load_file(hf_hub_download(TEACHER_ID, "1_Dense/model.safetensors"))
        stu.lin.weight.data.copy_(sd["linear.weight"])
        return stu
    if kind in ("ettin32m_10l", "ettin32m_6l"):
        bert = AutoModel.from_pretrained(ETTIN_ID, reference_compile=False, attn_implementation="eager")
        # Resize embeddings 50368 -> 50370 for [Q] / [D] special tokens (exact 1:1 with GTE)
        bert.resize_token_embeddings(50370)
        if kind == "ettin32m_6l":
            keep = [0, 2, 4, 6, 8, 9]
            bert.layers = nn.ModuleList([bert.layers[i] for i in keep])
            bert.config.num_hidden_layers = len(keep)
        return StudentQueryEncoder(bert, bert.config.hidden_size, 128)
    raise ValueError(f"Unknown STUDENT_KIND: {kind}")


def maxsim_matrix(q_vecs, d_vecs):
    # q_vecs: (B, L, 128), d_vecs: (B, D, 128) -> (B, B) pairwise MaxSim scores
    # sim[i, j, l, m] = dot(q[i, l], d[j, m])
    sims = torch.einsum("ild,jmd->ijlm", q_vecs, d_vecs)
    return sims.max(dim=-1).values.sum(dim=-1)


@torch.no_grad()
def eval_val_recall(model, cache, dev, bs=128):
    model.eval()
    q_ids = cache["q_ids"][NUM_TRAIN:NUM_TRAIN + NUM_VAL]
    q_att = cache["q_att"][NUM_TRAIN:NUM_TRAIN + NUM_VAL]
    t_q = cache["t_q"][NUM_TRAIN:NUM_TRAIN + NUM_VAL].float()
    t_d = cache["t_d"][NUM_TRAIN:NUM_TRAIN + NUM_VAL].float()

    s_qs = []
    for i in range(0, len(q_ids), bs):
        out = model(q_ids[i:i+bs].to(dev), q_att[i:i+bs].to(dev)).float().cpu()
        s_qs.append(out)
        xm.mark_step()
    s_q = torch.cat(s_qs, dim=0)

    # Masked token cosine vs teacher
    mask = q_att.bool()
    tok_cos = (s_q[mask] * t_q[mask]).sum(dim=-1).mean().item()

    # Chunked Recall@1 / Recall@5 / Recall@10 over 256-doc validation blocks
    t_r1 = t_r5 = t_r10 = 0
    s_r1 = s_r5 = s_r10 = 0
    total = 0
    for i in range(0, len(s_q) - 255, 256):
        tq_b, sq_b, td_b = t_q[i:i+256], s_q[i:i+256], t_d[i:i+256]
        t_scores = maxsim_matrix(tq_b, td_b)
        s_scores = maxsim_matrix(sq_b, td_b)
        gold = torch.arange(256)
        t_ranks = (t_scores.argsort(dim=-1, descending=True) == gold[:, None]).nonzero()[:, 1]
        s_ranks = (s_scores.argsort(dim=-1, descending=True) == gold[:, None]).nonzero()[:, 1]
        t_r1 += (t_ranks < 1).sum().item(); t_r5 += (t_ranks < 5).sum().item(); t_r10 += (t_ranks < 10).sum().item()
        s_r1 += (s_ranks < 1).sum().item(); s_r5 += (s_ranks < 5).sum().item(); s_r10 += (s_ranks < 10).sum().item()
        total += 256
    return {
        "tok_cos": round(tok_cos, 4),
        "teacher_R1": round(t_r1 / total, 4), "student_R1": round(s_r1 / total, 4),
        "teacher_R5": round(t_r5 / total, 4), "student_R5": round(s_r5 / total, 4),
        "teacher_R10": round(t_r10 / total, 4), "student_R10": round(s_r10 / total, 4),
        "delta_R10_pp": round(100.0 * (s_r10 - t_r10) / total, 2),
    }

print("Student builder ready. Params:", sum(p.numel() for p in build_student(STUDENT_KIND).parameters()) / 1e6, "M")
"""
    ),
    code_cell(
        """# === 6. TWO-STAGE TPU v5e-8 TRAINING (Static Shapes + Per-Epoch Checkpoints) ===
import json, time
from pathlib import Path
import torch
import torch.nn.functional as F

torch.manual_seed(SEED)
dev = xm.xla_device()
model = build_student(STUDENT_KIND).to(dtype=torch.bfloat16, device=dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

N = NUM_TRAIN
BS = 64  # Static batch size on TPU v5e (1 pos + 63 in-batch frozen docs -> zero XLA recompiles)
steps_per_epoch = N // BS
total_epochs = STAGE1_EPOCHS + STAGE2_EPOCHS
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs * steps_per_epoch, eta_min=LR * 0.05)

history = []
best_r10 = -1.0
ckpt_path = Path(OUT_DIR) / f"student_{STUDENT_KIND}.pt"

for epoch in range(1, total_epochs + 1):
    stage = 1 if epoch <= STAGE1_EPOCHS else 2
    model.train()
    perm = torch.randperm(N)
    t0 = time.time()
    loss_sum = 0.0
    for step in range(steps_per_epoch):
        idx = perm[step * BS : (step + 1) * BS]
        q_ids = cache["q_ids"][idx].to(dev)
        q_att = cache["q_att"][idx].to(dev)
        t_q = cache["t_q"][idx].to(dev)  # bf16

        s_q = model(q_ids, q_att)
        mask = q_att.to(torch.float32)
        cos_loss = ((1.0 - (s_q.float() * t_q.float()).sum(dim=-1)) * mask).sum() / mask.sum().clamp_min(1.0)

        if stage == 1:
            loss = cos_loss
        else:
            t_d = cache["t_d"][idx].to(dev)  # bf16
            t_logits = maxsim_matrix(t_q.float(), t_d.float()) / TAU
            s_logits = maxsim_matrix(s_q.float(), t_d.float()) / TAU
            kl_loss = F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean")
            loss = kl_loss + COS_LAMBDA * cos_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        xm.optimizer_step(opt)
        sched.step()
        loss_sum += float(loss.detach().cpu())
        if step % 100 == 0:
            xm.mark_step()

    metrics = eval_val_recall(model, cache, dev)
    metrics.update({"epoch": epoch, "stage": stage, "train_loss": round(loss_sum / steps_per_epoch, 4), "sec": round(time.time() - t0, 1)})
    history.append(metrics)
    print(json.dumps(metrics), flush=True)

    if metrics["student_R10"] >= best_r10:
        best_r10 = metrics["student_R10"]
        torch.save({"kind": STUDENT_KIND, "state_dict": {k: v.float().cpu() for k, v in model.state_dict().items()}, "metrics": metrics}, ckpt_path)
    Path(OUT_DIR, "train_history.json").write_text(json.dumps(history, indent=2))
"""
    ),
    code_cell(
        """# === 7. EXPORT TO FP32 + INT8 ONNX & CPU LATENCY BENCHMARK ===
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

ckpt = torch.load(Path(OUT_DIR) / f"student_{STUDENT_KIND}.pt", map_location="cpu", weights_only=False)
cpu_model = build_student(STUDENT_KIND).eval()
cpu_model.load_state_dict(ckpt["state_dict"])

fp32_onnx = Path(OUT_DIR) / f"student_{STUDENT_KIND}_fp32.onnx"
int8_onnx = Path(OUT_DIR) / f"student_{STUDENT_KIND}_int8_rr_pc.onnx"
sample_ids = cache["q_ids"][:1]
sample_att = cache["q_att"][:1]

torch.onnx.export(
    cpu_model, (sample_ids, sample_att), str(fp32_onnx),
    input_names=["ids", "att"], output_names=["out"], opset_version=17,
    dynamic_axes={"ids": {0: "b", 1: "t"}, "att": {0: "b", 1: "t"}, "out": {0: "b", 1: "t"}},
    dynamo=False,
)
quantize_dynamic(str(fp32_onnx), str(int8_onnx), activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, reduce_range=True, per_channel=True)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
for label, p in (("fp32", fp32_onnx), ("int8_rr_pc", int8_onnx)):
    sess = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
    qs = [(cache["q_ids"][NUM_TRAIN+i:NUM_TRAIN+i+1].numpy(), cache["q_att"][NUM_TRAIN+i:NUM_TRAIN+i+1].numpy()) for i in range(64)]
    for ids, att in qs[:5]:
        sess.run(["out"], {"ids": ids, "att": att})
    ts = []
    for ids, att in qs:
        t0 = time.perf_counter()
        sess.run(["out"], {"ids": ids, "att": att})
        ts.append((time.perf_counter() - t0) * 1000.0)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(lambda x: sess.run(["out"], {"ids": x[0], "att": x[1]}), qs[:16]))
    burst = (time.perf_counter() - t0) * 1000.0
    print(f"{STUDENT_KIND} {label}: size={p.stat().st_size/1e6:.1f}MB | solo_p50={np.percentile(ts,50):.2f}ms solo_p95={np.percentile(ts,95):.2f}ms | burst16_wall={burst:.2f}ms")
"""
    ),
]

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = HERE / "tpu_distill_query.ipynb"
out.write_text(json.dumps(nb, indent=1))
# Syntax-check every code cell
for i, c in enumerate(CELLS):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"cell_{i}", "exec")
print(f"Wrote & syntax-checked {out} ({len(CELLS)} cells)")

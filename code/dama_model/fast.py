"""DAMA-fast: a selector cheap enough for ~100 ms on CPU (Phase 3, pillar 1; experiments/dama_fast_2026-12-13).

The shipped selector (DAMA-M) cross-encodes the whole 14K-token read cap at question time. DAMA-fast moves the token
work to the write path:
  write  each new turn -> ColBERT-small token vectors (answerai-colbert-small-v1, Apache-2.0; 96 dims), kept per turn
  read   question -> 32 ColBERT query vectors -> per pool line: 32 MaxSim values, the pool's 13 features and
         (line mean x query mean) -> FastNet, a 2-layer transformer over the pool lines -> one keep score per pool line
Use: DamaMemory(..., fast=FastSelector.load(dir)). It scores every pool line (no read cap), then the usual packing.
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import TimeoutError as FutureTimeout
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import torch
from torch import nn

COLBERT_ID = "answerdotai/answerai-colbert-small-v1"
GTE_ID = "lightonai/GTE-ModernColBERT-v1"                  # Apache-2.0, ModernBERT-base, 128 dims
Q_LEN, D_MAX, DIM = 32, 300, 96
SKIP = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"                  # GTE: document punctuation tokens get no vector (as PyLate)
N_FEATS = 13                                               # dama_agent.hybrid.FEATURES_V2
_ONNX_LOCK = Lock()


def onnx_session(module, sample: tuple, path, threads=None, *, quantize: str = "fp32", meta: dict | None = None,
                 spin: bool = False):
    """CPU query encoder session, reusing an export only when its metadata matches."""
    if quantize not in ("fp32", "int8"):
        raise ValueError(f"Unsupported ONNX quantization: {quantize!r}")
    import onnxruntime as ort

    path = Path(path)
    sidecar = path.with_name(path.name + ".meta.json")
    metadata = json.dumps({"quantize": quantize, **(meta or {})}, sort_keys=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = int(threads or torch.get_num_threads()), 1
    # Let idle workers yield by default when several encoders share a CPU.
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with _ONNX_LOCK:
        try:
            cached = path.exists() and json.loads(sidecar.read_text()) == json.loads(metadata)
        except (OSError, ValueError):
            cached = False
        if not cached:
            if quantize == "int8":
                try:
                    from onnxruntime.quantization import QuantType, quantize_dynamic
                except ImportError as exc:
                    raise ImportError("INT8 ONNX export requires onnxruntime.quantization") from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as staging:
                tmp_fp32 = Path(staging) / "fp32.onnx"
                torch.onnx.export(
                    module.eval(), sample, str(tmp_fp32), input_names=["ids", "att"], output_names=["out"],
                    opset_version=17, dynamic_axes={"ids": {0: "b", 1: "t"}, "att": {0: "b", 1: "t"}, "out": {0: "b"}},
                    dynamo=False,
                )
                tmp = tmp_fp32
                if quantize == "int8":
                    tmp = Path(staging) / "int8.onnx"
                    quantize_dynamic(str(tmp_fp32), str(tmp), weight_type=QuantType.QInt8)
                tmp_meta = Path(staging) / sidecar.name
                tmp_meta.write_text(metadata)
                sidecar.unlink(missing_ok=True)
                tmp.replace(path)
                tmp_meta.replace(sidecar)
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def _tensor_bytes(tensor):
    return tensor.detach().cpu().float().numpy().tobytes()


class _QueryExport(nn.Module):
    """ColBERT query side as one graph: encoder -> linear -> L2 norm (-> padding zeroed, gte)."""
    def __init__(self, cb):
        super().__init__()
        self.bert, self.lin, self.gte = cb.bert, cb.lin, cb.kind == "gte"

    def forward(self, ids, att):
        v = torch.nn.functional.normalize(self.lin(self.bert(input_ids=ids, attention_mask=att).last_hidden_state), dim=-1)
        return v * att[..., None].to(v.dtype) if self.gte else v


class ColBERT:
    """A ColBERT without pylate. kind "small": answerai-colbert-small-v1, BERT + linear 384->96, [unused0]/[unused1]
    markers, query [MASK] padding. kind "gte": GTE-ModernColBERT-v1, ModernBERT + linear 768->128, [Q]/[D] markers, no
    query expansion (padding query positions are zero vectors, so their MaxSim is 0), punctuation skipped in documents.
    path: a fine-tuned copy saved by save() (bert/ + linear.pt [+ colbert.json]); None = the released weights."""

    def __init__(self, device="cpu", path=None, kind=None, pool_factor: int | None = None):
        from transformers import AutoTokenizer, BertConfig, BertModel
        self.device, self._q_sess = device, None
        cfg = {}
        if path is not None and (Path(path) / "colbert.json").exists():
            cfg = json.loads((Path(path) / "colbert.json").read_text())
            kind = cfg.get("kind", kind)
        self.saved_fingerprint = cfg.get("fingerprint")
        self.kind = kind or "small"
        self.pool_factor = int((cfg.get("pool_factor", 1) if pool_factor is None else pool_factor) or 1)
        if self.kind == "gte":
            self._init_gte(path)
            return
        if path is None:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            self.tok = AutoTokenizer.from_pretrained(COLBERT_ID)
            cfg = BertConfig.from_pretrained(COLBERT_ID)
            sd = load_file(hf_hub_download(COLBERT_ID, "model.safetensors"))
            self.bert = BertModel(cfg, add_pooling_layer=False)
            self.bert.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("bert.") and "pooler" not in k})
            w = sd["linear.weight"]
        else:
            p = Path(path)
            self.tok = AutoTokenizer.from_pretrained(p / "bert")
            self.bert = BertModel.from_pretrained(p / "bert", add_pooling_layer=False)
            w = torch.load(p / "linear.pt", map_location="cpu")
        self.lin = nn.Linear(self.bert.config.hidden_size, w.shape[0], bias=False)
        self.lin.weight.data = w.clone()
        self.bert.to(device).eval(); self.lin.to(device).eval()
        self.q_id, self.d_id = self.tok.convert_tokens_to_ids("[unused0]"), self.tok.convert_tokens_to_ids("[unused1]")
        self.dim, self.skip = w.shape[0], set()

    def _init_gte(self, path):
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        is_xla = str(self.device).startswith("xla")
        if path is None:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            src = GTE_ID
            self.tok = AutoTokenizer.from_pretrained(src)
            w = next(iter(load_file(hf_hub_download(GTE_ID, "1_Dense/model.safetensors")).values()))
        else:
            p = Path(path)
            src = p / "bert"
            self.tok = AutoTokenizer.from_pretrained(src)
            w = torch.load(p / "linear.pt", map_location="cpu")
        cfg = AutoConfig.from_pretrained(src)
        opts = {}
        if cfg.model_type == "bert":
            # BERT-compatible checkpoints can omit the unused pooler. Keep its random weights out of the model.
            opts["add_pooling_layer"] = False
        if is_xla:
            if hasattr(cfg, "reference_compile"):
                cfg.reference_compile = False
            opts["attn_implementation"] = "eager"
        self.bert = AutoModel.from_pretrained(src, config=cfg, **opts)
        self.lin = nn.Linear(self.bert.config.hidden_size, w.shape[0], bias=False)
        self.lin.weight.data = w.clone().float()
        self.bert.to(self.device).eval(); self.lin.to(self.device).eval()
        self.q_id, self.d_id = self.tok.convert_tokens_to_ids("[Q] "), self.tok.convert_tokens_to_ids("[D] ")
        self.dim = w.shape[0]
        self.skip = {self.tok.convert_tokens_to_ids(c) for c in SKIP} - {self.tok.unk_token_id}

    def save(self, path):
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        self.bert.save_pretrained(p / "bert"); self.tok.save_pretrained(p / "bert")
        torch.save(self.lin.weight.data.cpu(), p / "linear.pt")
        pf = int(getattr(self, "pool_factor", 1) or 1)
        (p / "colbert.json").write_text(json.dumps({
            "kind": self.kind, "dim": self.dim, "pool_factor": pf, "fingerprint": self.fingerprint(),
        }))

    def fingerprint(self) -> str:
        try:
            vocab_size = len(self.tok)
        except TypeError:
            vocab_size = self.tok.vocab_size
        params = list(self.bert.parameters())
        meta = (self.kind, self.dim, getattr(self, "pool_factor", 1), vocab_size, len(params))
        sha = hashlib.sha256(json.dumps(meta).encode())
        sha.update(_tensor_bytes(self.lin.weight.data))
        if params:
            sha.update(_tensor_bytes(params[0]))
            sha.update(_tensor_bytes(params[-1]))
        return sha.hexdigest()[:16]

    def forward(self, ids, att):
        """Normalised token vectors (B, T, dim), with gradients (fine-tuning). gte: padding positions are zero."""
        att = att.to(self.device)
        h = self.bert(input_ids=ids.to(self.device), attention_mask=att).last_hidden_state
        v = torch.nn.functional.normalize(self.lin(h), dim=-1)
        return v * att[..., None].to(v.dtype) if self.kind == "gte" else v

    @torch.no_grad()
    def _run(self, ids, att):
        dev = str(self.device)
        if self.kind == "gte" and dev.startswith("cuda"):     # fp16 on GPU (the small model stays fp32, as its rows)
            with torch.autocast("cuda", dtype=torch.float16):
                return self.forward(ids, att).float()
        if dev.startswith("xla"):
            with torch.autocast("xla", dtype=torch.bfloat16):
                return self.forward(ids, att).float()
        return self.forward(ids, att)

    def q_batch(self, qs):
        t = self.tok(list(qs), add_special_tokens=False, truncation=True, max_length=Q_LEN - 3)["input_ids"]
        gte = self.kind == "gte"
        # Assemble short rows on the host before handing both tensors to the encoder.
        ids = np.full((len(t), Q_LEN), self.tok.pad_token_id if gte else self.tok.mask_token_id, dtype=np.int64)
        att = np.zeros_like(ids) if gte else np.ones_like(ids)
        for b, x in enumerate(t):
            row = [self.tok.cls_token_id, self.q_id] + x + [self.tok.sep_token_id]
            ids[b, :len(row)] = row
            att[b, :len(row)] = 1
        return torch.from_numpy(ids), torch.from_numpy(att)

    def d_batch(self, texts, pad_to=None):
        """(ids, attention, lengths) for doc texts, padded to the longest (or static bucket via pad_to)."""
        texts = list(texts)
        if not texts:
            return torch.zeros((0, 0), dtype=torch.long), torch.zeros((0, 0), dtype=torch.long), []
        t = self.tok(texts, add_special_tokens=False, truncation=True, max_length=D_MAX - 3)["input_ids"]
        rows = [[self.tok.cls_token_id, self.d_id] + x + [self.tok.sep_token_id] for x in t]
        if not rows:
            return torch.zeros((0, 0), dtype=torch.long), torch.zeros((0, 0), dtype=torch.long), []
        L = max(map(len, rows))
        if isinstance(pad_to, int) and not isinstance(pad_to, bool):
            L = max(L, pad_to)
        elif isinstance(pad_to, (tuple, list)) and pad_to:
            L = min((b for b in sorted(pad_to) if b >= L), default=L)
        ids = torch.full((len(rows), L), self.tok.pad_token_id or 0, dtype=torch.long); att = torch.zeros_like(ids)
        for b, r in enumerate(rows):
            ids[b, :len(r)] = torch.tensor(r); att[b, :len(r)] = 1
        return ids, att, [len(r) for r in rows]

    def use_onnx(self, path, threads=None, *, quantize: str = "fp32", spin: bool = False):
        """Run the CPU query encoder through ONNX Runtime."""
        if quantize not in ("fp32", "int8"):
            raise ValueError(f"Unsupported ONNX quantization: {quantize!r}")
        ids, att = self.q_batch(["a short example question", "another, slightly longer example question"])
        L = int(att.sum(1).max()) if self.kind == "gte" else Q_LEN
        self._q_sess = onnx_session(
            _QueryExport(self), (ids[:, :L], att[:, :L]), path, threads, quantize=quantize,
            meta={"colbert_sha": self.fingerprint(), "kind": self.kind, "dim": self.dim}, spin=spin,
        )
        return self

    def _runq(self, ids, att) -> np.ndarray:
        if self._q_sess is not None:
            return self._q_sess.run(None, {"ids": ids.numpy(), "att": att.numpy()})[0]
        return self._run(ids, att).float().cpu().numpy()

    @torch.no_grad()
    def prepare_query_graphs(self, sizes=(1, 2, 4, 8, 16)):
        """Capture fixed-width CUDA query batches before serving an immutable GTE model.

        Replays use independent pools and a shared stream. Unregistered batch sizes stay eager.
        Call only while the GPU is idle, before starting inference workers.
        """
        if self.kind != "gte" or not str(self.device).startswith("cuda") or self._q_sess is not None:
            raise ValueError("Query graphs require CUDA GTE without ONNX")
        if self.bert.training or self.lin.training or not sizes or any(n < 1 for n in sizes):
            raise ValueError("Query graphs require eval mode and positive batch sizes")
        graphs = {}
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for n in sorted(set(sizes), reverse=True):
                    ids, att = (x.to(self.device) for x in self.q_batch(["a short query"] * n))
                    for _ in range(3):
                        self._run(ids, att)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = self._run(ids, att)
                    graphs[n] = graph, ids, att, result
                stream.synchronize()
        self._query_graphs = graphs, stream, Lock()

    def queries(self, qs) -> np.ndarray:
        """(n, 32, dim) float32."""
        qs = list(qs)
        if not qs:
            return np.zeros((0, Q_LEN, self.dim), dtype=np.float32)
        ids, att = self.q_batch(qs)
        captured = getattr(self, "_query_graphs", None)
        if captured is not None and len(qs) in captured[0]:
            graphs, stream, lock = captured
            graph, static_ids, static_att, output = graphs[len(qs)]
            with lock, torch.cuda.stream(stream):
                static_ids.copy_(ids, non_blocking=True)
                static_att.copy_(att, non_blocking=True)
                graph.replay()
                return output.cpu().numpy()
        if self.kind == "gte":                           # padding is masked and zeroed: encode only up to the longest question
            L = Q_LEN if str(self.device).startswith("xla") else int(att.sum(1).max())
            out = np.zeros((len(ids), Q_LEN, self.dim), dtype=np.float32)
            out[:, :L] = self._runq(ids[:, :L], att[:, :L])
            return out
        return self._runq(ids, att)

    def docs(self, texts, batch=64, pad_to=None) -> list[np.ndarray]:
        """One (n_tokens, dim) float16 array per text ([CLS], [D] and [SEP] included, padding dropped)."""
        if not texts:
            return []
        texts = list(texts)
        lens = [len(x) for x in texts]
        order = sorted(range(len(texts)), key=lambda i: lens[i])
        out = [None] * len(texts)
        pf = int(getattr(self, "pool_factor", 1) or 1)
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            ids, att, n = self.d_batch([texts[i] for i in part], pad_to=pad_to)
            v = self._run(ids, att).half().cpu().numpy()
            for b, i in enumerate(part):
                if self.skip:
                    keep = [j for j in range(n[b]) if int(ids[b, j]) not in self.skip]
                    arr = v[b, keep]
                else:
                    arr = v[b, :n[b]]
                out[i] = pool_tokens(arr, pf) if pf > 1 else arr
        return out

    def embed_queries(self, qs) -> np.ndarray:
        """Dense L2-normalized query embeddings (n, dim) float32 from ColBERT query token vectors."""
        return self.query_with_dense(qs)[1]

    def query_with_dense(self, qs) -> tuple[np.ndarray, np.ndarray]:
        """Encode query tokens once and derive the dense query vectors from them."""
        qs = list(qs)
        if not qs:
            return np.zeros((0, Q_LEN, self.dim), np.float32), np.zeros((0, self.dim), np.float32)
        qv = self.queries(qs)
        if self.kind == "gte":
            _, att = self.q_batch(qs)
            m = att.numpy().astype(np.float32)[..., None]
            s = (qv * m).sum(axis=1)
        else:
            s = qv.mean(axis=1)
        s = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
        return qv, s.astype(np.float32)

    def embed_docs(self, texts, batch=64) -> np.ndarray:
        """Dense L2-normalized document embeddings (n, dim) float32 from ColBERT doc token vectors."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        dvs = self.docs(texts, batch=batch)
        s = np.stack([v.astype(np.float32).mean(0) if len(v) else np.zeros(self.dim, dtype=np.float32) for v in dvs])
        s = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)
        return s.astype(np.float32)


def pool_tokens(vecs: np.ndarray, factor: int = 1, keep_prefix: int = 2) -> np.ndarray:
    """Adjacent hierarchical token pooling: preserves prefix tokens and merges most-similar adjacent body tokens."""
    if factor <= 1 or len(vecs) <= keep_prefix + factor:
        return vecs
    body = vecs[keep_prefix:].astype(np.float32)
    target = max(1, (len(body) + factor - 1) // factor)
    clusters = [v.copy() for v in body]
    sizes = [1] * len(body)
    sims = [float(np.dot(clusters[k], clusters[k + 1])) for k in range(len(clusters) - 1)]
    while len(clusters) > target:
        i = int(np.argmax(sims))
        merged = clusters[i] * sizes[i] + clusters[i + 1] * sizes[i + 1]
        norm = float(np.linalg.norm(merged))
        clusters[i] = merged / norm if norm > 1e-12 else merged
        sizes[i] += sizes[i + 1]
        del clusters[i + 1]
        del sizes[i + 1]
        del sims[i]
        if i > 0:
            sims[i - 1] = float(np.dot(clusters[i - 1], clusters[i]))
        if i < len(clusters) - 1:
            sims[i] = float(np.dot(clusters[i], clusters[i + 1]))
    return np.concatenate([vecs[:keep_prefix].astype(vecs.dtype), np.stack(clusters).astype(vecs.dtype)], axis=0)


def colbert_scores(cb: ColBERT, qi: torch.Tensor, qa: torch.Tensor, di: torch.Tensor, da: torch.Tensor,
                   owners: torch.Tensor) -> torch.Tensor:
    """Canonical differentiable ColBERT MaxSim score (N_d,), respecting GTE query masks and document skip tokens."""
    if di.shape[0] == 0:
        return torch.zeros((0,), device=cb.device, dtype=torch.float32)
    Q = cb.forward(qi, qa)
    D = cb.forward(di, da)
    d_valid = da.to(Q.device).bool()
    if cb.skip:
        di_dev = di.to(Q.device)
        skip_ids = torch.tensor(sorted(cb.skip), device=Q.device, dtype=di.dtype)
        is_skip = (di_dev[..., None] == skip_ids).any(-1) if str(Q.device).startswith("xla") else torch.isin(di_dev, skip_ids)
        d_valid = d_valid & ~is_skip
    if d_valid.shape[1] > 0:
        d_valid[:, 0] = True
    own = owners.to(device=Q.device, dtype=torch.long)
    sim = torch.einsum("nqd,ntd->nqt", Q.float()[own], D.float()).masked_fill(~d_valid[:, None, :], -1e4)
    mx = sim.max(-1).values
    if cb.kind == "gte":
        q_valid = qa.to(Q.device).bool()[own]
        mx = mx.masked_fill(~q_valid, 0.0)
        denom = q_valid.sum(-1).clamp(min=1).float()
    else:
        denom = float(Q.shape[1])
    return mx.sum(-1) / denom


def maxsim(qv: np.ndarray, line_vecs) -> np.ndarray:
    """(n_lines, 32): for each query vector, its best cosine over the line's token vectors."""
    if not len(line_vecs):
        return np.zeros((0, qv.shape[0]), dtype=np.float32)
    cat = np.concatenate(line_vecs).astype(np.float32)
    starts = np.cumsum([0] + [len(v) for v in line_vecs[:-1]])
    return np.maximum.reduceat(cat @ qv.T, starts, axis=0)


class FastNet(nn.Module):
    """Listwise scorer over one pool: per line [features, MaxSim profile, line-mean x query-mean] -> transformer -> logit."""

    def __init__(self, d=128, layers=2, heads=4, dim=DIM, dropout=0.1, pos=False, win_head=False,
                 residual_dim: int = 0, residual_hidden: int = 48):
        super().__init__()
        self.pos = pos                                     # learned embeddings of the line's rank from the start and from the end of the pool
        if pos:
            self.pos_a, self.pos_b = nn.Embedding(512, d), nn.Embedding(512, d)
        n_in = N_FEATS + Q_LEN + 4 + dim
        self.inp = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.LayerNorm(d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)
        self.has_win_head = bool(win_head)
        if self.has_win_head:
            self.win = nn.Linear(d, 1)
        self.register_buffer("mu", torch.zeros(N_FEATS)); self.register_buffer("sd", torch.ones(N_FEATS))
        self.residual_dim = int(residual_dim or 0)
        self.residual_hidden = int(residual_hidden or 48)
        if self.residual_dim > 0:
            last = nn.Linear(self.residual_hidden, 1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.res_mlp = nn.Sequential(nn.Linear(d + self.residual_dim, self.residual_hidden), nn.GELU(), last)
            self.register_buffer("res_mu", torch.zeros(self.residual_dim))
            self.register_buffer("res_sd", torch.ones(self.residual_dim))

    def encode_pool(self, feats, ms, inter, cap, cost, mask):
        """Run the base FastNet transformer and return (hidden (B,N,d), base_logits (B,N))."""
        f = (feats - self.mu) / self.sd
        top = ms.sort(dim=-1, descending=True).values
        extra = torch.stack([ms.mean(-1), top[..., :4].mean(-1), cap.float(), torch.log1p(cost.float()) / 5], -1)
        x = self.inp(torch.cat([f, ms, extra, inter], -1))
        if self.pos:                                       # pool lines are in history order
            a = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)
            b = (mask.sum(1, keepdim=True) - 1 - a).clamp(min=0)
            x = x + self.pos_a(a.clamp(max=511)) + self.pos_b(b.clamp(max=511))
        x = self.enc(x, src_key_padding_mask=~mask)
        return x, self.out(x).squeeze(-1)

    def apply_residual(self, hidden, base_logits, res_feats):
        rf = (res_feats - self.res_mu) / self.res_sd
        delta = 1.5 * torch.tanh(self.res_mlp(torch.cat([hidden, rf], dim=-1)).squeeze(-1))
        return base_logits + delta

    def forward(self, feats, ms, inter, cap, cost, mask, return_win: bool = False, res_feats=None):
        """feats (B,N,13), ms (B,N,32), inter (B,N,dim), cap/cost (B,N), mask (B,N) True = real line."""
        x, logits = self.encode_pool(feats, ms, inter, cap, cost, mask)
        if self.residual_dim > 0 and res_feats is not None:
            logits = self.apply_residual(x, logits, res_feats)
        if not return_win:
            return logits
        if self.has_win_head:
            has_any = mask.any(1)
            pooled = torch.where(has_any[:, None], x.masked_fill(~mask[..., None], -1e4).max(1).values,
                                 torch.zeros_like(x[:, 0]))
            w = self.win(pooled).squeeze(-1)
        else:
            w = None
        return logits, w


def batch_tensors(rows, device, line_means):
    """rows: dicts with feats (N,13), ms (N,32), qmean (96,), hid, idx, cap, cost[, labels]; line_means: hid -> (n, 96)."""
    B, N = len(rows), max(len(r["idx"]) for r in rows)
    if all(torch.is_tensor(r["ms"]) for r in rows):
        # Pack metadata once on the host and pad MaxSim directly on the GPU.
        dim = len(rows[0]["qmean"])
        meta = np.zeros((B, N, N_FEATS + dim + 4), np.float32)
        for b, row in enumerate(rows):
            a = meta[b, :len(row["idx"])]
            a[:, :N_FEATS] = row["feats"]
            means = line_means[row["hid"]][row["idx"]]
            a[:, N_FEATS:-4] = means * row["qmean"] * 10
            a[:, -4] = row["cap"]
            a[:, -3] = row["cost"]
            a[:, -2] = row.get("labels", 0)
            a[:, -1] = 1
        packed = torch.from_numpy(meta).to(device, non_blocking=True)
        scores = nn.utils.rnn.pad_sequence([row["ms"] for row in rows], batch_first=True)
        return (packed[:, :, :N_FEATS], scores, packed[:, :, N_FEATS:-4], packed[:, :, -4].bool(),
                packed[:, :, -3], packed[:, :, -2], packed[:, :, -1].bool())
    dim = len(rows[0]["qmean"])
    F = torch.zeros(B, N, N_FEATS); S = torch.zeros(B, N, Q_LEN); I = torch.zeros(B, N, dim)
    C = torch.zeros(B, N, dtype=torch.bool); K = torch.zeros(B, N); Y = torch.zeros(B, N); M = torch.zeros(B, N, dtype=torch.bool)
    if any(torch.is_tensor(row["ms"]) for row in rows):
        S = S.to(device)
    for b, r in enumerate(rows):
        n = len(r["idx"])
        F[b, :n] = torch.from_numpy(np.asarray(r["feats"], dtype=np.float32))
        S[b, :n] = torch.as_tensor(r["ms"], dtype=torch.float32)
        lm = np.asarray(line_means[r["hid"]])[np.asarray(r["idx"])].astype(np.float32)
        I[b, :n] = torch.from_numpy(lm * np.asarray(r["qmean"], dtype=np.float32)[None, :] * 10)
        C[b, :n] = torch.from_numpy(np.asarray(r["cap"], dtype=bool)); K[b, :n] = torch.tensor(r["cost"], dtype=torch.float32)
        if "labels" in r:
            Y[b, :n] = torch.tensor(r["labels"], dtype=torch.float32)
        M[b, :n] = True
    return [t.to(device) for t in (F, S, I, C, K, Y, M)]


class FastStore:
    """One memory's ColBERT line vectors, aligned with its turns (append-only, like the HybridReader).
    Kept as one flat float32 buffer (+ each line's start and length), so a read gathers its pool's token vectors in
    one indexing step. Readers may use the store outside the memory's lock: a line's offset never changes, and a write
    either fills spare capacity or swaps in a full copy."""

    def __init__(self):
        self._buf, self._n = None, 0
        self._st, self._ln = np.zeros(0, np.int64), np.zeros(0, np.int64)
        self.means = None
        self.vecs = _Lines(self)

    def extend(self, vecs):
        if not len(vecs):
            return
        ln = np.array([len(v) for v in vecs], dtype=np.int64)
        k, dim = int(ln.sum()), int(vecs[0].shape[-1])
        buf = self._buf
        if buf is None or self._n + k > len(buf):        # grow by 1.25x (amortized appends, little slack): copy, then swap in
            new = np.empty((max(int(1.25 * (0 if buf is None else len(buf))), self._n + k + 256), dim), dtype=np.float32)
            if self._n:
                new[:self._n] = buf[:self._n]
            buf = new
        if k:
            buf[self._n:self._n + k] = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1, dim) for v in vecs])
        self._buf = buf
        self._st = np.concatenate([self._st, self._n + np.concatenate([[0], np.cumsum(ln)[:-1]])])
        self._ln = np.concatenate([self._ln, ln])
        self._n += k
        m = np.stack([np.asarray(v, dtype=np.float32).reshape(-1, dim).mean(0) if len(v) else np.zeros(dim, np.float32) for v in vecs])
        self.means = m if self.means is None else np.concatenate([self.means, m])

    def maxsim(self, qv: np.ndarray, idx) -> np.ndarray:
        """maxsim(qv, [vecs[i] for i in idx]), from one gather of the flat buffer (same values)."""
        idx = np.asarray(idx, dtype=np.int64)
        st, ln = self._st, self._ln                       # read before the buffer: any newer buffer holds these rows too
        buf = self._buf
        out = np.zeros((len(idx), qv.shape[0]), dtype=np.float32)
        L = ln[idx] if len(idx) else ln[:0]
        nz = np.flatnonzero(L)
        if not len(nz):
            return out
        Ln = L[nz]
        starts = np.concatenate([[0], np.cumsum(Ln)[:-1]])
        rows = np.repeat(st[idx[nz]] - starts, Ln) + np.arange(int(Ln.sum()))
        # GTE pads short queries with exact zeros. Keep the full profile width for
        # FastNet while skipping those trailing dot products and reductions.
        active = np.flatnonzero(np.any(qv, axis=1))
        if not len(active):
            return out
        width = int(active[-1]) + 1
        similarities = np.asarray(qv[:width], dtype=np.float32) @ buf[rows].T
        out[nz, :width] = np.maximum.reduceat(similarities, starts, axis=1).T
        return out

    def slice_keep(self, keep_idx) -> "FastStore":
        keep_idx = list(keep_idx)
        s = FastStore()
        if len(keep_idx):
            s.extend([self.vecs[int(i)] for i in keep_idx])
        return s

    def to_arrays(self) -> dict:
        buf = np.zeros((0, 0), dtype=np.float32) if self._buf is None else self._buf[:self._n].copy()
        means = np.zeros((0, 0), dtype=np.float32) if self.means is None else self.means.copy()
        return {"buf": buf, "st": self._st.copy(), "ln": self._ln.copy(), "means": means}

    @classmethod
    def from_arrays(cls, *, buf, st, ln, means) -> "FastStore":
        s = cls()
        try:
            st_a = np.asarray(st, dtype=np.int64).copy()
            ln_a = np.asarray(ln, dtype=np.int64).copy()
            buf_a = np.asarray(buf, dtype=np.float32).copy()
            means_a = np.asarray(means, dtype=np.float32).copy()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid FastStore array values") from exc
        if st_a.ndim != 1 or ln_a.ndim != 1 or st_a.shape != ln_a.shape:
            raise ValueError("FastStore starts and lengths must be matching one-dimensional arrays")
        if len(ln_a) == 0:
            if buf_a.ndim == 0 or means_a.ndim == 0 or len(buf_a) or len(means_a):
                raise ValueError("An empty FastStore cannot contain vectors or means")
            return s
        if buf_a.ndim != 2 or means_a.ndim != 2 or len(means_a) != len(ln_a):
            raise ValueError("FastStore needs a two-dimensional buffer and one mean vector per line")
        if buf_a.shape != (0, 0) and buf_a.shape[1] != means_a.shape[1]:
            raise ValueError("FastStore buffer and mean dimensions differ")
        if (st_a < 0).any() or (ln_a < 0).any() or (st_a > len(buf_a) - ln_a).any():
            raise ValueError("FastStore line offsets or lengths exceed the buffer")
        if not np.isfinite(buf_a).all() or not np.isfinite(means_a).all():
            raise ValueError("FastStore vectors and means must be finite")
        if buf_a.shape == (0, 0):
            buf_a = buf_a.reshape(0, means_a.shape[1])
        s._buf = buf_a
        s._n = len(buf_a)
        s._st = st_a
        s._ln = ln_a
        s.means = means_a
        return s

    def dense_means(self) -> np.ndarray:
        if self.means is None:
            return np.zeros((0, 0), dtype=np.float32)
        means = self.means.astype(np.float32, copy=True)
        means /= np.maximum(np.linalg.norm(means, axis=-1, keepdims=True), 1e-12)
        return means

    def __len__(self):
        return len(self._ln)


class _Lines:
    """store.vecs[i]: line i's token vectors (a view of the flat buffer)."""

    def __init__(self, store):
        self.s = store

    def __getitem__(self, i):
        s = self.s
        a = int(s._st[i])
        return s._buf[a:a + int(s._ln[i])]

    def __len__(self):
        return len(self.s)


class CudaIndex:
    """Owned by one scoring worker. Cache append-only prefixes without retaining deleted stores."""
    def __init__(self, device, limit, *, batched=False):
        self.batched = batched
        from weakref import WeakKeyDictionary
        self.device, self.limit = device, limit
        self.buffers = WeakKeyDictionary()

    def clear(self):
        self.buffers.clear()

    def _upload(self, array):
        return torch.from_numpy(array).to(self.device, non_blocking=True)

    def profiles(self, stores, queries, rows):
        """Batch already-resident requests, falling back on a cache miss or a large padded workspace."""
        def separate():
            return [self.maxsim(s, q, r["idx"]) for s, q, r in zip(stores, queries, rows)]

        if not self.batched or len(rows) < 2:
            return separate()
        buffers, lengths, starts = [], [], []
        for store, row in zip(stores, rows):
            idx = row["idx"]
            buf = self.buffers.get(store)
            if buf is None or not len(idx):
                return separate()
            lens = store._ln[idx]
            pos = store._st[idx]
            if not lens.all() or int((pos + lens).max()) > len(buf):
                return separate()
            buffers.append(buf)
            lengths.append(lens)
            starts.append(pos)
        totals = [int(l.sum()) for l in lengths]
        width = max(totals)
        size = len(rows) * width
        if size * (queries.shape[2] + queries.shape[1] + 2) * 4 > 256 * 1024**2 or size > 2 * sum(totals):
            return separate()
        indices = np.zeros((len(rows), width), dtype=np.int64)
        counts = np.zeros((len(rows), max(map(len, lengths)) + 1), dtype=np.int64)
        columns = np.arange(width)
        for i, (pos, lens, n) in enumerate(zip(starts, lengths, totals)):
            indices[i, :n] = np.repeat(pos - (np.cumsum(lens) - lens), lens) + columns[:n]
            counts[i, :len(lens)] = lens
            counts[i, -1] = width - n
        ids = self._upload(indices)
        docs = buffers[0].new_empty((len(rows), width, queries.shape[2]))
        for i, buf in enumerate(buffers):
            torch.index_select(buf, 0, ids[i], out=docs[i])
        sims = torch.bmm(docs, self._upload(np.asarray(queries, dtype=np.float32)).transpose(1, 2))
        values = torch.segment_reduce(sims, "max", lengths=self._upload(counts), axis=1, unsafe=True)
        return [values[i, :len(lens)] for i, lens in enumerate(lengths)]

    def maxsim(self, store, query, idx):
        lengths = store._ln[idx]
        nz = np.flatnonzero(lengths)
        if not len(nz):
            return store.maxsim(query, idx)
        starts = store._st[idx[nz]]
        counts = lengths[nz]
        buf = self.buffers.get(store)
        if buf is None or len(buf) < int((starts + counts).max()):
            n = store._n
            source = store._buf[:n]
            if source.nbytes > self.limit:
                return store.maxsim(query, idx)
            self.buffers.pop(store, None)
            if sum(t.numel() * t.element_size() for t in self.buffers.values()) + source.nbytes > self.limit:
                return store.maxsim(query, idx)
            buf = self.buffers[store] = torch.as_tensor(source, device=self.device)
        offsets = np.cumsum(counts) - counts
        indices = np.repeat(starts - offsets, counts) + np.arange(int(counts.sum()))
        docs = buf.index_select(0, self._upload(indices))
        sims = docs @ self._upload(np.asarray(query, dtype=np.float32)).T
        maxima = torch.segment_reduce(sims, "max", lengths=self._upload(counts), unsafe=True)
        if len(nz) == len(idx):
            return maxima
        result = sims.new_zeros((len(idx), len(query)))
        result[self._upload(nz)] = maxima
        return result


class FastSelector:
    """ColBERT (small or gte) + FastNet. encode_lines on the write path; score(rows, store) on the read path."""

    needs_selector_items = False

    def __init__(self, colbert: ColBERT, net: FastNet, device="cpu"):
        self.colbert, self.net, self.device = colbert, net.to(device).eval(), device
        self.retrieval = "bge"

    @classmethod
    def load(cls, directory, device="cpu", *, strict_colbert: bool = True):
        d = Path(directory)
        info = json.loads((d / "fastnet.json").read_text())
        a = info.get("args", {})
        expected_sha = info.get("colbert_sha") or a.get("colbert_sha")
        cdir = d / "colbert"
        if not cdir.exists():
            bundled = info.get("colbert_bundled") or a.get("colbert_bundled")
            if strict_colbert and (bundled or expected_sha or str(info.get("tag", a.get("tag", ""))).startswith("ft")):
                raise FileNotFoundError(f"Missing bundled ColBERT model: {cdir}")
            cdir = None
        win_head = bool(a.get("win_head", False))
        pool_factor = int(a["pool_factor"]) if a.get("pool_factor") is not None else None
        residual_dim = int(info.get("residual_dim", a.get("residual_dim", 0)) or 0)
        residual_hidden = int(info.get("residual_hidden", a.get("residual_hidden", 48)) or 48)
        net = FastNet(d=int(a.get("d", 128)), layers=int(a.get("layers", 2)), pos=bool(a.get("pos", False)),
                      dim=int(a.get("dim", DIM)), win_head=win_head,
                      residual_dim=residual_dim, residual_hidden=residual_hidden)
        net.load_state_dict(torch.load(d / "fastnet.pt", map_location="cpu"))
        colbert = ColBERT(device, cdir, kind=a.get("kind") or None, pool_factor=pool_factor)
        if cdir is not None and strict_colbert and expected_sha and colbert.fingerprint() != expected_sha:
            raise ValueError(f"ColBERT fingerprint mismatch for {cdir} (expected {expected_sha})")
        selector = cls(colbert, net, device)
        selector.retrieval = info.get("retrieval", a.get("retrieval", "bge"))
        if selector.retrieval not in ("bge", "unified"):
            raise ValueError(f"Unknown retrieval mode in {d}: {selector.retrieval!r}")
        if info.get("fastnet_sha") and selector.fingerprint()["fastnet_sha"] != info["fastnet_sha"]:
            raise ValueError(f"FastNet fingerprint mismatch for {d}")
        return selector

    def fingerprint(self) -> dict:
        sha = hashlib.sha256()
        for name, tensor in sorted(self.net.state_dict().items()):
            sha.update(json.dumps((name, list(tensor.shape))).encode())
            sha.update(_tensor_bytes(tensor))
        return {"schema": 1, "kind": self.colbert.kind, "dim": self.colbert.dim,
                "pool_factor": self.colbert.pool_factor, "colbert_sha": self.colbert.fingerprint(),
                "fastnet_sha": sha.hexdigest()[:16], "has_win_head": bool(self.net.has_win_head)}

    def encode_lines(self, texts):
        return self.colbert.docs(texts)

    @torch.no_grad()
    def score(self, rows, store, with_window: bool = False, *, precomputed_cq: np.ndarray | None = None, gpu_index=None):
        """rows: DamaMemory._prepare rows (q, idx, feats, cost, cap) -> one score array per row over ALL pool lines.
        store: one FastStore for all rows, or a list with one per row (rows from different memories, scored in one batch)."""
        if not rows:
            return ([], []) if with_window else []
        # Standalone deadline reads own the entire batch. Running native calls
        # finish normally, then skip any remaining work on an expired packet.
        cutoff = rows[0].get("_score_cutoff")
        stores = list(store) if isinstance(store, (list, tuple)) else [store] * len(rows)
        cq = self.colbert.queries([x["q"] for x in rows]) if precomputed_cq is None else precomputed_cq
        if precomputed_cq is not None and cq.shape != (len(rows), Q_LEN, self.colbert.dim):
            raise ValueError("precomputed_cq must have shape (len(rows), Q_LEN, ColBERT dim)")
        if cutoff is not None and time.perf_counter() >= cutoff:
            raise FutureTimeout()
        profiles = gpu_index.profiles(stores, cq, rows) if gpu_index is not None else None
        batch = [{"idx": x["idx"], "feats": x["feats"], "ms": (profiles[k] if profiles is not None else st.maxsim(q, x["idx"])),
                  "qmean": q.mean(0), "hid": k, "cap": x["cap"], "cost": x["cost"]} for k, (x, q, st) in enumerate(zip(rows, cq, stores))]
        out = [np.zeros(0, dtype=np.float32)] * len(rows)
        wins = [0.0 if self.net.has_win_head else None for _ in rows]
        live = [k for k, b in enumerate(batch) if len(b["idx"])]
        if live:
            if cutoff is not None and time.perf_counter() >= cutoff:
                raise FutureTimeout()
            Fe, S, I, C, K, _, M = batch_tensors([batch[k] for k in live], self.device, {k: stores[k].means for k in live})
            want_win = with_window and self.net.has_win_head
            if cutoff is not None and time.perf_counter() >= cutoff:
                raise FutureTimeout()
            if getattr(self.net, "residual_dim", 0) > 0 and any("_turns" in rows[k] for k in live):
                from dama_model.exchange import compute_residual_features
                hidden, base_lg = self.net.encode_pool(Fe, S, I, C, K, M)
                base_np = base_lg.float().cpu().numpy()
                rf_mat = np.zeros((len(live), Fe.shape[1], self.net.residual_dim), dtype=np.float32)
                missing = []
                for j, k in enumerate(live):
                    r_row = rows[k]
                    if "_turns" not in r_row:
                        missing.append(j)
                        continue
                    n_c = len(r_row["idx"])
                    rf_mat[j, :n_c] = compute_residual_features(
                        r_row["q"], r_row["idx"], r_row["feats"], r_row["cost"], base_np[j, :n_c],
                        r_row["_turns"], exchange_index=r_row.get("_exchange_index"),
                        signals=r_row.get("_exchange_signals"), budget=int(r_row.get("_budget", 1500)),
                    )
                lg_t = self.net.apply_residual(hidden, base_lg, torch.from_numpy(rf_mat).to(self.device))
                if missing:
                    lg_t[missing] = base_lg[missing]
                w_t = None
                if want_win and self.net.has_win_head:
                    has_any = M.any(1)
                    pooled = torch.where(has_any[:, None], hidden.masked_fill(~M[..., None], -1e4).max(1).values,
                                         torch.zeros_like(hidden[:, 0]))
                    w_t = self.net.win(pooled).squeeze(-1)
            else:
                res = self.net(Fe, S, I, C, K, M, return_win=want_win)
                lg_t, w_t = res if want_win else (res, None)
            lg = lg_t.float().cpu().numpy()
            for j, k in enumerate(live):
                out[k] = lg[j, :len(batch[k]["idx"])]
                if w_t is not None:
                    wins[k] = float(torch.sigmoid(w_t[j]).item())
        return (out, wins) if with_window else out

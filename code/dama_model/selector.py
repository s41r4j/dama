"""DAMA-M selector: one encoder pass over the question and a window of pool lines; a keep-score per line.

Why (2026-11-11, research_notes/Fable_5.2_researcher/02_model_plan.md): with only the gold evidence (432 tokens) the
9B reader declines correctly 92% of the time and answers as well as with DAMA's 3-4k-token packet, but DAMA's ranker
(a GBM on 13 hand-made features that scores one line at a time) cannot shrink the packet: all-evidence coverage is
91% at 3,000 tokens and 79% at 1,500. The cross-encoder reranks tried before also scored one (question, line) pair at
a time. The selector reads the lines together, in date order, so a line is judged next to the turns around it.

Input of one window:   [CLS] question [SEP]  [SEP] line 1  [SEP] line 2  ...      (at most `window_tokens` tokens)
Output:                one logit per line (mean of its token states, the leading [SEP] included -> linear head) and
                       one logit for "this window holds evidence" (from [CLS]).
A pool longer than one window is split into consecutive windows; every window repeats the question.

Only the tokenizer attributes `cls_token_id`, `sep_token_id`, `pad_token_id` and a batch call with
`add_special_tokens=False` are used, so tests can pass a tiny fake tokenizer and encoder.
"""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SelectorConfig:
    base: str = "Alibaba-NLP/gte-reranker-modernbert-base"   # encoder weights to start from (Apache-2.0, 8,192 positions)
    window_tokens: int = 2048
    max_line_tokens: int = 160
    max_question_tokens: int = 64
    dropout: float = 0.1
    max_lines: int = 0          # most lines per window; 0 = as many as fit. 1 = pointwise (each line read alone)


def _config(path):
    """The encoder's config with ModernBERT's self-compilation off: it would recompile for every new batch shape. Set on
    the config, not passed as a keyword: transformers 5 rejects the keyword (M0's first run, 2026-11-11), and a config
    without the field is left alone."""
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(path)
    if hasattr(c, "reference_compile"):
        c.reference_compile = False
    return c


def _ids(tok, texts):
    return tok(list(texts), add_special_tokens=False)["input_ids"] if texts else []


def encode_windows(tok, question: str, lines, cfg: SelectorConfig) -> list[dict]:
    """Consecutive windows over `lines` (kept in the given order). Each: {"ids", "line_of" (token -> line slot in this
    window, -1 for the question part), "lines" (the pool index of each slot)}. Every line lands in exactly one window."""
    q = _ids(tok, [question])[0][:cfg.max_question_tokens]
    head = [tok.cls_token_id] + q + [tok.sep_token_id]
    room = cfg.window_tokens - len(head)
    if room < 8:
        raise ValueError("window_tokens leaves no room for lines")
    wins, cur = [], None
    for gi, li in enumerate(_ids(tok, lines)):
        piece = [tok.sep_token_id] + li[:min(cfg.max_line_tokens, room - 1)]
        if cur is None or len(cur["ids"]) + len(piece) > cfg.window_tokens or (cfg.max_lines and len(cur["lines"]) >= cfg.max_lines):
            cur = {"ids": list(head), "line_of": [-1] * len(head), "lines": []}
            wins.append(cur)
        cur["line_of"] += [len(cur["lines"])] * len(piece)
        cur["ids"] += piece
        cur["lines"].append(gi)
    return wins


def collate(wins, pad_id: int, labels=None):
    """Pad a list of windows. labels: one list of 0/1 per window (same order as its "lines"), or None."""
    T, Lmax = max(len(w["ids"]) for w in wins), max(len(w["lines"]) for w in wins)
    ids = torch.full((len(wins), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(wins), T), dtype=torch.long)
    line_of = torch.full((len(wins), T), -1, dtype=torch.long)
    mask = torch.zeros((len(wins), Lmax), dtype=torch.bool)
    y = torch.zeros((len(wins), Lmax), dtype=torch.float32)
    for b, w in enumerate(wins):
        n = len(w["ids"])
        ids[b, :n] = torch.tensor(w["ids"]); att[b, :n] = 1; line_of[b, :n] = torch.tensor(w["line_of"])
        mask[b, :len(w["lines"])] = True
        if labels is not None:
            y[b, :len(w["lines"])] = torch.tensor(labels[b], dtype=torch.float32)
    return {"input_ids": ids, "attention_mask": att, "line_of": line_of, "mask": mask, "labels": y}


class SelectorNet(nn.Module):
    def __init__(self, encoder, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.encoder, self.drop = encoder, nn.Dropout(dropout)
        self.line_head, self.win_head = nn.Linear(hidden, 1), nn.Linear(hidden, 1)
        self.amp = True               # fp16 on CUDA; set inside forward, because autocast is per thread (DataParallel)

    def forward(self, input_ids, attention_mask, line_of, n_slots: int):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and input_ids.is_cuda):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.float()                                                                                    # (B, T, H)
        B, _, H = h.shape
        w = (line_of >= 0).unsqueeze(-1).float()
        idx = line_of.clamp(min=0).unsqueeze(-1)
        sums = torch.zeros(B, n_slots, H, device=h.device).scatter_add_(1, idx.expand(-1, -1, H), h * w)
        cnt = torch.zeros(B, n_slots, 1, device=h.device).scatter_add_(1, idx, w)
        rep = sums / cnt.clamp(min=1.0)
        return self.line_head(self.drop(rep)).squeeze(-1), self.win_head(self.drop(h[:, 0])).squeeze(-1)


def selector_loss(line_logits, win_logit, labels, mask, pos_weight: float = 4.0, list_weight: float = 0.5, win_weight: float = 0.2):
    """Per-line BCE (calibrated keep-probabilities, comparable across windows) + a multi-positive softmax over the
    window's lines (ranking) + BCE on "this window holds evidence"."""
    pw = torch.tensor(pos_weight, device=line_logits.device)
    bce = F.binary_cross_entropy_with_logits(line_logits[mask], labels[mask], pos_weight=pw)
    pos = (labels > 0.5) & mask
    has = pos.any(-1)
    loss = bce + win_weight * F.binary_cross_entropy_with_logits(win_logit, has.float())
    if has.any():
        logp = line_logits.masked_fill(~mask, -1e4).log_softmax(-1)
        loss = loss + list_weight * (-torch.logsumexp(logp.masked_fill(~pos, -1e4), -1)[has]).mean()
    return loss


def _heads(d: Path, head: str) -> dict:
    """One head's weights without unpickling: heads.safetensors, else heads.pt with weights_only (older saves)."""
    if (d / "heads.safetensors").exists():
        from safetensors.torch import load_file
        w = load_file(str(d / "heads.safetensors"))
        return {k.split(".", 1)[1]: v for k, v in w.items() if k.startswith(head + ".")}
    return torch.load(d / "heads.pt", map_location="cpu", weights_only=True)[head]


class SelectorModel:
    """Tokenizer + network + config. score() returns one keep-probability per pool line."""
    def __init__(self, tok, net: SelectorNet, cfg: SelectorConfig, device: str | None = None):
        self.tok, self.net, self.cfg = tok, net, cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)

    @classmethod
    def from_base(cls, cfg: SelectorConfig | None = None, device=None):
        from transformers import AutoModel, AutoTokenizer
        cfg = cfg or SelectorConfig()
        enc = AutoModel.from_pretrained(cfg.base, config=_config(cfg.base))
        return cls(AutoTokenizer.from_pretrained(cfg.base), SelectorNet(enc, enc.config.hidden_size, cfg.dropout), cfg, device)

    @classmethod
    def load(cls, directory, device=None):
        from transformers import AutoModel, AutoTokenizer
        d = Path(directory)
        cfg = SelectorConfig(**json.loads((d / "selector.json").read_text()))
        enc = AutoModel.from_pretrained(d / "encoder", config=_config(d / "encoder"))
        net = SelectorNet(enc, enc.config.hidden_size, cfg.dropout)
        net.line_head.load_state_dict(_heads(d, "line")); net.win_head.load_state_dict(_heads(d, "win"))
        return cls(AutoTokenizer.from_pretrained(d / "encoder"), net, cfg, device)

    def save(self, directory, provenance: dict | None = None):
        """encoder/ + heads (safetensors, and heads.pt for loaders older than 2026-11-17) + selector.json, and
        provenance.json if given (training data counts, recipe, code version, licences of the data)."""
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        self.net.encoder.save_pretrained(d / "encoder"); self.tok.save_pretrained(d / "encoder")
        heads = {"line": self.net.line_head.state_dict(), "win": self.net.win_head.state_dict()}
        torch.save(heads, d / "heads.pt")
        from safetensors.torch import save_file
        save_file({f"{h}.{k}": v.contiguous() for h, sd in heads.items() for k, v in sd.items()}, str(d / "heads.safetensors"))
        (d / "selector.json").write_text(json.dumps(asdict(self.cfg), indent=1))
        if provenance is not None:
            (d / "provenance.json").write_text(json.dumps(provenance, indent=1, default=str))

    @torch.no_grad()
    def score_many(self, items, batch_tokens: int = 16384, with_window: bool = False):
        """items: [(question, [line, ...]), ...] -> one array of keep-probabilities per item (pool order).
        with_window: also return, per item, the highest "this window holds evidence" probability over its windows
        (the window head; trained on every run, read only from 2026-11-16 on, as a candidate abstention signal)."""
        self.net.eval()
        wins, owner = [], []
        for k, (q, lines) in enumerate(items):
            for w in encode_windows(self.tok, q, lines, self.cfg):
                wins.append(w); owner.append(k)
        out = [np.zeros(len(lines), dtype=np.float32) for _, lines in items]
        win_max = [0.0] * len(items)
        order = sorted(range(len(wins)), key=lambda i: -len(wins[i]["ids"]))
        i = 0
        while i < len(order):
            n = max(1, batch_tokens // len(wins[order[i]]["ids"]))
            chunk = order[i:i + n]; i += n
            b = collate([wins[j] for j in chunk], self.tok.pad_token_id)
            logits, win = self.net(b["input_ids"].to(self.device), b["attention_mask"].to(self.device),
                                   b["line_of"].to(self.device), b["mask"].shape[1])
            p = torch.sigmoid(logits.float()).cpu().numpy()
            pw = torch.sigmoid(win.float()).cpu().numpy()
            for row, j in enumerate(chunk):
                out[owner[j]][wins[j]["lines"]] = p[row, :len(wins[j]["lines"])]
                win_max[owner[j]] = max(win_max[owner[j]], float(pw[row]))
        return (out, win_max) if with_window else out

    def score(self, question: str, lines) -> np.ndarray:
        return self.score_many([(question, list(lines))])[0]

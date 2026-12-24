"""Zero-shot probe: GTE-ModernColBERT-v1 (lightonai, Apache-2.0, ModernBERT-base, 128 dims) raw MaxSim against
answerai-colbert-small (released and fine-tuned) on a subset of the LME dev pools. Coverage at 1,500 tokens, same pools.
usage: python gte_zs.py [every_k=3] [device=mps]"""
import pickle
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import build_rows as B
import train_fast as T
from dama_model.contract import strip_id
from dama_model.memory import render

GTE = "lightonai/GTE-ModernColBERT-v1"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
DEV = sys.argv[2] if len(sys.argv) > 2 else "mps"


class Gte:
    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        self.tok = AutoTokenizer.from_pretrained(GTE)
        self.m = AutoModel.from_pretrained(GTE).to(device).eval()
        w = load_file(hf_hub_download(GTE, "1_Dense/model.safetensors"))
        self.w = next(iter(w.values())).to(device)                 # (128, 768)
        self.dev = device
        self.q, self.d = self.tok.convert_tokens_to_ids("[Q] "), self.tok.convert_tokens_to_ids("[D] ")
        self.skip = {self.tok.convert_tokens_to_ids(t) for t in list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")} - {self.tok.unk_token_id}

    @torch.no_grad()
    def enc(self, texts, prefix, max_len, batch=16, skip=False):
        t = self.tok(list(texts), add_special_tokens=False, truncation=True, max_length=max_len - 3)["input_ids"]
        rows = [[self.tok.cls_token_id, prefix] + x + [self.tok.sep_token_id] for x in t]
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            L = max(len(rows[i]) for i in part)
            ids = torch.full((len(part), L), self.tok.pad_token_id); att = torch.zeros_like(ids)
            for b, i in enumerate(part):
                ids[b, :len(rows[i])] = torch.tensor(rows[i]); att[b, :len(rows[i])] = 1
            h = self.m(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev)).last_hidden_state
            v = torch.nn.functional.normalize(h @ self.w.T, dim=-1).float().cpu().numpy()
            for b, i in enumerate(part):
                keep = [j for j, x in enumerate(rows[i]) if not (skip and x in self.skip)]
                out[i] = v[b, keep]
        return out


def main():
    d = pickle.load(open("out_ft/cache/lme_dev.pkl", "rb"))
    rows = {r["qid"]: r for r in d["rows"]}
    old = pickle.load(open("cache/lme_dev.pkl", "rb"))
    old = {r["qid"]: r for r in old["rows"]}
    G = B.groups("lme_dev", 0)[::K]
    g = Gte(DEV)
    res = {"gte": [], "small": [], "small_ft": [], "fastnet_ft": []}
    import json
    from dama_model.fast import FastNet
    net = FastNet(); net.load_state_dict(torch.load("out_ft/cache/fastnet_ft/fastnet.pt", map_location="cpu"))
    pred = T.predict(net, list(rows.values()), d["line_means"], "cpu")
    t0 = time.time()
    for n, (hid, turns, qs) in enumerate(G):
        qid, q = qs[0][0], qs[0][1]
        r = rows[qid]
        by = {t["dia"]: t for t in B.turns_of(turns)}
        texts = [strip_id(render(by[x])) for x in r["dia"]]
        dv = g.enc(texts, g.d, 300, skip=True)
        qv = g.enc([q], g.q, 48)[0]
        ms = np.array([(v @ qv.T).max(0).sum() for v in dv])
        for k, s in (("gte", ms), ("small", np.asarray(old[qid]["ms"], np.float32).sum(1)),
                     ("small_ft", np.asarray(r["ms"], np.float32).sum(1)), ("fastnet_ft", pred[qid])):
            res[k].append(T.covered(r, s))
        if n % 10 == 0:
            print(n + 1, len(G), f"{(time.time() - t0) / 60:.1f} min",
                  {k: round(float(np.mean([x for x in v if x is not None])), 3) for k, v in res.items()}, flush=True)
    out = {k: (round(float(np.mean([x for x in v if x is not None])), 4), len([x for x in v if x is not None])) for k, v in res.items()}
    print("FINAL", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

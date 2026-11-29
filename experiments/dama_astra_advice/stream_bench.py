"""Matched cold, append-and-query replay using real BGE vectors and the hybrid RRF packet."""
import argparse
from pathlib import Path
import sys
import time
import json
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "experiments/v2_2026-10-28")]
import v2lib
from dama_model.memory import DamaMemory, BGE_PREFIX, key_texts, prev_index, render, pair_text, ntok, POOL
from dama_agent.hybrid import HybridConfig, HybridReader


class ReleaseRebuild(DamaMemory):
    def _build(self):
        r = HybridReader(self.encode_query, config=HybridConfig(**POOL, neighbours=0, features="v2",
                                                                budget_tokens=self.budget, rerank_n=0))
        r.add([render(t) for t in self.turns], self.encode_docs(key_texts(self.turns)),
              pair_texts=[pair_text(t) for t in self.turns], ntok=[ntok(render(t))+1 for t in self.turns],
              prev=prev_index(self.turns), speakers=[t["speaker"] for t in self.turns])
        self._reader = r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lme", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    @torch.inference_mode()
    def encode(texts):
        out = []
        for i in range(0, len(texts), 12):
            x = tok(texts[i:i+12], padding=True, truncation=True, max_length=512, return_tensors="pt")
            v = model(**x).last_hidden_state[:,0]
            out.append(torch.nn.functional.normalize(v).numpy())
        return np.concatenate(out)
    encode(["warm up"])
    items = sorted(v2lib.load_lme(args.lme, want=("dev",)), key=lambda it: it["qid"])[:3]
    run = []
    for j, it in enumerate(items):
        records, packets = {}, {}
        systems = [("full", ReleaseRebuild), ("append", DamaMemory)]
        for name, cls in (systems if j%2 == 0 else reversed(systems)):
            volume = []
            def counted(texts):
                volume.append(len(texts))
                return encode(texts)
            mem = cls(counted, lambda qs: encode([BGE_PREFIX + q for q in qs]))
            timings, chosen = [], []
            for k in range(6):
                start = time.perf_counter()
                mem.add(it["turns"][12*k:12*(k+1)])
                pk = mem.packet(it["question"], "assistant")
                timings.append((time.perf_counter()-start)*1000)
                chosen.append(pk["text"])
            records[name] = {"docs_encoded":sum(volume), "calls":volume, "read_after_write_ms":timings}
            packets[name] = chosen
        run.append({"qid":it["qid"],"same_packets":sum(a==b for a,b in zip(packets["full"],packets["append"])),
                    "reads":6, **records})
        print("finished", j+1, flush=True)
    args.output.write_text(json.dumps({"model":args.model.name, "device":"CPU", "reader":"hybrid RRF",
                                      "torch_threads":4,"runs":run},indent=2))

if __name__=="__main__":
    main()

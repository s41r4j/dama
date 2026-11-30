"""T4 latency of the DAMA-M selector (`synth_ua`), 2026-11-20 (05_model_spec.md section 4; 06_constraints_and_plan.md).

Question: what read budget does GPU serving need? Same synthetic lines as the CPU timing on ssa (2026-11-17), so the
numbers compare. One T4 (cuda:0). Per read cap (2K / 4K / 8K / 14K tokens): fp16 autocast (the default) and fp32;
one question per call (the agent's case) and 8 questions per call (batched serving). Warm-up first; times include
tokenization and window building (what a caller pays). Inputs: dama-code (dama_model) and M6's training output
(m0/synth_ua/model), both anonymousus3r. No LLM, no data, ~15 min.
"""
import glob
import json
import statistics
import sys
import time
from pathlib import Path

SMOKE = False
hits = sorted(glob.glob("/kaggle/input/**/dama_model/selector.py", recursive=True), key=len)
sys.path.insert(0, str(Path(hits[0]).parent.parent) if hits else str(Path(__file__).resolve().parents[2] / "code"))
import torch
from dama_model.selector import SelectorModel

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_t4")
OUT.mkdir(exist_ok=True)
mh = sorted(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)
model_dir = Path(mh[0]).parent if mh else Path(sys.argv[1])
dev = "cuda" if torch.cuda.is_available() else "cpu"
t = time.time()
try:
    m = SelectorModel.load(model_dir, device=dev)
except ValueError:      # older transformers (ssa dry run) cannot read the saved tokenizer: same tokenizer from the hub
    import transformers
    transformers.AutoTokenizer.from_pretrained = (lambda f: lambda *a, **k: f("Alibaba-NLP/gte-reranker-modernbert-base"))(transformers.AutoTokenizer.from_pretrained)
    m = SelectorModel.load(model_dir, device=dev)
load_s = time.time() - t
R = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__, "load_s": round(load_s, 1),
     "model": str(model_dir), "layers": m.net.encoder.config.num_hidden_layers, "hidden": m.net.encoder.config.hidden_size}
toy = m.score("Where did I put the spare key?", ["(1 May 2023) user: I put the spare key under the blue flowerpot",
                                                 "(1 May 2023) assistant: Noted.", "(2 May 2023) user: we talked about pizza"])
R["toy"] = [round(float(x), 3) for x in toy]
line = "(3 May 2023) user: I was thinking about the trip to the lake with my sister and the dog, maybe in June if the weather holds"
n_tok = len(m.tok([line], add_special_tokens=False)["input_ids"][0]) + 1
R["line_tokens"] = n_tok
print(json.dumps(R), flush=True)


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(items):
    sync(); t = time.perf_counter(); m.score_many(items); sync()
    return 1000 * (time.perf_counter() - t)


caps = (2000,) if SMOKE else (2000, 4000, 8000, 14000)
reps = 2 if SMOKE else 10
R["runs"] = []
for amp in (True, False):
    m.net.amp = amp
    for cap in caps:
        lines = [line.replace("lake", f"lake {i}") for i in range(cap // n_tok)]
        q = lambda k: f"When did I plan lake trip number {k}?"
        timed([(q(0), lines)])                                       # warm-up
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        one = [timed([(q(k), lines)]) for k in range(reps)]
        batch = [timed([(q(k * 8 + j), lines) for j in range(8)]) / 8 for k in range(max(1, reps // 3))]
        row = {"amp_fp16": amp, "cap": cap, "lines": len(lines),
               "one_ms_median": round(statistics.median(one), 1), "one_ms_max": round(max(one), 1),
               "batch8_ms_per_question": round(statistics.median(batch), 1),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None}
        R["runs"].append(row)
        print(json.dumps(row), flush=True)

(OUT / "t4_latency.json").write_text(json.dumps(R, indent=1))
md = ["# Selector latency (`synth_ua`) on " + R["device"], "", f"load {R['load_s']} s; toy {R['toy']}", "",
      "| precision | read cap | lines | one question: median ms (max) | batch of 8: ms per question | peak GB |", "|---|---|---|---|---|---|"]
md += [f"| {'fp16' if r['amp_fp16'] else 'fp32'} | {r['cap']} | {r['lines']} | {r['one_ms_median']} ({r['one_ms_max']}) | "
       f"{r['batch8_ms_per_question']} | {r['peak_gb']} |" for r in R["runs"]]
(OUT / "T4_LATENCY.md").write_text("\n".join(md) + "\n")
print("\n".join(md), flush=True)

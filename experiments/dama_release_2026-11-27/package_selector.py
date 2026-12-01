"""Package the DAMA-M selector `synth_ua` as the released artifact: heads.safetensors next to heads.pt, provenance.json,
and SHA-256 of every file. Usage: python package_selector.py MODEL_DIR (the folder holding selector.json)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

d = Path(sys.argv[1])
heads = torch.load(d / "heads.pt", map_location="cpu", weights_only=True)
save_file({f"{h}.{k}": v.contiguous() for h, sd in heads.items() for k, v in sd.items()}, str(d / "heads.safetensors"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
except Exception:
    commit = ""
prov = {
    "name": "synth_ua (DAMA-M selector v2)",
    "packaged": "2026-11-27",
    "config": json.loads((d / "selector.json").read_text()),
    "base_model": "Alibaba-NLP/gte-reranker-modernbert-base (Apache-2.0)",
    "trained_by": "kernel anonymousus3r/dama-m6-train (experiments/dama_m6_2026-11-14), M1's recipe "
                  "(experiments/dama_m1_2026-11-11): listwise line + window heads, 1 epoch, two T4s",
    "training_data": [
        {"what": "two-person histories with teacher questions (M1): 12,173 questions",
         "source": "Conversation Chronicles, valid split (CC BY 4.0)", "teacher": "Qwen/Qwen3.5-9B"},
        {"what": "user-assistant histories with teacher questions (M6)",
         "source": "WildChat-1M shard 0, revision 7d6490e4 (ODC-BY)", "teacher": "Qwen/Qwen3.5-9B"}],
    "benchmark_data_in_training": "none: no LoCoMo, LongMemEval or BEAM line or label; leakage guards in the M1 and M6 READMEs",
    "serving_contract": "code/dama_model/contract.py; pipeline code/dama_model/memory.py (DamaMemory)",
    "parity": "experiments/dama_release_2026-11-27/README.md",
    "code_commit_at_packaging": commit,
    "files_sha256": {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != "provenance.json"},
}
(d / "provenance.json").write_text(json.dumps(prov, indent=1))
print(json.dumps({k: prov[k] for k in ("name", "files_sha256")}, indent=1))

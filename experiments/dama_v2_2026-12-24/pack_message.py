from pathlib import Path
import json
import tempfile

here = Path(__file__).resolve().parent
src = here.parent/"dama_fast_2026-12-13/k_threads_0/run_cpu_tune.py"
s = src.read_text()
worker = (s[:s.index("GPU = False")] + (here/"message_pool.py").read_text()
          + "\n" + s[s.index("import base64\nimport hashlib"):s.index("def child(")]
          + s[s.index("def main():"):])
compile(worker,"worker.py","exec")
dest = Path(tempfile.mkdtemp(prefix="dama-message-"))
(dest/"worker.py").write_text(worker)
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-message",
    title="DAMA V2 Message",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs"],
    kernel_sources=["anonymousus3r/dama-stage-2-index-profile"],competition_sources=[])))
print(dest)

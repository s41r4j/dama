from pathlib import Path
import json
import tempfile

here = Path(__file__).resolve().parent
src = here.parent/"dama_fast_2026-12-13/k_threads_0/run_cpu_tune.py"
s = src.read_text()
body = (here/"message_pool.py").read_text()
body = body[:body.index("            (x,),")] + """            arms = packets(m,q,pool,cost)
            results.append(dict(qid=qid,hid=e["hid"],gold=list(map(str,ev)),arms=arms))
""" + body[body.index("        m.close()"):]
worker = (s[:s.index("GPU = False")] + body.replace('message.json','packets.json')
          + "\n" + (here/"packet_stage.py").read_text().replace("from message_pool import exchange","")
          + "\n" + s[s.index("import base64\nimport hashlib"):s.index("def child(")]
          + s[s.index("def main():"):])
compile(worker,"worker.py","exec")
dest = Path(tempfile.mkdtemp(prefix="dama-packets-"))
(dest/"worker.py").write_text(worker)
(dest/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-v2-packets",
    title="DAMA V2 Packets",code_file="worker.py",language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs"],
    kernel_sources=["anonymousus3r/dama-stage-2-index-profile"],competition_sources=[])))
print(dest)

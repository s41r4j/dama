"""Package only memory code and synthetic tests for private CPU validation."""
import ast, base64, io, json, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "code"
out = Path(__file__).resolve().parent / "k_skip_items"
out.mkdir(exist_ok=True)
data = io.BytesIO()
with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as bundle:
    for folder in ("dama_model", "dama_agent"):
        for path in sorted((root/folder).glob("*.py")):
            bundle.write(path, path.relative_to(root))
    bundle.write(root/"dama_model/example_history.json", "dama_model/example_history.json")
    for name in ("test_memory.py", "test_hub.py"):
        ast.parse((root/"tests"/name).read_text())
        bundle.write(root/"tests"/name, "tests/"+name)
runner = """
import io,zipfile,base64,subprocess,sys
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall('/kaggle/temp/validation')
subprocess.run([sys.executable,'-m','pip','install','-q','tiktoken','pytest'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q','tests','--tb=short'],cwd='/kaggle/temp/validation',check=True)
"""
(out/"tests.py").write_text(f"PAYLOAD={base64.b64encode(data.getvalue()).decode()!r}\n"+runner)
(out/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-skip-items",
    title="DAMA Skip Items", code_file="tests.py", language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=[],kernel_sources=[],competition_sources=[])))
with (out/"tests.py").open("a") as f:
    f.write("""
subprocess.run([sys.executable,'-c', '''
import runpy, statistics, time
from types import SimpleNamespace
import numpy as np
m=runpy.run_path("tests/test_memory.py")["memory"]()
m.fast=SimpleNamespace(score=lambda rows,store:[np.arange(len(x["idx"])) for x in rows],
                       encode_lines=lambda lines:[np.ones((1,4)) for _ in lines])
q="What colour is the cat?"
ref=m.packet(q)
timings={True:[],False:[]}
for i in range(40):
    for flag in (bool(i%2),not i%2):
        m.fast.needs_selector_items=flag
        start=time.perf_counter()
        for _ in range(25):
            got=m.packet(q)
            assert got["text"]==ref["text"] and got["ids"]==ref["ids"]
        timings[flag].append(1000*(time.perf_counter()-start)/25)
print("synthetic ms per read, block median", {k:statistics.median(v) for k,v in timings.items()})
'''],cwd='/kaggle/temp/validation',check=True)
""")

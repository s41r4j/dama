"""Package only memory code and synthetic tests for private CPU validation."""
import argparse, ast, base64, io, json, zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--deadline", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2] / "code"
out = Path(__file__).resolve().parent / ("k_deadline_23" if args.deadline else "k_consistency_22")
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
(out/"kernel-metadata.json").write_text(json.dumps(dict(id="anonymousus3r/dama-pool-deadline" if args.deadline else "anonymousus3r/dama-hot-scope-consistency",
    title="DAMA Pool Deadline" if args.deadline else "DAMA Hot Scope Consistency", code_file="tests.py", language="python",kernel_type="script",
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,
    dataset_sources=[],kernel_sources=[],competition_sources=[])))

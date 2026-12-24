"""Package Kaggle's single script with only the dev index dependencies."""
import ast
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

here = Path(__file__).resolve().parent
dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)
metadata = json.loads((here / "kernel-metadata.json").read_text())
metadata.update(id="anonymousus3r/dama-stage-2-dev-index", title="DAMA Stage 2 Dev Index",
                code_file="export_dev.py")
files = [here / "index_profile.py", here.parents[1] / "v2_2026-10-28/v2lib.py"]
files.extend(here.parent / "out_colab_stage1b" / f"{bench}_qids.json" for bench in ("lme", "locomo"))
payload = BytesIO()
with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, path.name)
    code = here.parents[2] / "code"
    for package in ("dama_agent", "dama_train"):
        for path in (code / package).rglob("*.py"):
            archive.write(path, path.relative_to(code))
encoded = base64.b64encode(payload.getvalue()).decode()
script = ["import base64, sys, zipfile", "from io import BytesIO", "from pathlib import Path",
          "root = Path('/kaggle/temp/dev_sources')", "root.mkdir(parents=True, exist_ok=True)",
          f"with zipfile.ZipFile(BytesIO(base64.b64decode({encoded!r}))) as archive:",
          "    archive.extractall(root)",
          "sys.path.insert(0, str(root))"]
script.append((here / "export_dev.py").read_text())
source = "\n".join(script)
ast.parse(source)
(dest / "export_dev.py").write_text(source)
(dest / "kernel-metadata.json").write_text(json.dumps(metadata))

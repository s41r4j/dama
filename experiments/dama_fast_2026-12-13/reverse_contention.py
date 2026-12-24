"""Repeat the exact deployed code in reversed arm order for every history pair."""
from pathlib import Path
import ast,json
src=Path("k_contention")
dest=Path("k_contention_reverse")
meta=json.loads((src/"kernel-metadata.json").read_text())
assert meta["is_private"] and not meta["enable_gpu"]
meta.update(id="anonymousus3r/dama-contention-reverse",title="DAMA Contention Reverse")
s=(src/meta["code_file"]).read_text()
assert s.count("orders[(i//2)%6]")==1
s=s.replace("orders[(i//2)%6]","orders[(i//2)%6][::-1]").replace('"contention.json"','"reverse.json"')
ast.parse(s)
dest.mkdir()
(dest/meta["code_file"]).write_text(s)
(dest/"kernel-metadata.json").write_text(json.dumps(meta))

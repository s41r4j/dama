#!/usr/bin/env bash
# Push the grep-agent baseline. Usage: push_grep.sh [TAG] [OWNER] [CONFIG_JSON]
# OWNER anonymousus3r (default; token ~/.kaggle_alt) or s41r4j (token ~/.kaggle, once it is s41r4j's again).
# Needs only s41r4j/dama-code (memory.py of 2026-11-27, v2lib, v3b); no selector.
set -euo pipefail
tag="${1:-g1}"; owner="${2:-anonymousus3r}"; cfg="${3:-}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
k="$here/k_$tag"; rm -rf "$k"; mkdir -p "$k"
python3 - "$here/dama_grep.py" "$here/qids.json" "$k/dama_grep.py" "$cfg" <<'PY'
import json, sys
src, q, dst, cfg = sys.argv[1:]
s = open(src).read()
assert s.count("__QIDS__") == 1 and s.count("__CONFIG__") == 1
d = json.load(open(q)); assert len(d) == 518
if cfg:
    json.loads(cfg)
open(dst, "w").write(s.replace("__CONFIG__", cfg).replace("__QIDS__", json.dumps(d)))
PY
cat > "$k/kernel-metadata.json" <<META
{"id": "$owner/dama-grep-$tag", "title": "DAMA grep $tag", "code_file": "dama_grep.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["s41r4j/dama-code"],
 "competition_sources": [], "kernel_sources": [], "model_sources": []}
META
tok="$HOME/.kaggle_alt/access_token"; [ "$owner" = "s41r4j" ] && tok="$HOME/.kaggle/access_token"
KAGGLE_API_TOKEN="$(cat "$tok")" "$root/.venv/bin/kaggle" kernels push -p "$k" 2>&1 | grep -v outdated

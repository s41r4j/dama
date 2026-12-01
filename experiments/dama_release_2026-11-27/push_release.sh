#!/usr/bin/env bash
# Push the release check kernel to s41r4j (which owns the dama-selectors dataset). Usage: push_release.sh [TAG] [CONFIG_JSON]
set -euo pipefail
tag="${1:-rel1}"
cfg="${2:-}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
k="$here/k_$tag"; rm -rf "$k"; mkdir -p "$k"
python3 - "$here/dama_release.py" "$here/expected_ua1500.json" "$k/dama_release.py" "$cfg" <<'PY'
import json, sys
src, exp, dst, cfg = sys.argv[1:]
s = open(src).read()
assert s.count("__EXPECT__") == 1 and s.count("__CONFIG__") == 1
if cfg:
    json.loads(cfg)
s = s.replace("__CONFIG__", cfg)
open(dst, "w").write(s.replace("__EXPECT__", open(exp).read().replace("'''", "")))
PY
cat > "$k/kernel-metadata.json" <<META
{"id": "s41r4j/dama-release-$tag", "title": "DAMA release $tag", "code_file": "dama_release.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["s41r4j/dama-code", "s41r4j/dama-selectors"],
 "competition_sources": [], "kernel_sources": [], "model_sources": []}
META
"$root/.venv/bin/kaggle" kernels push -p "$k" 2>&1 | grep -v outdated

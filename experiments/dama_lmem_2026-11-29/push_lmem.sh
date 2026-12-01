#!/usr/bin/env bash
# Push the LongMemEval-M kernel. Usage: push_lmem.sh [TAG] [OWNER] [CONFIG_JSON]
# OWNER s41r4j (default; token ~/.kaggle): code s41r4j/dama-code, selector s41r4j/dama-selectors.
# OWNER anonymousus3r (token ~/.kaggle_alt): code s41r4j/dama-code (readable by it), selector synth_ua from
# anonymousus3r/dama-m6-train (byte-identical to dama-selectors, checked 2026-11-27).
set -euo pipefail
tag="${1:-m1}"; owner="${2:-s41r4j}"; cfg="${3:-}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
k="$here/k_$tag"; rm -rf "$k"; mkdir -p "$k"
python3 - "$here/dama_lmem.py" "$here/dev_qids.json" "$k/dama_lmem.py" "$cfg" "$here/rag_expect_s10.json" <<'PY'
import json, sys
src, dev, dst, cfg, rex = sys.argv[1:]
s = open(src).read()
assert s.count("__DEV__") == 1 and s.count("__CONFIG__") == 1 and s.count("__RAGEXP__") == 1
d = json.load(open(dev)); assert len(d) == 218
if cfg:
    json.loads(cfg)
open(dst, "w").write(s.replace("__CONFIG__", cfg).replace("__DEV__", json.dumps(d)).replace("__RAGEXP__", open(rex).read()))
PY
if [ "$owner" = "s41r4j" ]; then ds='["s41r4j/dama-code", "s41r4j/dama-selectors"]'; ks='[]'; tok="$HOME/.kaggle/access_token"
else ds='["s41r4j/dama-code"]'; ks='["anonymousus3r/dama-m6-train"]'; tok="$HOME/.kaggle_alt/access_token"; fi
cat > "$k/kernel-metadata.json" <<META
{"id": "$owner/dama-lmem-$tag", "title": "DAMA lmem $tag", "code_file": "dama_lmem.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": $ds,
 "competition_sources": [], "kernel_sources": $ks, "model_sources": []}
META
KAGGLE_API_TOKEN="$(cat "$tok")" "$root/.venv/bin/kaggle" kernels push -p "$k" 2>&1 | grep -v outdated

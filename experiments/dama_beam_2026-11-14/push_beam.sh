#!/usr/bin/env bash
# Push one BEAM kernel: a copy of dama_beam.py with its CONFIG line set, plus kernel metadata.
# Usage: push_beam.sh OWNER TAG ROLE SPEC LIMIT_H [SAVED] [ARMS]
#   e.g. push_beam.sh anonymousus3r dev both dev 2.0
#        push_beam.sh s41r4j f1 full "100K:2-19+500K:0-7" 7.8
#        KSOURCES='["anonymousus3r/dama-beam-ua100","anonymousus3r/dama-m6-train"]' \
#          push_beam.sh anonymousus3r a100 diag "100K:2-19" 5.3 ua100        (run A; README "Run A")
# For OWNER=anonymousus3r set KAGGLE_API_TOKEN=$(cat ~/.kaggle_alt/access_token). Role dama/both attaches the M1
# training run (the frozen `synth` selector), which only anonymousus3r can see.
set -euo pipefail
owner="$1"; tag="$2"; role="$3"; spec="$4"; limit="$5"; saved="${6:-}"; arms="${7:-}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
k="$here/k_$tag"
rm -rf "$k"; mkdir -p "$k"
python3 - "$here/dama_beam.py" "$k/dama_beam.py" "$role" "$spec" "$limit" "$tag" "$saved" "$arms" <<'EOF'
import sys
src, dst, role, spec, limit, tag, saved, arms = sys.argv[1:]
s = open(src).read()
old = 'CONFIG = {"role": "dama", "spec": "dev", "limit_h": 2.0, "tag": "dev", "saved": "", "arms": ""}'
assert s.count(old) == 1
if role == "diag" and not saved:
    sys.exit("role diag needs SAVED (the run whose lines and summaries it re-reads)")
open(dst, "w").write(s.replace(old, f'CONFIG = {{"role": "{role}", "spec": "{spec}", "limit_h": {float(limit)}, "tag": "{tag}", "saved": "{saved}", "arms": "{arms}"}}'))
EOF
# Inputs: override with KSOURCES / DSOURCES (JSON lists). Defaults: role dama/both -> M1's training run (synth).
sources='[]'
if [ "$role" != "full" ]; then sources='["anonymousus3r/dama-m1-train"]'; fi
sources="${KSOURCES:-$sources}"
datasets="${DSOURCES:-[\"$owner/dama-code\"]}"
cat > "$k/kernel-metadata.json" <<EOF
{
  "id": "$owner/dama-beam-$tag",
  "title": "DAMA BEAM $tag",
  "code_file": "dama_beam.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true",
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": $datasets,
  "competition_sources": [],
  "kernel_sources": $sources,
  "model_sources": []
}
EOF
grep -n '^CONFIG' "$k/dama_beam.py"
"$root/.venv/bin/kaggle" kernels push -p "$k" 2>&1 | grep -v outdated

#!/usr/bin/env bash
# Run A (README "Run A"): republish the code to anonymousus3r/dama-code (the kernel's scoring jobs need the new
# train.py / beam.py), then push the diag kernel. Uses about 5 of anonymousus3r's GPU hours. Run from anywhere.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export KAGGLE_API_TOKEN="$(cat ~/.kaggle_alt/access_token)"
DAMA_OWNER=anonymousus3r "$root/code/kaggle/publish_code.sh" "audit 2026-11-16: summaries thinking off + guard; window-head output; run A (diag)"
KSOURCES='["anonymousus3r/dama-beam-ua100","anonymousus3r/dama-m6-train"]' \
  "$root/experiments/dama_beam_2026-11-14/push_beam.sh" anonymousus3r a100 diag "100K:2-19" 5.3 ua100

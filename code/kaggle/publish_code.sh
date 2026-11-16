#!/usr/bin/env bash
# Upload the current code as a new version of the private dataset s41r4j/dama-code and wait until it is ready.
# Usage (from anywhere):  code/kaggle/publish_code.sh "L1.x: what changed"
# Second account: KAGGLE_API_TOKEN=$(cat ~/.kaggle_alt/access_token) DAMA_OWNER=anonymousus3r code/kaggle/publish_code.sh "msg"
set -euo pipefail
msg="${1:?usage: code/kaggle/publish_code.sh \"message\"}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
kaggle="$root/.venv/bin/kaggle"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
(cd "$root/code" && zip -qr "$tmp/dama_code.zip" dama_train dama_agent dama_model dama_data dmbm tests notebooks README.md requirements.txt requirements-runtime.txt -x '*__pycache__*')
# imported by the paper experiments: v1 imports v0; v2 imports v1 and v2lib
(cd "$root" && zip -qr "$tmp/dama_code.zip" experiments/v0_2026-10-22/dama_paper_v0.py experiments/v1_2026-10-24/dama_paper_v1.py \
    experiments/v2_2026-10-28/v2lib.py experiments/v2_2026-10-28/dama_paper_v2.py experiments/v2b_2026-10-29/dama_paper_v2b.py \
    experiments/v2c_2026-10-30/dama_paper_v2c.py experiments/v3b_2026-11-01/dama_paper_v3b.py \
    experiments/dmbm1_2026-11-01/dama_dmbm1.py experiments/dama_v4_2026-11-02/dama_v4.py \
    experiments/dama_v4_2026-11-02/packets experiments/dama_v5_2026-11-03/dama_v5.py \
    experiments/dama_v5_2026-11-03/packets experiments/dmbm3_2026-11-07/dama_dmbm3.py experiments/dama_test1_2026-11-07/dama_test1.py experiments/dama_v6_2026-11-08/dama_v6.py experiments/dmbm4_2026-11-09/dama_dmbm4.py experiments/dama_final_2026-11-10/dama_final.py experiments/dama_m0_2026-11-11/dama_m0.py experiments/dama_m1_2026-11-11/dama_m1_gen.py experiments/dama_m1_2026-11-11/dama_m1_train.py experiments/dama_m2_2026-11-11/dama_m2.py experiments/dama_m2_2026-11-11/m0_sel.jsonl experiments/dama_m3_2026-11-12/dama_m3.py experiments/dama_m4_2026-11-14/dama_m4.py experiments/dama_m5_2026-11-14/dama_m5.py experiments/dama_beam_2026-11-14/dama_beam.py experiments/dama_m6_2026-11-14/dama_m6_gen.py experiments/dama_m6_2026-11-14/dama_m6_train.py experiments/dama_m7_2026-11-16/dama_m7_train.py)
owner="${DAMA_OWNER:-s41r4j}"
sed "s#\"s41r4j/dama-code\"#\"$owner/dama-code\"#" "$root/code/kaggle/dataset/dataset-metadata.json" > "$tmp/dataset-metadata.json"
if "$kaggle" datasets status "$owner/dama-code" >/dev/null 2>&1; then
  "$kaggle" datasets version -p "$tmp" -m "$msg"
else
  "$kaggle" datasets create -p "$tmp"            # private by default
fi
sleep 30   # right after an upload, status can still report the previous version as "ready"
# tail -1: newer CLIs print an "outdated version" warning before the status
until [ "$("$kaggle" datasets status "$owner/dama-code" 2>/dev/null | tail -1)" = "ready" ]; do sleep 15; done
echo "code version ready: $msg"

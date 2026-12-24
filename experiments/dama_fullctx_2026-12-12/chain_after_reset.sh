#!/bin/zsh
# chain_after_reset.sh ACCT FOLDER...  (ACCT: main | alt)
# Waits until the weekly GPU quota has reset (time used < 1 h), then pushes each folder in turn: push, wait until the
# kernel ends, download its output to out_<folder without k_>, next. One GPU job per account (a second one stays QUEUED).
# A kernel still QUEUED after 30 min is deleted and pushed again. Log: chain_<ACCT>.log next to this script.
# Tokens: ~/.kaggle (main) or ~/.kaggle_alt/access_token (alt), read at run time; nothing is copied.
cd "${0:A:h}"
P=../../.venv/bin/python
acct=$1; shift
LOG=chain_$acct.log
log() { echo "$(date -u '+%m-%d %H:%M') $*" >> $LOG; }
IPV4='import socket, sys, urllib3.util.connection as c
c.allowed_gai_family = lambda: socket.AF_INET
_g = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, *a, **k: _g(h, p, socket.AF_INET, *a, **k)
'
k() {
  if [[ $acct == alt ]]; then export KAGGLE_API_TOKEN=$(cat ~/.kaggle_alt/access_token); else unset KAGGLE_API_TOKEN; fi
  timeout 300 $P -c "$IPV4
from kaggle.cli import main; sys.argv = ['kaggle'] + sys.argv[1:]; sys.exit(main())" "$@" 2>&1 | grep -v outdated
}
used() {
  if [[ $acct == alt ]]; then export KAGGLE_API_TOKEN=$(cat ~/.kaggle_alt/access_token); else unset KAGGLE_API_TOKEN; fi
  timeout 120 $P -c "$IPV4
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
with api.build_kaggle_client() as kc:
    print(round(kc.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota.time_used.total_seconds() / 3600, 2))" 2>/dev/null | tail -1
}
if [[ -n $CHAIN_TEST ]]; then                                   # CHAIN_TEST=1: check the API calls and exit
  echo "used: $(used)"; echo "status: $(k kernels status $CHAIN_TEST | tail -1)"; exit 0
fi
log "start, waiting for the quota reset; folders: $*"
while true; do
  u=$(used)
  [[ -n $u ]] && (( u < 1.0 )) && break
  sleep 600
done
log "quota reset (used $u h)"
for folder in "$@"; do
  slug=$($P -c "import json;print(json.load(open('$folder/kernel-metadata.json'))['id'])")
  k kernels delete $slug -y >/dev/null 2>&1
  for i in 1 2 3 4 5; do r=$(k kernels push -p $folder | tail -1); [[ $r == *successfully* ]] && break; sleep 60; done
  log "pushed $slug: $r"
  t0=$(date +%s)
  while true; do
    sleep 300
    st=$(k kernels status $slug | tail -1)
    [[ $st == *COMPLETE* || $st == *KernelWorkerStatus.ERROR* || $st == *CANCEL* ]] && break
    if [[ $st == *QUEUED* ]] && (( $(date +%s) - t0 > 1800 )); then            # stuck in the queue: delete and push again
      k kernels delete $slug -y >/dev/null 2>&1; r=$(k kernels push -p $folder | tail -1); t0=$(date +%s); log "re-pushed $slug: $r"
    fi
  done
  log "ended $slug: $st"
  out=out_${folder#k_}; mkdir -p $out
  for i in 1 2 3 4 5; do r=$(k kernels output $slug -p $out | tail -1); [[ $r == *downloaded* ]] && break; sleep 60; done
  rm -rf $out/tmp
  log "downloaded to $out: $(ls $out | tr '\n' ' ')"
done
log "CHAIN END"

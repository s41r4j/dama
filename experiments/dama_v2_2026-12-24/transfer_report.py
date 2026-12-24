"""Aggregate independent transfer diagnostics with one cluster per history."""
from span_report import report
from pathlib import Path
import json

rows=json.loads((Path(__file__).resolve().parent/"out_transfer/transfer.json").read_text())
for b in ("lme","beam"):
    part=[r for r in rows if r["bench"]==b]
    for scope,group in [("all",part),("exact",[r for r in part if r["strength"]==2])]:
        if group:
            print(b,scope,len(set(r["qid"] for r in group)),report(group,generated=False))

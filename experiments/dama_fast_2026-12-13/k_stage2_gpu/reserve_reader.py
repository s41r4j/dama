"""Use the compact reader's explicit system messages for timed dev packets."""
import json
from pathlib import Path
from matched_reader import select


def assemble(inputs,root,manifest):
    expected={(b,q,p):h for b,q,p,h in manifest}
    assert len(expected)==len(manifest)==len(set(expected.values()))>0
    jobs={b:[] for b in ("beam","locomo","lme")}
    for b,row in select(inputs,root,expected,None,"reserve.json"):
        assert row["rendered_tokens"]<=1500 and row["rules"]
        jobs[b].append(row)
    return jobs


def compact_jobs():
    root=Path(__file__).resolve().parent
    jobs=assemble(Path("/kaggle/input"),root,json.loads((root/"compact_keys.json").read_text()))
    return jobs, {"reserve_"+b:v for b,v in jobs.items()}

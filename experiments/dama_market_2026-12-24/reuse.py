"""Audit dev reuse without exporting any text or identifiers."""
import hashlib
import json
from itertools import groupby
from pathlib import Path


def digest(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=True).encode()).digest()


def audit(rows):
    histories,sessions,turns,dated=[],[],[],[]
    content=[]
    for r in rows:
        if r["split"]!="dev":
            raise ValueError("dev only")
        ordered=[]
        for sid,g in groupby(r["turns"],key=lambda t:t["session"]):
            seq=[(t["date"],t["speaker"],t["text"]) for t in g]
            ordered.append((sid,seq))
            content.append(digest(seq))
            sessions.append(digest((sid,seq)))
            for date,role,text in seq:
                turns.append(digest((role,text)))
                dated.append(digest((date,role,text)))
        histories.append(digest(ordered))
    return {k:(len(v),len(set(v))) for k,v in dict(histories=histories,sessions=sessions,
            session_content=content,role_text=turns,dated=dated).items()}


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]/"dama_fast_2026-12-13"
    rows=json.loads((root/"out_kaggle_stage2/lme_complete.json").read_text())
    assert len(rows)==218 and {r["qid"] for r in rows}==set(json.loads((root/"out_colab_stage1b/lme_qids.json").read_text()))
    print(audit(rows))

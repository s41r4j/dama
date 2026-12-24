"""Rehearse the remote join using local CPU outputs and pinned reader rows."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from compare import HERE, FROZEN
from cross_report import report as cross, constant
from matched_report import report as matched
from matched_reader import fingerprint, select


def prepare(dest):
    fast=HERE.parent
    paths=[fast/"out_matched_22/matched.json",fast/"out_cross_22/matched.json"]
    pending=matched(paths[0])+cross(paths[1])
    rules=constant("dama_model/memory.py","READER_RULES")
    rules=dict(lme=rules["assistant"],locomo=rules["two_people"],beam=constant("dmbm/beam.py","READER_SYSTEM"))
    expected={}
    with TemporaryDirectory() as work:
        staging=Path(work)
        dates={}
        for b in rules:
            source=fast/f"out_kaggle_stage2/deadline_{b}_complete.json"
            (staging/source.name).symlink_to(source)
            dates[b]={r["qid"]:r.get("date") for r in json.loads(source.read_text())}
        for path in paths:
            folder=staging/path.parent.name
            folder.mkdir()
            (folder/path.name).symlink_to(path)
            for r in json.loads(path.read_text())["rows"]:
                b=r.get("bench","lme")
                key=(b,r["qid"],r["policy"])
                if key in pending:
                    expected[key]=fingerprint(b,dict(r,date=dates[b][r["qid"]]))
        assert sorted(expected)==sorted(pending)
        rows=list(select(staging,FROZEN,expected.copy(),rules))
        assert len(rows)==len(set(fingerprint(b,r) for b,r in rows))==len(expected)
        assert all("answer" not in r and "score" not in r for b,r in rows)
    dest.mkdir(exist_ok=True)
    (dest/"pending.json").write_text(json.dumps([list(k)+[v] for k,v in sorted(expected.items())]))
    print("Validated pending count",len(expected))

if __name__=="__main__":
    prepare(Path(sys.argv[1]))

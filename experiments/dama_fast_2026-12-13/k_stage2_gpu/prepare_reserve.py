"""Rehearse a deduplicated dev reader join. No submission or credentials."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from reserve_report import ROOT, report, judgment_cache
from reserve_reader import assemble
from matched_reader import fingerprint


def prepare(path,arms=("10ms","5ms")):
    run=json.loads(path.read_text())
    result=report(run,arms)
    _,key,scores,_,_,_=judgment_cache()
    pending={}
    for r in run["rows"]:
        b=r["bench"]
        h=key(b,r)
        if h not in scores:
            pending.setdefault(h,[b,r["qid"],r["policy"],h])
    assert len(pending)==result["unique_missing"]
    manifest=list(pending.values())
    with TemporaryDirectory() as tmp:
        inputs=Path(tmp)
        (inputs/"reserve.json").symlink_to(path)
        for b in ("beam","lme","locomo"):
            source=ROOT/f"out_kaggle_stage2/deadline_{b}_complete.json"
            (inputs/source.name).symlink_to(source)
        jobs=assemble(inputs,ROOT/"out_colab_stage1b",manifest)
        assert {fingerprint(b,r) for b,v in jobs.items() for r in v}==pending.keys()
        assert all("answer" not in r and "score" not in r for v in jobs.values() for r in v)
        print({b:len(v) for b,v in jobs.items()})
    return manifest


if __name__=="__main__":
    manifest=prepare(ROOT/"out_reserve_23/reserve.json")
    dest=ROOT/"k_reserve_reader_23"
    dest.mkdir(exist_ok=True)
    with (dest/"compact_keys.json").open("x") as f:
        json.dump(manifest,f)

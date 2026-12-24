"""Rehearse the private reader join locally. Only write source keys and digests."""
from tempfile import TemporaryDirectory
from contention_delta import ROOT, json, plan
from contention_reader import assemble
from pathlib import Path

if __name__=="__main__":
    manifest=plan()["manifest"]
    with TemporaryDirectory() as temp:
        inputs=Path(temp)
        for path in ("out_expiry_0/expiry.json","out_expiry_1/expiry.json",
                     "out_contention/contention.json","out_contention_reverse/reverse.json",
                     *(f"out_kaggle_stage2/deadline_{b}_complete.json" for b in ("lme","locomo","beam"))):
            dest=inputs/path
            dest.parent.mkdir(exist_ok=True)
            dest.symlink_to(ROOT/path)
        jobs=assemble(inputs,ROOT/"out_colab_stage1b",manifest)
        print({k:len(v) for k,v in jobs.items()})
    dest=ROOT/"k_contention_reader"
    dest.mkdir(exist_ok=True)
    with (dest/"compact_keys.json").open("x") as f:
        json.dump(manifest,f)

"""Stage only generated training data and the pinned development cache. Private only."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
FAST=ROOT/"experiments/dama_fast_2026-12-13"


def stage():
    dest=Path(tempfile.mkdtemp(prefix="dama-private-training-"))
    source=ROOT/"research_notes/Fable_5.2_researcher/experiments"
    with zipfile.ZipFile(dest/"support.bin","w",zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for name,n in (("m1",12173),("m6",19359)):
            folder,=source.glob(f"dama_{name}_*/out_gen/paper/{name}")
            assert sum(1 for _ in (folder/"qa.jsonl").open())==n
            for f in ("histories.jsonl","qa.jsonl"):
                archive.write(folder/f,name+"/"+f)
        for i in range(2):
            f=f"teacher_{i}of2.jsonl"
            archive.write(FAST/"out_teacher"/f,f)
        archive.write(FAST/"out_colab_stage1b/B/cache/lme_dev.pkl","lme_dev.pkl")
    (dest/"dataset-metadata.json").write_text(json.dumps(dict(title="DAMA V2 Support Data",
        id="anonymousus3r/dama-v2-support-data",licenses=[dict(name="other")])))
    print(hashlib.file_digest((dest/"support.bin").open("rb"),"sha256").hexdigest(),dest)


if __name__=="__main__":
    stage()

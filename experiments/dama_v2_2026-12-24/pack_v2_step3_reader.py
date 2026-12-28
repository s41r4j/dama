"""Stage private dual-T4 Step 3 paired reader job for Step 1 + Step 2 CPU winners."""
import base64
import gzip
import json
import sys
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAST = HERE.parent / "dama_fast_2026-12-13"
STAGE = FAST / "k_stage2_gpu"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STAGE))
from v2_cpu_report import load_all_cached_judgments  # noqa: E402
import pack  # noqa: E402


def build_manifest():
    key_fn, cached = load_all_cached_judgments()
    seen_digests = set(cached.keys())
    manifest = []
    sources = [
        ("provenance_cpu.json.gz", HERE / "out_provenance_cpu/provenance_cpu.json.gz",
         ("base", "adaptive", "prov", "adapt_prov")),
        ("exchange_cpu.json.gz", HERE / "out_exchange_cpu/exchange_cpu.json.gz",
         ("base", "exch", "exch_reply", "exch_prov")),
    ]
    for src_name, gz_path, arms in sources:
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            rows = json.load(f)["rows"]
        for r in rows:
            if r["arm"] not in arms:
                continue
            h = key_fn(r["bench"], r)
            if h not in seen_digests:
                seen_digests.add(h)
                manifest.append([src_name, r["bench"], r["qid"], r["arm"], h])
    return manifest


def main(manifest=None, step=3):
    if manifest is None:
        manifest = build_manifest()
    assert step in (3, 6, 8, 11)
    assert len(manifest) == len({x[-1] for x in manifest}) > 0
    dest = Path(tempfile.mkdtemp(prefix="v2-step3-reader-")) / "k_reserve_reader_23"
    dest.mkdir()
    (dest / "compact_keys.json").write_text(json.dumps(manifest))

    sys.argv = ["pack.py", str(dest), "--reserve"]
    pack.main()

    p = dest / "run_stage2.py"
    s = p.read_text()
    b64 = s.split("PAYLOAD = '")[1].split("'")[0]
    buf = BytesIO()
    with zipfile.ZipFile(BytesIO(base64.b64decode(b64))) as old, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in old.namelist():
            if name != "compact_reader.py":
                z.writestr(name, old.read(name))
        z.writestr("compact_reader.py", f"STEP = {step}\n" + (HERE / "v2_step3_jobs.py").read_text())
        for f in (ROOT / "code/dama_model").glob("*.py"):
            z.write(f, "code/dama_model/" + f.name)
        z.write(ROOT / "code/dmbm/beam.py", "code/dmbm/beam.py")
    p.write_text(s.replace(b64, base64.b64encode(buf.getvalue()).decode()))

    meta_path = dest / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.update(
        id="anonymousus3r/dama-v2-step3-reader",
        title="DAMA V2 Step3 Reader",
        enable_gpu=True,
        enable_tpu=False,
        is_private=True,
        machine_shape="NvidiaTeslaT4",
        dataset_sources=["anonymousus3r/dama-stage1b-beam-inputs"],
        kernel_sources=[
            "anonymousus3r/dama-v2-provenance-cpu",
            "anonymousus3r/dama-v2-exchange-cpu",
            "anonymousus3r/dama-stage-2-cpu-reader",
        ],
    )
    if step == 6:
        meta.update(id="anonymousus3r/dama-v2-step6-reader", title="DAMA V2 Step6 Reader")
        meta["kernel_sources"][:2] = ["anonymousus3r/dama-v2-calib-cpu", "anonymousus3r/dama-v2-step5-cpu"]
    if step == 8:
        meta.update(id="anonymousus3r/dama-v2-step8-reader", title="DAMA V2 Step8 Reader")
        meta["kernel_sources"][:2] = ["anonymousus3r/dama-v2-step8-cpu"]
    if step == 11:
        meta.update(id="anonymousus3r/dama-v2-step11-reader", title="DAMA V2 Step11 Reader")
        meta["kernel_sources"][:2] = ["anonymousus3r/dama-v2-step11j0-cpu"]
    meta_path.write_text(json.dumps(meta))
    compile(p.read_text(), "run_stage2.py", "exec")
    print(f"MANIFEST_COUNT={len(manifest)}")
    print(dest)


if __name__ == "__main__":
    main()

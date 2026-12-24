"""Package the private Stage 2 runner without copying weights or dev answers."""
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENTS = ROOT / "experiments"

BOOTSTRAP = """
from io import BytesIO
from pathlib import Path
import base64
import os
import shutil
import subprocess
import sys
import zipfile

bundle, = Path("/kaggle/input").rglob("bundle.bin")
work = Path("/kaggle/temp/stage2_reader")
work.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(work)
with zipfile.ZipFile(BytesIO(base64.b64decode(PAYLOAD))) as archive:
    archive.extractall(work)
model = work / "B" / "colbert"
shutil.copytree(work / "shared", model, dirs_exist_ok=True)
(model / "bert/model.safetensors").symlink_to(bundle.parent / "model.safetensors")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken", "sentence_transformers"], check=True)
paths = [work / "code", *[p for p in (work / "experiments").iterdir() if p.is_dir()]]
env = dict(os.environ, DAMA_STAGE2_ROOT=str(work), DAMA_STAGE2_DATA=str(bundle.parent),
           PYTHONPATH=os.pathsep.join(map(str, paths)), HF_HUB_DISABLE_XET="1",
           TOKENIZERS_PARALLELISM="false")
subprocess.run([sys.executable, "-u", str(work / "reader.py")], env=env, check=True)
"""


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    focused = "--focused" in sys.argv
    reserve = "--reserve" in sys.argv
    factorial = "--factorial" in sys.argv
    contention = "--contention" in sys.argv or factorial
    if contention:
        mode = "factorial" if factorial else "contention"
        assert sys.argv[2:] == ["--"+mode] and dest.name == f"k_{mode}_reader"
    compact = "--compact" in sys.argv or reserve or contention
    if reserve:
        assert sys.argv[2:] == ["--reserve"] and dest.name == "k_reserve_reader_23"
    payload = BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(HERE / "reader.py", "reader.py")
        if compact:
            archive.write(HERE / "matched_reader.py", "matched_reader.py")
            module = "contention_reader.py" if contention else "reserve_reader.py" if reserve else "compact_reader.py"
            archive.write(HERE / module, "compact_reader.py")
            archive.write(dest / "compact_keys.json", "compact_keys.json")
        if "--matched" in sys.argv:
            archive.write(HERE / "matched_reader.py", "matched_reader.py")
            archive.write(dest / "pending.json", "pending.json")
        if focused:
            archive.write(HERE / "focused.py", "focused.py")
        for prefix in ("v0", "v1", "v2", "v2b", "v2c", "v3b"):
            directory, = EXPERIMENTS.glob(f"{prefix}_*")
            for script in directory.glob("*.py"):
                archive.write(script, script.relative_to(ROOT))
        for package in ("dama_agent", "dama_train"):
            for script in (ROOT / "code" / package).rglob("*.py"):
                if script.is_file():
                    archive.write(script, script.relative_to(ROOT))
        for bench in ("lme", "locomo", "beam"):
            filename = f"{bench}_qids.json"
            archive.write(HERE.parent / "out_colab_stage1b" / filename, filename)
    encoded = base64.b64encode(payload.getvalue()).decode()
    cpu = "--cpu-packets" in sys.argv[2:]
    sources = ["anonymousus3r/dama-stage-2-reader", "anonymousus3r/dama-stage-2-cpu-sweep"] if cpu else []
    setup = "import os\nos.environ['DAMA_CPU_PACKETS'] = '1'\n" if cpu else ""
    recovery = "--recovery" in sys.argv[2:]
    if recovery:
        assert not cpu
        setup = "import os\nos.environ['DAMA_RECOVERY'] = '1'\n"
        sources = ["anonymousus3r/dama-recovery-screen", "anonymousus3r/dama-stage-2-cpu-reader",
                   "anonymousus3r/dama-stage-2-cpu-sweep"]
    if focused:
        assert not cpu and not recovery
        rank = sys.argv[sys.argv.index("--focused") + 1]
        assert rank in {"adaptive", "none", "equal", "light", "speaker", "equal_speaker", "light_speaker"}
        setup = f"import os\nos.environ['DAMA_FOCUSED'] = {rank!r}\n"
        sources = ["anonymousus3r/dama-rank-screen", "anonymousus3r/dama-stage-2-cpu-reader",
                   "anonymousus3r/dama-stage-2-cpu-sweep"]
    adaptive = focused and rank == "adaptive"
    if adaptive:
        sources = ["anonymousus3r/dama-adaptive-validation", "anonymousus3r/dama-stage-2-cpu-reader",
                   "anonymousus3r/dama-recovery-reader", "anonymousus3r/dama-focused-reader"]
    if compact or "--matched" in sys.argv:
        assert not any((cpu,focused,recovery))
        sources = ["anonymousus3r/dama-matched-warmups", "anonymousus3r/dama-matched-cross",
                   "anonymousus3r/dama-stage-2-cpu-reader"]
        setup = "import os\nos.environ['DAMA_MATCHED'] = '1'\n"
    if compact:
        setup = setup.replace("DAMA_MATCHED", "DAMA_COMPACT")
    if reserve:
        sources = ["anonymousus3r/dama-render-reserve", "anonymousus3r/dama-stage-2-cpu-reader"]
    (dest / "run_stage2.py").write_text(setup + f"PAYLOAD = {encoded!r}\n" + BOOTSTRAP)
    metadata = {
        "id": "anonymousus3r/dama-reserve-reader" if reserve else "anonymousus3r/dama-compact-reader" if compact else "anonymousus3r/dama-matched-reader" if "--matched" in sys.argv else "anonymousus3r/dama-adaptive-reader" if adaptive else "anonymousus3r/dama-focused-reader" if focused else "anonymousus3r/dama-recovery-reader" if recovery else "anonymousus3r/dama-stage-2-cpu-reader" if cpu else "anonymousus3r/dama-stage-2-reader",
        "title": "DAMA Reserve Reader" if reserve else "DAMA Compact Reader" if compact else "DAMA Matched Reader" if "--matched" in sys.argv else "DAMA Adaptive Reader" if adaptive else "DAMA Focused Reader" if focused else "DAMA Recovery Reader" if recovery else "DAMA Stage 2 CPU Reader" if cpu else "DAMA Stage 2 Reader",
        "code_file": "run_stage2.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["anonymousus3r/dama-stage1b-beam-inputs"],
        "kernel_sources": sources, "competition_sources": [],
    }
    if contention:
        metadata.update(id="anonymousus3r/dama-contention-reader", title="DAMA Contention Reader",
                        kernel_sources=["anonymousus3r/dama-" + name for name in (
                            "expiry-0", "expiry-1", "contention-dec24", "contention-reverse", "stage-2-cpu-reader")])
    if factorial:
        metadata.update(id="anonymousus3r/dama-factorial-reader", title="DAMA Factorial Reader")
        metadata["kernel_sources"].extend(f"anonymousus3r/dama-locomo-factorial-{n}" for n in (0,1))
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata))


if __name__ == "__main__":
    main()

"""Non-blocking Stage 1A launcher & status monitor for Colab (NVIDIA L4 / A100).

Avoids `from __future__ import annotations` because `colab exec --env KEY=VALUE`
prepends `import os; os.environ[...] = ...` before line 1 of the script.

Actions (controlled by `STAGE1A_ACTION` env var):
  - `start`: runs an isolated 2-step worst-case VRAM probe (`grad_ckpt=False`),
    then spawns a detached `stage1a_worker.py` (`finetune` -> Phase 1 archive
    -> `rows` + `train` -> Phase 2 archive) and returns JSON immediately.
  - `status`: fast (<2s, no torch import) JSON status using `/proc/<pid>/stat`,
    `nvidia-smi`, state/meta/manifest files, and `stage1a.log` tail.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DAMA_ROOT", "/content/DAMA"))
OUT = Path("/content/out_stage1a")
CACHE = OUT / "cache"
LOG = OUT / "stage1a.log"
PID_FILE = OUT / "stage1a.pid"
STATE_FILE = OUT / "stage1a_state.json"
META_FILE = OUT / "stage1a_meta.json"
WORKER_FILE = OUT / "stage1a_worker.py"
PROBE_FILE = OUT / "vram_probe.py"
ARCHIVE_FT = Path("/content/stage1a_colbert_ft.tar.gz")
ARCHIVE_RT = Path("/content/stage1a_rows_train.tar.gz")

PROBE_SRC = r'''import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DAMA_ROOT", "/content/DAMA"))
sys.path.insert(0, str(ROOT / "code" if (ROOT / "code").exists() else ROOT))

import torch
from dama_model.fast import ColBERT, D_MAX, Q_LEN, colbert_scores

def main():
    if not torch.cuda.is_available():
        print(json.dumps({
            "gpu": "cpu",
            "vram_gb": 0.0,
            "peak_gb": 0.0,
            "reserved_gb": 0.0,
            "grad_ckpt": True,
            "probe_error": "cuda not available",
        }), flush=True)
        return

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024 ** 3), 2)
    gpu_name = torch.cuda.get_device_name(0)
    peak_gb = 0.0
    reserved_gb = 0.0
    grad_ckpt = True
    probe_error = None

    try:
        torch.cuda.reset_peak_memory_stats()
        cb = ColBERT("cuda", kind="gte", pool_factor=1)
        cb.bert.train()
        cb.lin.train()
        scale = torch.nn.Parameter(torch.tensor(4.0, device="cuda"))
        params = list(cb.bert.parameters()) + list(cb.lin.parameters())
        opt = torch.optim.AdamW(
            [{"params": params, "lr": 2e-5}, {"params": [scale], "lr": 1e-3}],
            weight_decay=0.01,
        )
        amp = torch.amp.GradScaler("cuda", enabled=True)
        own = torch.arange(4, device="cuda", dtype=torch.long).repeat_interleave(24)

        for _ in range(2):
            qi = torch.full((4, Q_LEN), 100, device="cuda", dtype=torch.long)
            qa = torch.ones((4, Q_LEN), device="cuda", dtype=torch.long)
            di = torch.full((96, D_MAX), 100, device="cuda", dtype=torch.long)
            da = torch.ones((96, D_MAX), device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16):
                s = (colbert_scores(cb, qi, qa, di, da, own) * scale).view(4, 24)
            t = torch.zeros((4, 24), device="cuda", dtype=torch.float32)
            kl = torch.nn.functional.kl_div(
                torch.log_softmax(s, -1), torch.softmax(t, -1), reduction="none"
            ).sum(-1)
            loss = (kl + 0.5 * torch.logsumexp(s, -1)).mean()
            opt.zero_grad()
            amp.scale(loss).backward()
            amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            amp.step(opt)
            amp.update()

        torch.cuda.synchronize()
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        reserved_gb = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 2)
        grad_ckpt = max(peak_gb, reserved_gb) > (vram_gb - 2.5)
    except Exception as exc:
        probe_error = f"{type(exc).__name__}: {exc}"
        grad_ckpt = True

    print(json.dumps({
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "peak_gb": peak_gb,
        "reserved_gb": reserved_gb,
        "grad_ckpt": grad_ckpt,
        "probe_error": probe_error,
    }), flush=True)

if __name__ == "__main__":
    main()
'''

WORKER_SRC = r'''import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("DAMA_ROOT", "/content/DAMA"))
OUT = Path("/content/out_stage1a")
CACHE = OUT / "cache"
STATE_FILE = OUT / "stage1a_state.json"
META_FILE = OUT / "stage1a_meta.json"
ARCHIVE_FT = Path("/content/stage1a_colbert_ft.tar.gz")
ARCHIVE_RT = Path("/content/stage1a_rows_train.tar.gz")

PHASE1_WANTED = [
    "colbert_ft",
    "manifest_phase1.json",
    "results_ft_phase1.json",
    "run.log",
]

PHASE2_WANTED = [
    "manifest.json",
    "manifest_phase1.json",
    "results_ft.json",
    "results_ft_phase1.json",
    "run.log",
    "stage1a.log",
    "stage1a_meta.json",
    "cache/lme_dev.pkl",
    "cache/train_ft_distill.json",
    "cache/train_ft.json",
    "cache/fastnet_ft_distill/fastnet.pt",
    "cache/fastnet_ft_distill/fastnet.json",
    "cache/fastnet_ft_distill/colbert/colbert.json",
    "cache/fastnet_ft/fastnet.pt",
    "cache/fastnet_ft/fastnet.json",
    "cache/fastnet_ft/colbert/colbert.json",
]

def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}

def write_json(path: Path, data: dict) -> None:
    part = path.with_suffix(".part.json")
    part.write_text(json.dumps(data, indent=2, default=str))
    part.replace(path)

def pack_archive(archive_path: Path, rel_paths: list[str]) -> float:
    tmp_arch = archive_path.with_suffix(".part.tar.gz")
    with tarfile.open(tmp_arch, "w:gz") as tf:
        for rel in rel_paths:
            src = OUT / rel
            if src.exists():
                tf.add(src, arcname=rel)
    tmp_arch.replace(archive_path)
    return round(archive_path.stat().st_size / (1024 * 1024), 2)

def run_ft_stages(cfg: dict) -> int:
    env = {
        **os.environ,
        "DAMA_FT_OUT": str(OUT),
        "DAMA_FAST_CACHE": str(CACHE),
        "DAMA_TEACHER": str(
            ROOT / "experiments/dama_fast_2026-12-13/out_teacher/teacher_*of*.jsonl"
        ),
        "DAMA_FT_CONFIG": json.dumps(cfg),
        "PYTHONUNBUFFERED": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-u", str(ROOT / "experiments/dama_fast_2026-12-13/ft_colbert.py")],
        env=env,
        cwd=str(ROOT),
        check=False,
    )
    return int(proc.returncode)

def main() -> None:
    meta = read_json(META_FILE)
    grad_ckpt = bool(meta.get("grad_ckpt", True))
    base_cfg = {
        "kind": "gte",
        "lr": 2e-5,
        "bq": 4,
        "lines": 24,
        "epochs": 0.5,
        "scale": 4.0,
        "fast_epochs": 4,
        "device": "cuda",
        "max_examples": 0,
        "sets": ["lme_dev", "m6", "m1"],
        "train_sets": ["m6", "m1"],
        "retrieval": "bge",
        "pool_factor": 1,
        "adaptive_dense_k": False,
        "win_head": 0,
        "grad_ckpt": grad_ckpt,
        "ckpt_every": 250,
        "resume": True,
        "keep_cache": True,
        "expect_teacher_q": 31532,
        "expect_train_ex": 29884,
        "limit_h": 0,
        "ft_max_h": 0,
        "rows_max_h": 0,
        "train_max_h": 0,
    }
    state = {
        "state": "phase1_running",
        "started_at": time.time(),
        "phase1_ready": False,
        "all_done": False,
        "grad_ckpt": grad_ckpt,
        "error": None,
    }
    write_json(STATE_FILE, state)
    print(f"[worker] started grad_ckpt={grad_ckpt}", flush=True)

    try:
        manifest = read_json(OUT / "manifest.json")
        ft_done = (
            manifest.get("steps", 0) >= manifest.get("target_steps", 0) > 0
            and (OUT / "colbert_ft" / "colbert.json").exists()
        )
        if not ft_done:
            print("[worker] Phase 1 (finetune) starting", flush=True)
            rc = run_ft_stages({**base_cfg, "stages": ["finetune"]})
            manifest = read_json(OUT / "manifest.json")
            results = read_json(OUT / "results_ft.json")
            errors = results.get("errors") or {}
            steps = manifest.get("steps", 0)
            target_steps = manifest.get("target_steps", 0)
            if rc != 0 or errors or not (steps >= target_steps > 0) or not (OUT / "colbert_ft" / "colbert.json").exists():
                raise RuntimeError(
                    f"Phase 1 failed: rc={rc} steps={steps}/{target_steps} errors={errors}"
                )
            shutil.copy2(OUT / "manifest.json", OUT / "manifest_phase1.json")
            shutil.copy2(OUT / "results_ft.json", OUT / "results_ft_phase1.json")
        else:
            if not (OUT / "manifest_phase1.json").exists() and (OUT / "manifest.json").exists():
                shutil.copy2(OUT / "manifest.json", OUT / "manifest_phase1.json")
            if not (OUT / "results_ft_phase1.json").exists() and (OUT / "results_ft.json").exists():
                shutil.copy2(OUT / "results_ft.json", OUT / "results_ft_phase1.json")

        p1_mb = pack_archive(ARCHIVE_FT, PHASE1_WANTED)
        state.update(
            state="phase2_running",
            phase1_ready=True,
            phase1_mb=p1_mb,
            phase1_finished_at=time.time(),
        )
        write_json(STATE_FILE, state)
        print(f"[worker] Phase 1 complete; packed {ARCHIVE_FT} ({p1_mb:.2f} MB)", flush=True)

        print("[worker] Phase 2 (rows + train) starting", flush=True)
        rc = run_ft_stages({**base_cfg, "stages": ["rows", "train"]})
        manifest = read_json(OUT / "manifest.json")
        results = read_json(OUT / "results_ft.json")
        errors = results.get("errors") or {}
        if rc != 0 or manifest.get("completed") is not True or errors:
            raise RuntimeError(
                f"Phase 2 failed: rc={rc} completed={manifest.get('completed')} errors={errors}"
            )

        p2_mb = pack_archive(ARCHIVE_RT, PHASE2_WANTED)
        state.update(
            state="done",
            phase1_ready=True,
            all_done=True,
            phase2_mb=p2_mb,
            finished_at=time.time(),
        )
        write_json(STATE_FILE, state)
        print(f"[worker] ALL DONE; packed {ARCHIVE_RT} ({p2_mb:.2f} MB)", flush=True)
    except Exception as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        write_json(STATE_FILE, state)
        print(f"[worker] FAILED: {state['error']}", flush=True)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
'''


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def write_json(path: Path, data: dict) -> None:
    part = path.with_suffix(".part.json")
    part.write_text(json.dumps(data, indent=2, default=str))
    part.replace(path)


def pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            parts = stat.read_text().rsplit(")", 1)[1].split()
            if parts and parts[0] == "Z":
                return False
        except OSError:
            pass
    return True


def read_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    raw = PID_FILE.read_text().strip()
    return int(raw) if raw.isdigit() else None


def nvidia_smi_line() -> str | None:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None


def log_tail_and_step() -> tuple[list[str], str | None]:
    if not LOG.exists():
        return [], None
    text = LOG.read_text(errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    step_lines = [ln for ln in lines if re.search(r"\bstep\s+\d+/\d+", ln)]
    return lines[-12:], (step_lines[-1] if step_lines else None)


def collect_status(action: str) -> dict:
    pid = read_pid()
    alive = pid_alive(pid)
    state = read_json(STATE_FILE)
    meta = read_json(META_FILE)
    manifest = read_json(OUT / "manifest.json")
    tail, last_step = log_tail_and_step()
    ft_mb = round(ARCHIVE_FT.stat().st_size / (1024 * 1024), 2) if ARCHIVE_FT.exists() else None
    rt_mb = round(ARCHIVE_RT.stat().st_size / (1024 * 1024), 2) if ARCHIVE_RT.exists() else None
    return {
        "action": action,
        "pid": pid,
        "pid_alive": alive,
        "state": state.get("state"),
        "phase1_ready": bool(state.get("phase1_ready")) and ARCHIVE_FT.exists(),
        "all_done": bool(state.get("all_done")) and ARCHIVE_RT.exists(),
        "error": state.get("error"),
        "meta": meta,
        "manifest": {
            k: manifest.get(k)
            for k in ("steps", "target_steps", "completed", "colbert_sha", "dim")
            if k in manifest
        },
        "gpu_status": nvidia_smi_line(),
        "archive_ft_mb": ft_mb,
        "archive_rt_mb": rt_mb,
        "last_step": last_step,
        "log_tail": tail,
    }


def run_probe() -> dict:
    PROBE_FILE.write_text(PROBE_SRC)
    env = {**os.environ, "DAMA_ROOT": str(ROOT), "PYTHONUNBUFFERED": "1"}
    try:
        res = subprocess.run(
            [sys.executable, "-u", str(PROBE_FILE)],
            env=env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if res.returncode == 0 and lines:
            for ln in reversed(lines):
                try:
                    return json.loads(ln)
                except json.JSONDecodeError:
                    continue
        err = (res.stderr or res.stdout or f"rc={res.returncode}").strip()[-1000:]
        return {
            "gpu": "unknown",
            "vram_gb": 0.0,
            "peak_gb": 0.0,
            "reserved_gb": 0.0,
            "grad_ckpt": True,
            "probe_error": err,
        }
    except Exception as exc:
        return {
            "gpu": "unknown",
            "vram_gb": 0.0,
            "peak_gb": 0.0,
            "reserved_gb": 0.0,
            "grad_ckpt": True,
            "probe_error": f"{type(exc).__name__}: {exc}",
        }


def action_start() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    existing_pid = read_pid()
    if pid_alive(existing_pid):
        print(json.dumps(collect_status("start"), indent=2, default=str), flush=True)
        return

    meta = run_probe()
    write_json(META_FILE, meta)

    WORKER_FILE.write_text(WORKER_SRC)
    env = {**os.environ, "DAMA_ROOT": str(ROOT), "PYTHONUNBUFFERED": "1"}
    with LOG.open("ab") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(WORKER_FILE)],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(ROOT),
            start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid))
    time.sleep(2.0)
    alive = pid_alive(proc.pid)
    status = collect_status("start")
    print(json.dumps(status, indent=2, default=str), flush=True)
    if not alive and not status.get("all_done"):
        raise SystemExit(1)


def action_status() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps(collect_status("status"), indent=2, default=str), flush=True)


def main() -> None:
    action = os.environ.get("STAGE1A_ACTION", "status").strip().lower()
    if action == "start":
        action_start()
    elif action == "status":
        action_status()
    else:
        raise ValueError(f"Unsupported STAGE1A_ACTION: {action!r}")


if __name__ == "__main__":
    main()

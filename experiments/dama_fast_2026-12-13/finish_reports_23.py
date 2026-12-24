"""Wait only for validated local downloads. Never start or retry a remote job."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
G2=HERE.parent/"dama_fullctx_2026-12-12"
sys.path.insert(0,str(G2))
from analyze_g2 import checked_rows, DAMA


def g2_ready():
    if not all((G2/f"out_g2_6p{i}").is_dir() for i in (0,1)):
        return False
    paths=list(G2.glob("out_g2_*/fullctx_holdout_*_full.jsonl"))
    full=checked_rows(paths)
    assert len(full)==272 and full.keys()==checked_rows([DAMA]).keys()
    assert sum(len(p.read_text().splitlines()) for p in paths)==272
    return True


def compact_ready():
    log=(HERE/"queue_compact_23.log").read_text()
    return "415 validated judgments" in log and (HERE/"out_compact_live_23/compact_live.json").is_file()


def finish():
    pending={"G2":g2_ready,"compact":compact_ready}
    for _ in range(288):
        for name,check in list(pending.items()):
            try:
                if not check():
                    continue
                if name=="G2":
                    if not (G2/"G2_RESULT.md").exists():
                        subprocess.run([sys.executable,"-B",str(G2/"analyze_g2.py")],check=True,stdout=subprocess.DEVNULL)
                else:
                    dest=HERE/"out_compact_reader_23/paired_report.json"
                    output=subprocess.check_output([sys.executable,"-B",str(HERE/"k_stage2_gpu/compact_report.py")],text=True)
                    assert json.loads(output)["unique"]==415
                    with dest.open("x") as fp:
                        fp.write(output)
                print(time.strftime("%F %T"),name,"report ready",flush=True)
            except Exception as exc:
                print(time.strftime("%F %T"),name,"check failed",type(exc).__name__,flush=True)
            del pending[name]
        if not pending:
            return
        time.sleep(300)
    print("Pending after 24 hours",sorted(pending),flush=True)


if __name__=="__main__":
    finish()

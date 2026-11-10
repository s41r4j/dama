"""Kaggle kernel for part 'full1' of the DAMA final test; the code is experiments/dama_final_2026-11-10/dama_final.py."""
import glob
import sys
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_final_full1.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_final_2026-11-10/dama_final.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent))
import dama_final as F

if __name__ == "__main__":
    F.main_full(1)

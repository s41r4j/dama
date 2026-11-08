"""DAMA test 2a (2026-11-08): the four test arms test1 did not reach (its time limit went to full context).
Same code, seeded sample, prompt P4, reader and judge as test1 (experiments/dama_test1_2026-11-07); rows pair with
test1's by qid. Arms: dama_A0, dama_v5_s25, summary_memory, rag_hybrid_rerank. Time limit 3.0 h, checked in every arm.
"""
import glob
import sys
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_test2a.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T

T.TAG = "test2a"
T.ARMS = [("dama_A0", 48), ("dama_v5_s25", 48), ("summary_memory", 48), ("rag_hybrid_rerank", 48)]
T.v0.TIME_LIMIT_H = 1.0 if T.SMOKE else 3.0

if __name__ == "__main__":
    T.main()

"""DAMA test 2b (2026-11-08): full context (raw LLM, prompt P4) on the 108 sampled test questions test1 did not reach,
the 50 adversarial ones first. Same seeded sample as test1; rows pair by qid. Kernel source: s41r4j/dama-test1 (its
full-context rows say which questions are done). Concurrency 6 (~50 s per question); time limit 2.6 h.
"""
import glob
import sys
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_test2b.py")).resolve().parent
hits = glob.glob("/kaggle/input/**/experiments/dama_test1_2026-11-07/dama_test1.py", recursive=True)
sys.path.insert(0, str(Path(min(hits, key=len)).parent if hits else HERE.parent / "dama_test1_2026-11-07"))
import dama_test1 as T

T.TAG = "test2b"
T.v0.TIME_LIMIT_H = 1.0 if T.SMOKE else 2.6

if __name__ == "__main__":
    T.main_full("/kaggle/input/**/methods/test1_full_context_P4.jsonl")

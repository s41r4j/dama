"""DAMA-fast distillation targets (2026-12-13): the shipped selector's (synth_ua, seed 13) keep-probabilities on the
generated training questions (M1 + M6, the data it was trained on). No dev, holdout or test row is read.
One output line per question: {"set", "qid", "idx": [turn index of each line the selector read], "p": [...], "win"}.
Two GPUs: one worker thread per GPU (its own models), each on every 2nd history.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path(os.environ.get("DAMA_TS_OUT", "out_teacher"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
LIMIT_H = float(os.environ.get("DAMA_TS_LIMIT_H", "8.5"))


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def code_root():
    hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
    return Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[2]


def find(set_name, name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{set_name}/{name}", recursive=True), key=len)
    if not hits:
        local = Path(__file__).resolve().parents[2] / "research_notes/Fable_5.2_researcher/experiments"
        hits = sorted(glob.glob(str(local / f"**/{set_name}/{name}"), recursive=True), key=len)
    return hits[0]


def worker(part, n_parts, device):
    root = code_root()
    code = root / "code" if (root / "code").exists() else root
    sys.path.insert(0, str(code))
    import numpy as np
    from dama_model.memory import DamaMemory, unique_turn_ids
    sel = os.environ.get("DAMA_LMEM_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
    base = DamaMemory.load(sel, device=device)
    out = open(OUT / f"teacher_{part}of{n_parts}.jsonl", "a")
    done = set()
    k, nq = 0, 0
    for set_name in ("m6", "m1"):
        hist = {h["hid"]: h for h in map(json.loads, open(find(set_name, "histories.jsonl")))}
        by = {}
        for x in map(json.loads, open(find(set_name, "qa.jsonl"))):
            by.setdefault(x["hid"], []).append(x)
        for hid in sorted(by):
            k += 1
            if k % n_parts != part:
                continue
            if (time.time() - T0) / 3600 > LIMIT_H:
                log(f"worker {part}: time limit at {nq} questions"); out.close(); return
            qs = [x for x in by[hid] if x["qid"] not in done]
            if not qs:
                continue
            m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
            m.add(unique_turn_ids([{f: t[f] for f in ("dia", "session", "date", "date_raw", "speaker", "text") if f in t}
                                   for t in hist[hid]["turns"]]))
            for s in range(0, len(qs), 16):
                part_qs = qs[s:s + 16]
                rows, _ = m._prepare([x["question"] for x in part_qs])
                probs, win = m._score(rows)
                for x, r, pr, w in zip(part_qs, rows, probs, win):
                    read = np.asarray(r["idx"])[r["cap"]]
                    out.write(json.dumps({"set": set_name, "qid": x["qid"], "idx": [int(i) for i in read],
                                          "p": [round(float(v), 4) for v in pr], "win": None if w is None else round(float(w), 4)}) + "\n")
                nq += len(part_qs)
            out.flush()
            if nq and k % 40 < n_parts:
                log(f"worker {part}: {nq} questions")
    out.close()
    log(f"worker {part}: done, {nq} questions")


def main():
    import threading
    import torch
    n = max(1, torch.cuda.device_count())
    log("gpus:", n)
    errs = []

    def run(i):
        try:
            worker(i, n, f"cuda:{i}")
        except Exception:
            import traceback
            errs.append(traceback.format_exc()); log("ERROR worker", i, traceback.format_exc()[-2000:])
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    log("teacher done; errors:", len(errs))


if __name__ == "__main__":
    main()

"""P0 pilot (2026-11-24): does the reader's log-probability of the gold answer track judged correctness?

Gate for method A (reader-attribution distillation, research plan 09): A's labels are the reader's gold-answer
log-probability on ablated packets, prefill only. That is only a useful label if it tracks whether the reader answers
correctly. This pilot re-scores the packets already read in the e2e dev runs (6 arms, 518 questions each; rows and
judge labels saved), so nothing new is generated or judged.

Variants (reader Qwen3.5-9B, thinking off, prompt P4, the exact messages of the e2e read):
  direct  the user turn ends "ANSWER:" instead of "NOTES:"; assistant text = the gold answer.  (A's label)
  notes   the exact P4 messages; assistant text = the reader's own NOTES from that row + "ANSWER: " + gold.  (diagnostic)
Score = mean log-probability per gold-answer token (also the sum). Rules: README.md next to this file.
"""
from __future__ import annotations
import glob
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(globals().get("__file__", "dama_p0.py")).resolve().parent


def _dir(name):
    hits = glob.glob(f"/kaggle/input/**/experiments/{name}", recursive=True)
    return Path(min(hits, key=len)).parent if hits else HERE.parent / Path(name).parent


sys.path.insert(0, str(_dir("v3b_2026-11-01/dama_paper_v3b.py")))
sys.path.insert(0, str(_dir("dama_v5_2026-11-03/dama_v5.py")))
import dama_paper_v3b as B3          # Srv (vllm serve), install_vllm via Bm; imports v2c -> v2b -> v2 -> v0
import dama_v5 as V5                 # registers prompt P4 in Bm.PROMPTS (LoCoMo P4; LongMemEval = P1's)
Bm, v0 = B3.Bm, B3.v0
assert "P4" in Bm.PROMPTS and V5.MODEL == "Qwen/Qwen3.5-9B", (list(Bm.PROMPTS), V5.MODEL)
log, OUT = v0.log, v0.OUT
import numpy as np

MODEL, PORT = "Qwen/Qwen3.5-9B", 8021
FAKE = bool(B3.FAKE)
ARMS = ["ua1500", "ce0_1500", "dense1500", "synth1500", "a0_3000", "ua500"]
NOTES_ARMS = ["ua1500", "ce0_1500"]
LIMIT_H = float(os.environ.get("DAMA_P0_LIMIT_H", 2.5))
T0 = time.time()
R = {"settings": {"model": MODEL, "arms": ARMS, "notes_arms": NOTES_ARMS}, "errors": {}, "notes": []}


def rows_dir():
    local = os.environ.get("DAMA_P0_ROWS")
    if local:
        return Path(local)
    hits = sorted(glob.glob("/kaggle/input/**/lme_dates.json", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError("p0rows not attached")
    return Path(hits[0]).parent


def load():
    d = rows_dir()
    dates = json.load(open(d / "lme_dates.json"))
    rows = {a: [json.loads(l) for l in open(d / f"e2e_{a}.jsonl")] for a in ARMS}
    for a, rs in rows.items():
        for r in rs:
            if r["bench"] == "lme":
                if dates[r["qid"]]["question"] != r["question"]:
                    raise ValueError(f"LME question mismatch {r['qid']}")
                r["date"] = dates[r["qid"]]["date"]
    return rows


def eligible(r):
    """Answerable questions only: LoCoMo 1-4 and LongMemEval without abstention (their gold is a decline)."""
    if r["bench"] == "locomo":
        return int(r["cat"]) != 5
    return not r.get("abs") and not r["qid"].endswith("_abs")


def messages(r, end):
    q = {"bench": r["bench"], "question": r["question"], "date": r.get("date", "")}
    m = Bm.messages(q, r["context"], "P4")
    if end == "ANSWER:":
        assert m[1]["content"].endswith("NOTES:")
        m[1]["content"] = m[1]["content"][: -len("NOTES:")] + "ANSWER:"
    return m


def notes_of(raw):
    raw = raw or ""
    k = raw.rfind("ANSWER:")
    return (raw[:k] if k >= 0 else raw).rstrip() + "\n\n"


RENDER = r'''
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
jobs = json.load(open(sys.argv[2]))
out = []
for j in jobs:
    pre = tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    gen_ids = tok(pre, add_special_tokens=False)["input_ids"]
    a = tok(pre + j["lead"], add_special_tokens=False)["input_ids"]
    full = tok(pre + j["lead"] + j["gold"], add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(a), len(full)) and a[k] == full[k]:
        k += 1
    out.append({"ids": full, "start": k, "gen_prompt_tokens": len(gen_ids)})
json.dump(out, open(sys.argv[3], "w"))
'''


def render(jobs):
    """Token ids of (chat prefix + lead + gold) and where the gold starts, with the reader's own tokenizer
    (vLLM's venv: its transformers knows Qwen3.5)."""
    if FAKE:
        return [{"ids": list(range(len(j["messages"][1]["content"]) // 4 + 8)), "start": len(j["messages"][1]["content"]) // 4,
                 "gen_prompt_tokens": 0} for j in jobs]
    src, dst, script = OUT / "p0_jobs.json", OUT / "p0_ids.json", OUT / "p0_render.py"
    src.write_text(json.dumps(jobs)); script.write_text(RENDER)
    env = {**os.environ, "HF_HOME": str(Bm.HF_HOME)}
    p = subprocess.run([str(Bm.VENV / "bin/python"), str(script), MODEL, str(src), str(dst)], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError("render failed: " + p.stderr[-1500:])
    out = json.loads(dst.read_text())
    src.unlink(); dst.unlink()
    return out


def score_one(ids, start):
    """Log-probabilities of tokens ids[start:] given the prefix (prompt_logprobs, prefill only)."""
    if FAKE:
        return [random.uniform(-3, 0) for _ in ids[start:]]
    body = {"model": "m", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=900).read())
            pl = j["choices"][0].get("prompt_logprobs") or j.get("prompt_logprobs")
            out = []
            for i in range(start, len(ids)):
                e = pl[i] or {}
                v = e.get(str(ids[i])) or e.get(ids[i])
                if v is None:
                    raise KeyError(f"token {i} not in prompt_logprobs")
                out.append(float(v["logprob"] if isinstance(v, dict) else v))
            return out
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(err)


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):                      # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def within(scores, key):
    """Per question, over pairs of arms whose judged label differs: share where the correct arm scores higher."""
    by = {}
    for s in scores:
        if s["y"] is not None:
            by.setdefault(s["qid"], []).append(s)
    hit = n = 0
    for ss in by.values():
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                a, b = ss[i], ss[j]
                if a["y"] == b["y"]:
                    continue
                c, w = (a, b) if a["y"] == 1 else (b, a)
                n += 1
                hit += 1.0 if c[key] > w[key] else (0.5 if c[key] == w[key] else 0.0)
    return (round(hit / n, 3), n) if n else (None, 0)


def label(r):
    """1 if both judges say correct, 0 if both say wrong, None when they split (0.5)."""
    c = r.get("correct_mean")
    return None if c is None or c == 0.5 else int(c > 0.5)


def report(scores):
    out = [f"# P0 pilot: gold-answer log-probability vs judged correctness ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}"
           f"{', FAKE' if FAKE else ''})", "",
           f"Reader {MODEL}, prompt P4, thinking off. Rows: e2e dev runs 1-2 (LoCoMo 1-4 + LongMemEval answerable). "
           "Label: both judges correct (1) / both wrong (0); judge splits left out. Score: mean log-prob per gold token.", "",
           "| variant | group | rows | AUROC (mean/token) | AUROC (sum) | within-question concordance (pairs) |", "|---|---|---|---|---|---|"]
    R["metrics"] = {}
    for var in ("direct", "notes"):
        for g, f in (("pooled", lambda s: True), ("lme", lambda s: s["bench"] == "lme"), ("locomo_1_4", lambda s: s["bench"] == "locomo")):
            ss = [s for s in scores if s["variant"] == var and f(s) and s["y"] is not None]
            if not ss:
                continue
            a1, a2 = auroc([s["mean"] for s in ss], [s["y"] for s in ss]), auroc([s["sum"] for s in ss], [s["y"] for s in ss])
            wc = within(ss, "mean")
            R["metrics"][f"{var}/{g}"] = {"n": len(ss), "auroc_mean": a1, "auroc_sum": a2, "within": wc[0], "pairs": wc[1]}
            out.append(f"| {var} | {g} | {len(ss)} | {a1 if a1 is None else round(a1, 3)} | {a2 if a2 is None else round(a2, 3)} | {wc[0]} ({wc[1]}) |")
    out += ["", "## Mean score per arm (direct, pooled)", "", "| arm | mean log-prob/token | judged accuracy (all rows) |", "|---|---|---|"]
    for a in ARMS:
        ss = [s for s in scores if s["variant"] == "direct" and s["arm"] == a]
        if ss:
            out.append(f"| {a} | {np.mean([s['mean'] for s in ss]):.3f} | {100 * np.mean([s['cm'] for s in ss if s['cm'] is not None]):.1f} |")
    m = R["metrics"].get("direct/pooled", {})
    go = bool(m.get("auroc_mean") and m["auroc_mean"] >= 0.75 and m.get("within") is not None and m["within"] >= 0.65)
    R["decision"] = "GO: method A labels are usable" if go else "NO GO for method A as designed (see README rules)"
    out += ["", f"**Rule P0 (README, written before the run):** {R['decision']}.", "",
            f"- settings: `{json.dumps(R['settings'], default=str)[:2000]}`", f"- notes: {R['notes']}",
            f"- errors: `{json.dumps(R['errors'], default=str)[:2000]}`"]
    text = "\n".join(out) + "\n"
    (OUT / "RESULTS_P0.md").write_text(text)
    (OUT / "results_p0.json").write_text(json.dumps(R, indent=1, default=str))
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


def main():
    log("environment", v0.environment())
    rows = load()
    jobs, meta = [], []
    for var, arms in (("direct", ARMS), ("notes", NOTES_ARMS)):
        for a in arms:
            for r in rows[a]:
                if not eligible(r):
                    continue
                if var == "direct":
                    jobs.append({"messages": messages(r, "ANSWER:"), "lead": "", "gold": str(r["gold"])})
                else:
                    jobs.append({"messages": messages(r, "NOTES:"), "lead": notes_of(r["raw"]) + "ANSWER: ", "gold": str(r["gold"])})
                meta.append({"variant": var, "arm": a, "qid": r["qid"], "bench": r["bench"], "y": label(r), "cm": r.get("correct_mean"),
                             "reader_prompt_tokens": r.get("reader_prompt_tokens")})
    R["settings"]["jobs"] = len(jobs)
    log(f"P0: {len(jobs)} scorings")
    if not Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; return report([])
    ids = render(jobs)
    chk = [(m["reader_prompt_tokens"], x["gen_prompt_tokens"]) for m, x in zip(meta, ids) if m["variant"] == "notes" and m["reader_prompt_tokens"]]
    R["settings"]["notes_prompt_tokens_match"] = f"{sum(a == b for a, b in chk)}/{len(chk)}"   # reconstruction check
    R["settings"]["max_tokens"] = max(len(x["ids"]) for x in ids)
    log("prompt reconstruction (exact token count vs the e2e read):", R["settings"]["notes_prompt_tokens_match"])
    srv = B3.Srv(MODEL, "0,1", PORT, max_len=8192, util=0.80, max_seqs=8,
                 extra=("--max-num-batched-tokens", "1024"))
    scores = []
    if not srv.start():
        R["errors"]["serve"] = "reader did not serve"; return report(scores)
    try:
        order = sorted(range(len(jobs)), key=lambda i: (meta[i]["qid"], meta[i]["variant"]))   # same packet's variants together
        def work(i):
            if (time.time() - T0) / 3600 > LIMIT_H:
                return i, None
            try:
                return i, score_one(ids[i]["ids"], ids[i]["start"])
            except Exception as e:  # noqa: BLE001
                R["errors"].setdefault("score", []).append(repr(e)[:200]) if len(R["errors"].get("score", [])) < 20 else None
                return i, None
        t = time.time()
        with ThreadPoolExecutor(8) as ex:
            for k, (i, lp) in enumerate(ex.map(work, order)):
                if lp:
                    scores.append({**meta[i], "mean": float(np.mean(lp)), "sum": float(np.sum(lp)), "ntok": len(lp)})
                if k % 500 == 0:
                    log(f"scored {k}/{len(order)} ({(time.time() - t) / 60:.1f} min)")
        R["settings"]["score_minutes"] = round((time.time() - t) / 60, 1)
        R["settings"]["scored"] = f"{len(scores)}/{len(jobs)}"
    finally:
        srv.stop()
    with open(OUT / "p0_scores.jsonl", "w") as f:
        for s in scores:
            f.write(json.dumps(s) + "\n")
    report(scores)


if __name__ == "__main__":
    main()

"""DeepSeek as a third judge on the sealed LongMemEval holdout rows (SEALED_RULES.md section 3). Run locally.

    .venv/bin/python experiments/dama_sealed_2026-12-03/sealed_dsjudge.py OUT_DIR [--dry-run] [--limit N]

OUT_DIR holds the kernel's rows `sealed_lme_<split>_<arm>.jsonl`. The arms are ua1500, dense1500 and rrf1500 (846 calls on the
holdout). The prompt is LongMemEval's own yes/no judge prompt: `lme_judge_prompt`, taken verbatim from
../v1_2026-10-24/dama_paper_v1.py by its source text. The answer judged is the row's `answer`, as for the open judges.
Label: "yes" in the reply, with max 6 new tokens, as the open judges.

**Model:** deepseek-flash, thinking off, temperature 0. The key is read from ~/.deepseek_key and never printed.
**Spend:**
- hard cap USD 0.20 (estimate about USD 0.07 off-peak);
- refuses to start in DeepSeek's peak hours (01-04 and 06-10 UTC, Monday-Friday), when prices double;
- append the printed spend to ../DEEPSEEK_SPEND.md after every live run.

**Output** (in OUT_DIR):
- `ds_labels.jsonl` (qid, arm, reply, label, usage);
- `ds_report.json`: H1 (ua − dense) and H2 (ua − rrf) under DeepSeek alone, with 95% paired bootstrap intervals (10,000
  resamples, seed 0), and the agreement of DeepSeek with each open judge.

Already-labelled rows in ds_labels.jsonl are not called again, so an interrupted run resumes without paying twice.
"""
import argparse
import ast
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("ua1500", "dense1500", "rrf1500")
CAP_USD = 0.20
MODEL, URL = "deepseek-flash", "https://api.deepseek.com/chat/completions"


def _load_prompt():
    """lme_judge_prompt from the v1 module's source, without importing the module (it has heavy side effects)."""
    src = (HERE.parent / "v1_2026-10-24" / "dama_paper_v1.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "lme_judge_prompt")
    ns = {}
    exec(compile(ast.Module([fn], []), "lme_judge_prompt", "exec"), ns)
    return ns["lme_judge_prompt"]


lme_judge_prompt = _load_prompt()


def peak(t=None):
    g = time.gmtime(t)
    return g.tm_wday < 5 and (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10)


def cost(u):
    miss = u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0) - u.get("prompt_cache_hit_tokens", 0))
    return (2.0 if peak() else 1.0) * (u.get("prompt_cache_hit_tokens", 0) * 0.003 + miss * 0.15 + u.get("completion_tokens", 0) * 0.60) / 1e6


def post(key, messages):
    import requests
    body = {"model": MODEL, "messages": messages, "max_tokens": 6, "temperature": 0, "thinking": {"type": "disabled"}, "stream": False}
    for attempt in range(4):
        try:
            r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=90)
            if r.status_code == 200:
                j = r.json()
                return (j["choices"][0]["message"].get("content") or ""), j.get("usage", {})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + random.random()); continue
            return None, {"http": r.status_code}
        except Exception:
            time.sleep(2 ** attempt)
    return None, {"http": "retries exhausted"}


def messages(r):
    it = {"question_id": r["qid"], "question_type": r["type"], "question": r["question"], "answer": r["gold"]}
    return [{"role": "user", "content": lme_judge_prompt(it, r["answer"])}]


def boot(d):
    d = np.asarray(d, float)
    bt = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return {"diff": round(100 * d.mean(), 1), "lo": round(100 * np.percentile(bt, 2.5), 1), "hi": round(100 * np.percentile(bt, 97.5), 1), "n": len(d)}


def load_rows(out):
    rows = {}
    for a in ARMS:
        f = sorted(out.glob(f"sealed_lme_*_{a}.jsonl"))
        if len(f) != 1:
            raise FileNotFoundError(f"expected one sealed_lme_*_{a}.jsonl in {out}, found {len(f)}")
        rows[a] = {r["qid"]: r for r in map(json.loads, open(f[0]))}
    return rows


def report(out, rows, lab):
    L = {a: {q: lab[(a, q)] for q in rows[a] if (a, q) in lab} for a in ARMS}
    rep = {"model": MODEL, "labelled": {a: len(L[a]) for a in ARMS}, "accuracy": {a: round(100 * np.mean(list(L[a].values())), 1) for a in ARMS if L[a]}}
    for name, b in (("H1_ua_minus_dense", "dense1500"), ("H2_ua_minus_rrf", "rrf1500")):
        q = sorted(set(L["ua1500"]) & set(L[b]))
        if q:
            rep[name] = boot([float(L["ua1500"][x]) - float(L[b][x]) for x in q])
    for jk in ("qwen_label", "llama_label"):
        pairs = [(lab[(a, q)], bool(rows[a][q][jk])) for a in ARMS for q in rows[a] if (a, q) in lab and rows[a][q].get(jk) is not None]
        if pairs:
            rep[f"agreement_with_{jk.split('_')[0]}"] = round(100 * np.mean([x == y for x, y in pairs]), 1)
    (out / "ds_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); rows = load_rows(out)
    lf = out / "ds_labels.jsonl"
    done = [json.loads(l) for l in open(lf)] if lf.exists() else []
    lab = {(d["arm"], d["qid"]): d["label"] for d in done if d.get("label") is not None}
    todo = [(arm, r) for arm in ARMS for r in rows[arm].values() if (arm, r["qid"]) not in lab]
    if a.limit:
        todo = todo[:a.limit]
    chars = sum(len(messages(r)[0]["content"]) for _, r in todo)
    est = (chars / 3.5 * 0.15 + len(todo) * 2 * 0.60) / 1e6
    print(f"rows to judge: {len(todo)} (already labelled {len(lab)}); about {chars / 3.5 / 1e3:.0f}K prompt tokens, about USD {est:.4f} off-peak")
    if a.dry_run or not todo:
        if todo:
            print("--- first prompt ---\n" + messages(todo[0][1])[0]["content"][:1500])
        print(json.dumps(report(out, rows, lab), indent=1)); return
    if peak():
        raise SystemExit("DeepSeek peak hours (01-04 and 06-10 UTC, Monday-Friday): prices double. Not run.")
    if est > CAP_USD:
        raise SystemExit(f"estimate USD {est:.4f} is over the cap {CAP_USD}")
    key = (Path.home() / ".deepseek_key").read_text().strip()
    spent, failed = 0.0, 0
    with ThreadPoolExecutor(8) as ex, open(lf, "a") as f:
        for s in range(0, len(todo), 40):
            if spent >= CAP_USD:
                print(f"cap reached: {len(todo) - s} rows not judged"); break
            chunk = todo[s:s + 40]
            for (arm, r), (o, u) in zip(chunk, ex.map(lambda x: post(key, messages(x[1])), chunk)):
                label = None if o is None else ("yes" in o.lower())
                failed += o is None
                spent += cost(u) if o is not None else 0.0
                if label is not None:
                    lab[(arm, r["qid"])] = label
                f.write(json.dumps({"arm": arm, "qid": r["qid"], "reply": o, "label": label, "usage": u}) + "\n"); f.flush()
            print(f"{min(s + 40, len(todo))}/{len(todo)} judged, USD {spent:.4f}, failed {failed}", flush=True)
    print(f"=====SPENT USD {spent:.5f} ({time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC); add it to experiments/DEEPSEEK_SPEND.md=====")
    print(json.dumps(report(out, rows, lab), indent=1))


if __name__ == "__main__":
    main()

"""DeepSeek as a stronger judge on the 162 hand-label items (2026-11-24): judge calibration (research plan 09, step 3).

CPU-only Kaggle notebook (no GPU). It reads the DEEPSEEK_API_KEY secret, so it must be started from the website
(Save Version -> Save & Run All); versions pushed by the CLI cannot read secrets.
Local run (no Kaggle): the key in ~/.deepseek_key, then DS_JOBS=<ds_jobs.json> DS_OUT=<dir> python dama_dsjudge.py.

Input (dataset `dama-dsjudge-jobs`): ds_jobs.json, the exact judge messages built offline from the saved rows:
BEAM's rubric prompt (dmbm.beam.judge_messages) per rubric item, LongMemEval's own yes/no prompts
(v1.lme_judge_prompt), LoCoMo's round 1-3 judge and decline prompts (v0). Model deepseek-flash, thinking off,
temperature 0. Output: ds_out.jsonl (raw reply and usage per item) and ds_summary.json. Labels are parsed locally with
the same parsers as the open judges and compared with the hand labels (Cohen's kappa).

Spend: hard cap USD 0.10 (estimate about USD 0.04 off-peak). It refuses to run in DeepSeek's peak hours (01-04 and
06-10 UTC, Monday-Friday), when prices double.
"""
import glob
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CAP_USD = 0.10
MODEL, URL = "deepseek-flash", "https://api.deepseek.com/chat/completions"
OUT = Path(os.environ.get("DS_OUT", "/kaggle/working"))
JOBS = os.environ.get("DS_JOBS")  # local run: path to ds_jobs.json


def secret():
    """Kaggle secret on Kaggle; for a local run, the file ~/.deepseek_key (written by the user, never printed)."""
    f = Path.home() / ".deepseek_key"
    if not Path("/kaggle").exists() and f.exists():
        return f.read_text().strip() or None, ""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("DEEPSEEK_API_KEY"), ""
    except Exception as e:  # the message never contains the key
        return None, f"{type(e).__name__}: {str(e)[:200]}"


KEY, KEY_ERR = secret()


def peak(t=None):
    g = time.gmtime(t)
    return g.tm_wday < 5 and (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10)


def cost(u):
    miss = u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0) - u.get("prompt_cache_hit_tokens", 0))
    return (2.0 if peak() else 1.0) * (u.get("prompt_cache_hit_tokens", 0) * 0.003 + miss * 0.15 + u.get("completion_tokens", 0) * 0.60) / 1e6


def post(messages, max_tokens):
    import requests
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "thinking": {"type": "disabled"}, "stream": False}
    for attempt in range(4):
        try:
            r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {KEY}"}, timeout=90)
            if r.status_code == 200:
                j = r.json()
                return (j["choices"][0]["message"].get("content") or ""), j.get("usage", {})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + random.random()); continue
            return None, {"http": r.status_code}
        except Exception:
            time.sleep(2 ** attempt)
    return None, {"http": "retries exhausted"}


def main():
    summary = {"model": MODEL, "cap_usd": CAP_USD, "spent_usd": 0.0, "calls": 0, "failed": 0, "skipped_cap": 0,
               "started_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    if not KEY:
        summary["error"] = f"no DEEPSEEK_API_KEY secret ({KEY_ERR or 'empty'}); start this version from the website"
    elif peak():
        summary["error"] = "DeepSeek peak hours (prices double): not run; start again outside 01-04 and 06-10 UTC on weekdays"
    else:
        jobs = json.load(open(JOBS or sorted(glob.glob("/kaggle/input/**/ds_jobs.json", recursive=True), key=len)[0]))
        todo = [j for j in jobs if j["messages"]]
        rows = []
        with ThreadPoolExecutor(8) as ex:
            for s in range(0, len(todo), 40):
                if summary["spent_usd"] >= CAP_USD:
                    summary["skipped_cap"] += len(todo) - s; break
                chunk = todo[s:s + 40]
                for j, (o, u) in zip(chunk, ex.map(lambda j: post(j["messages"], j["max_tokens"]), chunk)):
                    if o is None:
                        summary["failed"] += 1
                    else:
                        summary["calls"] += 1; summary["spent_usd"] += cost(u)
                    rows.append({"n": j["n"], "id": j["id"], "kind": j["kind"], "out": o, "usage": u})
                print(f"{len(rows)}/{len(todo)} judged, USD {summary['spent_usd']:.4f}", flush=True)
        with open(OUT / "ds_out.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["spent_usd"] = round(summary["spent_usd"], 4)
    (OUT / "ds_summary.json").write_text(json.dumps(summary, indent=1))
    print("=====SUMMARY=====\n" + json.dumps(summary, indent=1), flush=True)


main()

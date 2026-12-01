"""README rules 2-4 on the kernel's rows. Usage: python lmem_eval.py OUT_DIR [E2E_METHODS_DIR]
OUT_DIR holds lmem_{arm}.jsonl and lmem_info.jsonl; E2E_METHODS_DIR holds run 3's e2e_{arm}.jsonl (the S rows)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("ua1500", "rrf1500", "rag1500")


def rows(p):
    return {r["qid"]: r for r in map(json.loads, open(p))} if Path(p).exists() else {}


def boot(d, n=10000):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return {"n": len(d), "pts": round(100 * d.mean(), 1), "ci95": [round(100 * np.percentile(b, 2.5), 1), round(100 * np.percentile(b, 97.5), 1)]}


def main(out, e2e=None):
    out, e2e = Path(out), Path(e2e or HERE.parent / "dama_e2e_2026-11-22/out_anon3/paper/methods")
    M = {a: {q: r for q, r in rows(out / f"lmem_{a}.jsonl").items() if r.get("correct_mean") is not None} for a in ARMS}
    S = {a: {q: r for q, r in rows(e2e / f"e2e_{a}.jsonl").items() if r["bench"] == "lme" and r.get("correct_mean") is not None} for a in ARMS}
    res = {"accuracy": {}, "drop_m_minus_s": {}, "on_m": {}, "drop_difference": {}, "evidence_all": {}, "by_type": {}, "abs": {}}
    for a in ARMS:
        q = sorted(set(M[a]) & set(S[a]))
        if not q:
            res["accuracy"][a] = "missing"; continue
        res["accuracy"][a] = {"m": round(100 * np.mean([M[a][x]["correct_mean"] for x in q]), 1), "s": round(100 * np.mean([S[a][x]["correct_mean"] for x in q]), 1), "n": len(q)}
        res["drop_m_minus_s"][a] = boot([M[a][x]["correct_mean"] - S[a][x]["correct_mean"] for x in q])
        ev = lambda D: [D[x]["evidence_all"] for x in q if D[x].get("evidence_all") is not None]
        res["evidence_all"][a] = {"m": round(100 * np.mean(ev(M[a])), 1), "s": round(100 * np.mean(ev(S[a])), 1)}
        by = defaultdict(list)
        for x in q:
            by[M[a][x]["type"]].append((M[a][x]["correct_mean"], S[a][x]["correct_mean"]))
        res["by_type"][a] = {t: {"n": len(v), "m": round(100 * np.mean([m for m, _ in v]), 1), "s": round(100 * np.mean([s for _, s in v]), 1)} for t, v in sorted(by.items())}
        ab = [x for x in q if M[a][x]["abs"]]
        res["abs"][a] = {"n": len(ab), "m": round(100 * np.mean([M[a][x]["correct_mean"] for x in ab]), 1) if ab else None,
                         "s": round(100 * np.mean([S[a][x]["correct_mean"] for x in ab]), 1) if ab else None}
    for b in ("rag1500", "rrf1500"):
        q = sorted(set(M["ua1500"]) & set(M[b]))
        if q:
            res["on_m"][f"ua1500 - {b}"] = boot([M["ua1500"][x]["correct_mean"] - M[b][x]["correct_mean"] for x in q])
        q = sorted(set(M["ua1500"]) & set(M[b]) & set(S["ua1500"]) & set(S[b]))
        if q:
            res["drop_difference"][f"ua1500 drop - {b} drop"] = boot([(M["ua1500"][x]["correct_mean"] - S["ua1500"][x]["correct_mean"]) -
                                                                       (M[b][x]["correct_mean"] - S[b][x]["correct_mean"]) for x in q])
    d = res["drop_m_minus_s"].get("ua1500")
    if d:
        res["rule_2"] = ("DAMA holds under 10x distractor history" if d["pts"] >= -3 else "DAMA does not hold (drop beyond -3 points)") + \
                        ("" if d["ci95"][0] >= -8 else "; not shown at 95% (CI lower bound below -8)")
    res["rule_3"] = {k: ("better on M" if v["ci95"][0] > 0 else "not shown better on M") for k, v in res["on_m"].items()}
    info = [json.loads(l) for l in open(out / "lmem_info.jsonl")] if (out / "lmem_info.jsonl").exists() else []
    if info:
        f = lambda k, p: round(float(np.percentile([i[k] for i in info], p)), 1)
        res["history"] = {"lines_median": f("lines", 50), "tokens_median": f("history_tokens", 50), "tokens_max": f("history_tokens", 100),
                          "index_s_median": round(f("index_ms", 50) / 1000, 1), "index_s_p90": round(f("index_ms", 90) / 1000, 1),
                          "per_question_ms_median": f("per_question_ms", 50), "per_question_ms_p90": f("per_question_ms", 90)}
    (out / "lmem_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

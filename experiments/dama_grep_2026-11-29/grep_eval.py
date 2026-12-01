"""README rules 1-3 on the kernel's rows. Usage: python grep_eval.py OUT_DIR [E2E_UA_ROWS]
OUT_DIR holds grep_agent.jsonl and results_grep.json; E2E_UA_ROWS is run 3's e2e_ua1500.jsonl (DAMA, same questions)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def boot(d, n=10000):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return {"n": len(d), "pts": round(100 * d.mean(), 1), "ci95": [round(100 * np.percentile(b, 2.5), 1), round(100 * np.percentile(b, 97.5), 1)]}


def verdict(x):
    return "DAMA beats the reader searching for itself" if x["ci95"][0] > 0 else ("worse" if x["ci95"][1] < 0 else "matches")


def main(out, ua=None):
    out = Path(out)
    G = {r["qid"]: r for r in map(json.loads, open(out / "grep_agent.jsonl")) if r.get("correct_mean") is not None}
    U = {r["qid"]: r for r in map(json.loads, open(ua or HERE.parent / "dama_e2e_2026-11-22/out_anon3/paper/methods/e2e_ua1500.jsonl"))
         if r.get("correct_mean") is not None}
    groups = {"lme": lambda r: r["bench"] == "lme", "locomo_1_4": lambda r: r["bench"] == "locomo" and r["cat"] != 5,
              "locomo_adv": lambda r: r["bench"] == "locomo" and r["cat"] == 5, "lme_abs": lambda r: r["bench"] == "lme" and r.get("abs")}
    res = {"accuracy": {}, "ua_minus_grep": {}, "rule_1": {}, "cost": {}, "agent": {}, "lme_by_type": {}}
    for g, f in groups.items():
        q = sorted(x for x in set(G) & set(U) if f(U[x]))
        if not q:
            continue
        res["accuracy"][g] = {"n": len(q), "dama_ua1500": round(100 * np.mean([U[x]["correct_mean"] for x in q]), 1),
                              "grep_agent": round(100 * np.mean([G[x]["correct_mean"] for x in q]), 1)}
        res["ua_minus_grep"][g] = boot([U[x]["correct_mean"] - G[x]["correct_mean"] for x in q])
        if g in ("lme", "locomo_1_4"):
            res["rule_1"][g] = verdict(res["ua_minus_grep"][g])
    for b in ("lme", "locomo"):
        rg = [r for r in G.values() if r["bench"] == b]
        ru = [U[q] for q in G if q in U and U[q]["bench"] == b]
        if not rg:
            continue
        res["cost"][b] = {"grep_prompt_tokens_total_median": int(np.median([r["prompt_tokens_total"] for r in rg])),
                          "grep_prompt_tokens_total_mean": int(np.mean([r["prompt_tokens_total"] for r in rg])),
                          "grep_prompt_tokens_peak_median": int(np.median([r["prompt_tokens_peak"] for r in rg])),
                          "grep_steps_mean": round(float(np.mean([r["steps"] for r in rg])), 2),
                          "dama_reader_prompt_tokens_mean": int(np.mean([r["reader_prompt_tokens"] for r in ru])) if ru else None}
        res["agent"][b] = {"forced": dict(Counter(r["forced"] or "none" for r in rg)),
                           "searches_mean": round(float(np.mean([r["searches"] for r in rg])), 2), "reads_mean": round(float(np.mean([r["reads"] for r in rg])), 2),
                           "evidence_ever_seen_all": round(100 * float(np.mean([r["evidence_seen_all"] for r in rg if r["evidence_seen_all"] is not None])), 1),
                           "dama_evidence_all_in_packet": round(100 * float(np.mean([U[r["qid"]]["evidence_all"] for r in rg if r["qid"] in U and U[r["qid"]].get("evidence_all") is not None])), 1),
                           "unparsed": sum(not r["parsed"] for r in rg)}
    by = defaultdict(list)
    for q, r in G.items():
        if r["bench"] == "lme" and q in U:
            by[r["type"]].append((U[q]["correct_mean"], r["correct_mean"]))
    res["lme_by_type"] = {t: {"n": len(v), "dama": round(100 * np.mean([a for a, _ in v]), 1), "grep": round(100 * np.mean([b for _, b in v]), 1)} for t, v in sorted(by.items())}
    rj = out / "results_grep.json"
    if rj.exists():
        res["wall"] = json.load(open(rj)).get("settings", {}).get("bench")
    (out / "grep_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

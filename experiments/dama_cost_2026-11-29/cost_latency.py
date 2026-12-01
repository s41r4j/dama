"""Cost and latency against history length on the 518 dev questions of run rel3 (README rules 1-3). CPU only.

Usage: python cost_latency.py LOCOMO_JSON LME_S_JSON [REL3_ROWS]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parent / "code"))
sys.path.insert(0, str(EXP / "v2_2026-10-28"))
import v2lib as L                                   # noqa: E402  the loaders every run used
from dama_model.memory import ntok, render          # noqa: E402  the shipped line format and token count


def hist_tokens(turns):
    return sum(ntok(render(t)) + 1 for t in turns), len(turns)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def q(v, p):
    return float(np.percentile(v, p))


def main(loc_path, lme_path, rows_path=None):
    rows = [json.loads(l) for l in open(rows_path or EXP / "dama_release_2026-11-27/out_rel3/release_rows.jsonl")]
    want = {r["qid"] for r in rows}
    convs, lq = L.load_locomo(loc_path)
    hist = {}
    for x in lq:
        if x["qid"] in want:
            hist[x["qid"]] = ("locomo:" + str(x["ci"]),) + hist_tokens(convs[x["ci"]]["turns"])
    for it in L.load_lme(lme_path, want=("dev",)):
        if it["qid"] in want:
            hist[it["qid"]] = ("lme:" + it["qid"],) + hist_tokens(it["turns"])
    missing = sorted(want - set(hist))
    assert not missing, f"no history for {missing[:5]}"

    out = {"n": len(rows), "tokens": {}, "latency": {}, "index": {}}
    for b in ("locomo", "lme"):
        rb = [r for r in rows if r["bench"] == b]
        ht = np.array([hist[r["qid"]][1] for r in rb]); pt = np.array([r["tokens"] for r in rb])
        out["tokens"][b] = {"questions": len(rb), "histories": len({hist[r["qid"]][0] for r in rb}),
                            "history_tokens": {"median": int(np.median(ht)), "min": int(ht.min()), "max": int(ht.max())},
                            "packet_tokens": {"median": int(np.median(pt)), "min": int(pt.min()), "max": int(pt.max())},
                            "packet_share": {"median": round(float(np.median(pt / ht)), 4), "min": round(float((pt / ht).min()), 4),
                                             "max": round(float((pt / ht).max()), 4)},
                            "fits_reader_window_40960": int((ht <= 40960).sum())}

    ht = np.array([hist[r["qid"]][1] for r in rows])
    per_q = np.array([r["total_ms"] - r["ms"]["index"] for r in rows])
    t1, t2 = np.percentile(ht, [100 / 3, 200 / 3])
    terc = {}
    for name, m in (("short", ht <= t1), ("middle", (ht > t1) & (ht <= t2)), ("long", ht > t2)):
        terc[name] = {"n": int(m.sum()), "history_tokens": [int(ht[m].min()), int(ht[m].max())],
                      "median_ms": round(q(per_q[m], 50), 1), "p90_ms": round(q(per_q[m], 90), 1)}
    ratio = terc["long"]["median_ms"] / terc["short"]["median_ms"]
    claim = ratio <= 1.2 and terc["long"]["p90_ms"] < 1000
    out["latency"] = {"spearman_rho_history_tokens_vs_ms": round(spearman(ht, per_q), 3), "terciles": terc,
                      "long_over_short_median": round(ratio, 3),
                      "rule_2": f"per-question time does not grow with history length ({int(ht.min())}-{int(ht.max())} history tokens)" if claim
                      else "per-question time grows with history length; see terciles"}

    idx = [(hist[r["qid"]][2], hist[r["qid"]][1], r["ms"]["index"]) for r in rows if r["ms"]["index"]]
    lines, toks, ims = (np.array(v) for v in zip(*idx))
    out["index"] = {"histories": len(idx), "spearman_rho_lines_vs_ms": round(spearman(lines, ims), 3),
                    "ms_per_1000_lines_median": round(float(np.median(ims / lines * 1000)), 1),
                    "lines": {"median": int(np.median(lines)), "min": int(lines.min()), "max": int(lines.max())},
                    "ms": {"median": round(q(ims, 50), 1), "p90": round(q(ims, 90), 1), "max": round(float(ims.max()), 1)}}
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/cost_latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

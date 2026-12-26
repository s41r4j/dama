"""Analyze private Kaggle CPU Step 1 (provenance) and Step 2 (exchange) results and count uncached reader inputs."""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAST = HERE.parent / "dama_fast_2026-12-13"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(FAST / "k_stage2_gpu"))


def _bootstrap_ci(pairs_by_hid: dict[str, list[float]], n_resamples: int = 10000, seed: int = 0) -> tuple[float, list[float]]:
    hids = sorted(pairs_by_hid)
    if not hids:
        return 0.0, [0.0, 0.0]
    clusters = [(sum(pairs_by_hid[h]), len(pairs_by_hid[h])) for h in hids]
    tot_sum = sum(s for s, _ in clusters)
    tot_n = sum(n for _, n in clusters)
    mean_pp = 100.0 * tot_sum / max(1, tot_n)
    rng = np.random.default_rng(seed)
    sums = np.array([s for s, _ in clusters], dtype=np.float64)
    cnts = np.array([n for _, n in clusters], dtype=np.float64)
    idx = rng.integers(0, len(clusters), size=(n_resamples, len(clusters)))
    boots = 100.0 * sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(mean_pp, 3), [round(float(lo), 3), round(float(hi), 3)]


def load_all_cached_judgments():
    """Load every verified dev judgment by (bench, qid, question, date, packet, rules) fingerprint."""
    from compact_report import judgment_cache
    from matched_reader import fingerprint

    _, key_fn, scores, _, _, _ = judgment_cache()
    # Also load reserve, factorial, and v2 BEAM reader caches if present
    for extra_dir, prefixes in [
        (FAST / "out_reserve_reader_23", ["reserve_lme_complete.json", "reserve_beam_complete.json", "reserve_locomo_complete.json"]),
        (FAST / "out_factorial_reader_24", ["factorial_lme_complete.json", "factorial_beam_complete.json", "factorial_locomo_complete.json"]),
        (HERE / "out_step3_reader", ["v2step3_lme_complete.json", "v2step3_beam_complete.json", "v2step3_locomo_complete.json"]),
    ]:
        if not extra_dir.exists():
            continue
        for fname in prefixes:
            p = extra_dir / fname
            if not p.exists():
                continue
            bench = fname.split("_")[1]
            for r in json.loads(p.read_text()):
                h = fingerprint(bench, r)
                assert scores.setdefault(h, r["score"]) == r["score"]
    return key_fn, scores


def _lme_types():
    rows = json.loads((FAST / "out_kaggle_stage2/deadline_lme_complete.json").read_text())
    return {r["qid"]: r["type"] for r in rows}


def analyze_cpu(gz_path: Path, pairs: list[tuple[str, str]]):
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    rows = data["rows"]
    print(f"\n================ {data['mode'].upper()} ({gz_path.name}) ================")
    if "lme_unrestricted_summary" in data:
        print("LME unrestricted:", data["lme_unrestricted_summary"])

    summary = data["summary"]
    print("\n--- Latency / Fallback / Coverage Summary ---")
    for arm, groups in summary.items():
        print(f"ARM: {arm}")
        for g in ("all", "lme", "locomo", "beam", "beam100K", "beam500K"):
            if g not in groups:
                continue
            s = groups[g]
            fb_pct = 100.0 * s["fallbacks"] / max(1, s["n"])
            print(
                f"  {g:9s} n={s['n']:4d} p50={s['p50_ms']:5.1f} p95={s['p95_ms']:5.1f} "
                f"pool95={s['pool_p95_ms']:4.1f} pack95={s['pack_p95_ms']:4.1f} "
                f"fb={s['fallbacks']:3d}({fb_pct:4.1f}%) late={s['late']:3d} "
                f"ovB={s['over_budget']} ovR={s['over_rendered']} cov={s['complete']}/{s['annotated']}"
            )

    by_key = {(r["bench"], r["qid"], r["arm"]): r for r in rows}
    lme_types = _lme_types()
    key_fn, cached_scores = load_all_cached_judgments()

    for base_arm, cand_arm in pairs:
        print(f"\n--- Paired Coverage Delta: {cand_arm} minus {base_arm} ---")
        for bench in ("lme", "locomo", "beam"):
            qids = sorted({r["qid"] for r in rows if r["bench"] == bench})
            by_hid = defaultdict(list)
            gained = lost = changed = ann = 0
            lme_cat_delta = defaultdict(lambda: [0, 0, 0])  # base, cand, tot
            for qid in qids:
                r0 = by_key[bench, qid, base_arm]
                r1 = by_key[bench, qid, cand_arm]
                if r0["sha"] != r1["sha"] or r0["rules"] != r1["rules"]:
                    changed += 1
                if r0["evidence_all"] is None:
                    continue
                ann += 1
                c0, c1 = int(r0["evidence_all"]), int(r1["evidence_all"])
                if c1 > c0:
                    gained += 1
                elif c0 > c1:
                    lost += 1
                hid = r0["hid"].removesuffix("_abs")
                by_hid[hid].append(float(c1 - c0))
                if bench == "lme":
                    t = lme_types[qid]
                    lme_cat_delta[t][0] += c0
                    lme_cat_delta[t][1] += c1
                    lme_cat_delta[t][2] += 1
            mean_pp, ci = _bootstrap_ci(by_hid)
            print(f"  {bench:7s}: net={gained-lost:+3d} (+{gained}/-{lost}) of {ann} | {mean_pp:+.2f} pp 95% CI {ci} | changed={changed}/{len(qids)}")
            if bench == "lme":
                for t, (c0, c1, tot) in sorted(lme_cat_delta.items()):
                    print(f"    {t:28s}: {c0:2d} -> {c1:2d} / {tot:2d} ({c1-c0:+d})")

    # Count unique uncached reader inputs per arm
    print("\n--- Uncached Reader Prompts Needed (vs full local judgment cache) ---")
    for arm in sorted(summary):
        miss_by_b = Counter()
        for r in rows:
            if r["arm"] != arm:
                continue
            h = key_fn(r["bench"], r)
            if h not in cached_scores:
                miss_by_b[r["bench"]] += 1
        print(f"  {arm:12s}: total={sum(miss_by_b.values()):4d} {dict(miss_by_b)}")


def analyze_beam_diag(diag_path: Path):
    if not diag_path.exists():
        return
    data = json.loads(diag_path.read_text())
    s = data["summary"]
    print("\n================ BEAM OFFLINE RECALL DIAGNOSTIC (530 Q, 474 ANN) ================")
    for dname in ("base", "exch", "exch_reply", "adaptive_ceil"):
        t = s[dname]["total"]
        eo = s[dname]["by_cat"]["event_ordering"]
        su = s[dname]["by_cat"]["summarization"]
        ins = s[dname]["by_cat"]["instruction_following"]
        ms = s[dname]["by_cat"]["multi_session_reasoning"]
        pf = s[dname]["by_cat"]["preference_following"]
        print(
            f"  {dname:14s}: avg_pool={t['pool_sum']/t['n']:5.1f} | "
            f"cand_full={t['cand_full']:3d}/474 pkt_full={t['pkt_full']:3d}/474 | "
            f"EO={eo['cand_hits']:3d}/{eo['gold_tot']} (pkt {eo['pkt_hits']:2d}) | "
            f"SUM={su['cand_hits']:3d}/{su['gold_tot']} (pkt {su['pkt_hits']:3d}) | "
            f"INS={ins['cand_hits']:2d}/{ins['gold_tot']} | "
            f"MSR={ms['cand_hits']:3d}/{ms['gold_tot']} | "
            f"PF={pf['cand_hits']:2d}/{pf['gold_tot']}"
        )
    print("\n--- BEAM Cheapest Cited Chunks <= 1,500 Tokens Feasibility ---")
    for cat, c in sorted(s["base"]["by_cat"].items()):
        if c.get("ann", 0) == 0:
            continue
        print(f"  {cat:28s}: fit_1500={c.get('fit_1500', 0):2d}/{c['ann']:2d}")


if __name__ == "__main__":
    p1 = HERE / "out_provenance_cpu/provenance_cpu.json.gz"
    if p1.exists():
        analyze_cpu(p1, [("base", "prov"), ("adaptive", "adapt_prov")])
    p2 = HERE / "out_exchange_cpu/exchange_cpu.json.gz"
    if p2.exists():
        analyze_cpu(p2, [("base", "exch"), ("base", "exch_reply"), ("base", "exch_prov")])
    analyze_beam_diag(HERE / "out_exchange_cpu/beam_recall_diag.json")

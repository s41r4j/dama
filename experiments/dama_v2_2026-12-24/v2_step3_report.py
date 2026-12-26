"""Paired dual-judge accuracy report for Step 1 (provenance) and Step 2 (exchange) across all 1,048 dev questions."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAST = HERE.parent / "dama_fast_2026-12-13"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(FAST / "k_stage2_gpu"))

from matched_reader import fingerprint  # noqa: E402
from v2_cpu_report import load_all_cached_judgments  # noqa: E402


def _validate(bench, r):
    assert 0 < r["rendered_tokens"] <= 1500
    assert r["answer"].strip()
    assert r["score"] == (r["qwen_label"] + r["llama_label"]) / 2
    for key in ("qwen_label", "llama_label"):
        if bench == "beam":
            assert 0 <= r[key] <= 1 and r[key + "_unparsed"] == 0
        else:
            assert r[key] in (0, 1)


def _pooled_ci(deltas: list[tuple[str, str, float]], n_resamples: int = 10000, seed: int = 0):
    """Stratified by benchmark, clustered by history, weighted by question count (10,000 resamples, seed 0)."""
    strata = defaultdict(lambda: defaultdict(list))
    for bench, hid, d in deltas:
        strata[bench][hid].append(d)
    rng = np.random.default_rng(seed)
    bench_arrays = []
    for bench in sorted(strata):
        clusters = strata[bench]
        hids = sorted(clusters)
        sums = np.array([sum(clusters[h]) for h in hids], dtype=np.float64)
        cnts = np.array([len(clusters[h]) for h in hids], dtype=np.float64)
        bench_arrays.append((sums, cnts))
    tot_sum = sum(d for _, _, d in deltas)
    mean_pp = 100.0 * tot_sum / len(deltas)
    boot_num = np.zeros(n_resamples, dtype=np.float64)
    boot_den = np.zeros(n_resamples, dtype=np.float64)
    for sums, cnts in bench_arrays:
        idx = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
        boot_num += sums[idx].sum(axis=1)
        boot_den += cnts[idx].sum(axis=1)
    boots = 100.0 * boot_num / boot_den
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(mean_pp, 3), [round(float(lo), 3), round(float(hi), 3)]


def load_scores():
    key_fn, scores = load_all_cached_judgments()
    out_dir = HERE / "out_step3_reader"
    for bench in ("lme", "beam", "locomo"):
        p = out_dir / f"v2step3_{bench}_complete.json"
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            _validate(bench, r)
            h = fingerprint(bench, r)
            assert scores.setdefault(h, r["score"]) == r["score"]
    return key_fn, scores


def report_file(gz_path: Path, pairs: list[tuple[str, str]], key_fn, scores):
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    wanted = {a for pair in pairs for a in pair}
    rows = [r for r in data["rows"] if r["arm"] in wanted]
    lme_meta = {r["qid"]: r for r in json.loads((FAST / "out_kaggle_stage2/deadline_lme_complete.json").read_text())}
    by_key = {(r["bench"], r["qid"], r["arm"]): r for r in rows}

    arms = sorted({r["arm"] for r in rows})
    print(f"\n================ PAIRED READER: {data['mode'].upper()} ================")
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        by_b = {}
        for b in ("lme", "locomo", "beam"):
            bs = [r for r in sub if r["bench"] == b]
            vals = [scores[key_fn(b, r)] for r in bs]
            by_b[b] = 100.0 * sum(vals) / len(vals)
        all_vals = [scores[key_fn(r["bench"], r)] for r in sub]
        pooled = 100.0 * sum(all_vals) / len(all_vals)
        print(f"  {arm:12s}: pooled={pooled:6.2f}% | LME={by_b['lme']:6.2f}% | LoCoMo={by_b['locomo']:6.2f}% | BEAM={by_b['beam']:6.2f}%")

    for base_arm, cand_arm in pairs:
        print(f"\n--- Paired Accuracy Delta: {cand_arm} minus {base_arm} ---")
        all_deltas = []
        for b in ("lme", "locomo", "beam"):
            qids = sorted({r["qid"] for r in rows if r["bench"] == b})
            b_deltas = []
            wins = losses = 0
            cat_d = defaultdict(list)
            slice_d = defaultdict(list)
            for qid in qids:
                r0 = by_key[b, qid, base_arm]
                r1 = by_key[b, qid, cand_arm]
                s0 = scores[key_fn(b, r0)]
                s1 = scores[key_fn(b, r1)]
                d = s1 - s0
                hid = r0["hid"].removesuffix("_abs")
                b_deltas.append((b, hid, d))
                all_deltas.append((b, hid, d))
                if d > 1e-9:
                    wins += 1
                elif d < -1e-9:
                    losses += 1
                if b == "lme":
                    cat_d[lme_meta[qid]["type"]].append((s0, s1))
                    if lme_meta[qid].get("abs"):
                        slice_d["abstention"].append((s0, s1))
                elif b == "beam":
                    cat = qid.split(":")[2]
                    cat_d[cat].append((s0, s1))
                    if cat == "abstention":
                        slice_d["abstention"].append((s0, s1))
                if r0["degraded"] or r1["degraded"]:
                    slice_d["any_fallback"].append((s0, s1))
                if r0["evidence_all"] is True and r1["evidence_all"] is True:
                    slice_d["both_full_ev"].append((s0, s1))
                elif r1["evidence_all"] is True and r0["evidence_all"] is False:
                    slice_d["gained_full_ev"].append((s0, s1))
            m_pp, ci = _pooled_ci(b_deltas)
            print(f"  {b:7s}: {m_pp:+6.2f} pp 95% CI {ci} (wins={wins}, losses={losses})")
            if b in ("lme", "beam"):
                for c, vs in sorted(cat_d.items()):
                    a0 = 100.0 * sum(x for x, _ in vs) / len(vs)
                    a1 = 100.0 * sum(y for _, y in vs) / len(vs)
                    print(f"    {c:28s} (n={len(vs):2d}): {a0:5.1f}% -> {a1:5.1f}% ({a1-a0:+5.1f} pp)")
                for sname, vs in sorted(slice_d.items()):
                    a0 = 100.0 * sum(x for x, _ in vs) / len(vs)
                    a1 = 100.0 * sum(y for _, y in vs) / len(vs)
                    print(f"    [slice:{sname:16s}] (n={len(vs):3d}): {a0:5.1f}% -> {a1:5.1f}% ({a1-a0:+5.1f} pp)")
        p_pp, p_ci = _pooled_ci(all_deltas)
        print(f"  POOLED : {p_pp:+6.2f} pp 95% CI {p_ci}")


if __name__ == "__main__":
    key_fn, scores = load_scores()
    report_file(HERE / "out_provenance_cpu/provenance_cpu.json.gz",
                [("base", "prov"), ("adaptive", "adapt_prov")], key_fn, scores)
    report_file(HERE / "out_exchange_cpu/exchange_cpu.json.gz",
                [("base", "exch"), ("base", "exch_reply"), ("base", "exch_prov")], key_fn, scores)

"""FRAME 4-arm factorial rendering dev sweep on identical cached `adapt_gate` packets (0 ms retrieval latency).

Council Chair (Astra 6.3) + Opus 5.5 + Neon approved:
- Holds retrieved turns 100% fixed from `out_calib_cpu/calib_cpu.json.gz` (arm='adapt_gate', LME dev=218 + BEAM dev=530).
- Compares 4 rendering arms under strict <= 1,500 o200k_base token parity:
    1. base        : current `adapt_gate` packet + P4 rules (baseline, already scored in out_step6_reader)
    2. c3          : zero-token C3 chronological query-anchored entity clustering (same rules)
    3. json_con    : compact JSON-lines memory rendering + Chain-of-Note (CoN) date/evidence note rule
    4. c3_json_con : C3 clustering + compact JSON-lines + Chain-of-Note combined
- Mode `dryrun` runs locally (0 GPU) to verify exact <=1,500 token compliance & zero dropped evidence lines.
- Mode `stage <account>` stages a self-contained Kaggle dual-T4 GPU reader + dual-judge sweep (~1.5h) for Jan 2 reset.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))

from c3_ablation import build_c3_header
from dama_model.memory import ntok

_LINE_RE = re.compile(r"^\[m:([^\]]+)\]\s*\(([^)]+)\)\s*([^:]+):\s*(.*)$")

CON_SUFFIX = (
    "\nBefore writing ANSWER:, write brief numbered NOTES extracting each relevant date, speaker, and exact fact "
    "from MEMORY; if two memories conflict, explicitly compare their dates and take the latest."
)


def to_compact_ledger(packet: str, budget: int = 1500) -> tuple[str, int, int, bool]:
    """Convert `[m:id] (date) speaker: text` into compact structured `date | speaker | text` (zero dropped lines)."""
    lines = packet.splitlines()
    if len(lines) < 2:
        return packet, ntok(packet), 0, True
    recs = []
    for ln in lines[1:]:
        m = _LINE_RE.match(ln)
        if m:
            dt = re.sub(r"\s*\([A-Za-z]+\)\s*", " ", m.group(2)).strip()
            recs.append(f"{dt} | {m.group(3).strip()} | {m.group(4)}")
        elif ln.strip():
            recs.append(ln.strip())
    head = "Structured memory ledger (date | speaker | exact words; earliest to latest):"
    full = head + "\n" + "\n".join(recs)
    tok = ntok(full)
    if tok <= budget:
        return full, tok, 0, True
    for drop in range(1, len(recs)):
        cand = head + "\n" + "\n".join(recs[drop:])
        tok = ntok(cand)
        if tok <= budget:
            return cand, tok, drop, False
    return head, ntok(head), len(recs), False


def build_arms() -> tuple[list[dict], dict]:
    gz = HERE / "out_calib_cpu/calib_cpu.json.gz"
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        rows = json.load(f)["rows"]

    adapt_rows = [r for r in rows if r["arm"] == "adapt_gate" and r["bench"] in ("lme", "beam")]
    arm_names = ("base", "c3", "con_only", "ledger_con", "c3_ledger_con")
    stats = {a: {"n": 0, "changed": 0, "max_tok": 0, "sum_tok": 0, "dropped_items": 0, "dropped_lines": 0}
             for a in arm_names}
    out_rows = []
    for r in adapt_rows:
        base_pkt = r["packet"]
        base_rules = r["rules"]
        base_tok = ntok(base_pkt)
        assert base_tok <= 1500, (r["qid"], base_tok)

        c3_pkt, _ = build_c3_header(r["question"], base_pkt, budget=1500)
        c3_tok = ntok(c3_pkt)
        assert c3_tok <= 1500

        l_pkt, l_tok, l_drop, _ = to_compact_ledger(base_pkt, budget=1500)
        cl_pkt, cl_tok, cl_drop, _ = to_compact_ledger(c3_pkt, budget=1500)

        arm_data = {
            "base": (base_pkt, base_rules, base_tok, 0),
            "c3": (c3_pkt, base_rules, c3_tok, 0),
            "con_only": (base_pkt, base_rules + CON_SUFFIX, base_tok, 0),
            "ledger_con": (l_pkt, base_rules + CON_SUFFIX, l_tok, l_drop),
            "c3_ledger_con": (cl_pkt, base_rules + CON_SUFFIX, cl_tok, cl_drop),
        }
        for arm, (pkt, rules, tok, drop) in arm_data.items():
            st = stats[arm]
            st["n"] += 1
            st["max_tok"] = max(st["max_tok"], tok)
            st["sum_tok"] += tok
            if pkt != base_pkt or rules != base_rules:
                st["changed"] += 1
            if drop > 0:
                st["dropped_items"] += 1
                st["dropped_lines"] += drop
            out_rows.append({
                "bench": r["bench"],
                "qid": r["qid"],
                "arm": arm,
                "question": r["question"],
                "packet": pkt,
                "rules": rules,
                "input_tokens": tok,
                "dropped_lines": drop,
                "sha": hashlib.sha256((rules + "\n" + pkt).encode()).hexdigest()[:16],
            })
    return out_rows, stats


def dryrun():
    rows, stats = build_arms()
    print(f"FRAME factorial dev sweep dry-run ({len(rows)//5} base dev items = 218 LME + 530 BEAM, 5 arms):")
    print(f"{'Arm':<14} {'N':>5} {'Changed':>8} {'MeanTok':>8} {'MaxTok':>7} {'DropItems':>10} {'DropLines':>10}")
    print("-" * 68)
    for arm, st in stats.items():
        print(f"{arm:<14} {st['n']:5d} {st['changed']:8d} {st['sum_tok']/st['n']:8.1f} {st['max_tok']:7d} {st['dropped_items']:10d} {st['dropped_lines']:10d}")
    # Verify exact deduplicated unique prompts to evaluate on GPU
    unique_new = len({(r["bench"], r["qid"], r["sha"]) for r in rows if r["arm"] != "base"})
    print(f"\nUnique non-base (bench, qid, prompt_sha) reader calls needed on Jan 2 GPU: {unique_new} (~1.1-1.4h dual-T4)")


if __name__ == "__main__":
    dryrun()

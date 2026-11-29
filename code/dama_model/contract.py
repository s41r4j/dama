"""The DAMA-M selector's input / output contract: what every caller (experiments, hybrid.py, the agent) must feed it
and how its scores become a packet. Written 2026-11-17 (research_notes/Fable_5.2_researcher/05_model_spec.md).

Until now these rules lived in experiment scripts (dama_m0.pool_row, read_scores; v2lib.render), while the agent
renders memory lines differently ("[ts] speaker: text"). A selector fed lines in another shape than it was trained on
is a training / serving skew, so the rules live here and the experiment scripts' behaviour is the reference
(tests check this module against M6's dumped dev rows).

  line       "(<D Month YYYY>) <speaker>: <text>"      (v2lib.render without the [m:id] prefix and without time notes)
  read cap   pool lines by reciprocal-rank score, best first, until POOL_CAP tokens, a line counting at most LINE_CAP
  order      the capped lines are scored together, in date (= store) order
  scores     capped lines: the selector's keep-probability; the others: below every capped line, in rrf order
  packet     best score first within the token budget (dama_model.metrics.pack), shown in date order
"""
from __future__ import annotations
import re
from datetime import date as _date, datetime
import numpy as np

POOL_CAP = 14000
LINE_CAP = 200
MONTHS = "January February March April May June July August September October November December".split()
_ID = re.compile(r"^\[m:[^\]]*\]\s*")


def fmt_date(d) -> str:
    """datetime / date / ISO string -> '1 May 2023'. Any other string is returned unchanged (benchmarks give their own)."""
    if isinstance(d, (datetime, _date)):
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    s = str(d or "").strip()
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?", s)
    return f"{int(m.group(3))} {MONTHS[int(m.group(2)) - 1]} {m.group(1)}" if m else s


def format_line(date, speaker: str, text: str) -> str:
    """One memory line in the selector's training format."""
    return f"({fmt_date(date)}) {speaker}: {text}"


def strip_id(line: str) -> str:
    """'[m:D1:3] (1 May 2023) Ann: hi' -> '(1 May 2023) Ann: hi' (packet lines carry an id the selector never saw)."""
    return _ID.sub("", line)


def read_cap(rrf, cost, pool_cap: int = POOL_CAP, line_cap: int = LINE_CAP) -> np.ndarray:
    """Which pool lines the selector reads: best reciprocal-rank score first (stable), a line costing at most
    `line_cap`, until `pool_cap` tokens; a line that does not fit is skipped, not a stop (dama_m0.pool_row)."""
    rrf = np.asarray(rrf, dtype=np.float32)
    cap, used = np.zeros(len(rrf), dtype=bool), 0
    for j in np.argsort(-rrf, kind="stable").tolist():
        c = min(int(cost[j]), line_cap)
        if used + c <= pool_cap:
            cap[j] = True; used += c
    return cap


def full_scores(rrf, cap, cap_scores) -> np.ndarray:
    """Scores for every pool line: the selector's on capped lines, and below all of them for the rest, kept in rrf
    order (dama_m0.read_scores)."""
    rrf = np.asarray(rrf, dtype=np.float64)
    lo, hi = float(rrf.min()), float(rrf.max())
    full = -1.0 + (rrf - lo) / (hi - lo + 1e-9) * 1e-3
    full[np.flatnonzero(cap)] = np.asarray(cap_scores, dtype=np.float64)
    return full


def pack_threshold(scores, cost, p_min: float, budget: int) -> list[int]:
    """Lines with score >= p_min, best first, within `budget` tokens (an adaptive packet: few lines when the selector is
    sure, up to `budget` when it is not). Measured on dev before any use (05_model_spec.md)."""
    out, used = [], 0
    for i in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable").tolist():
        if scores[i] < p_min:
            break
        if used + cost[i] <= budget:
            out.append(i); used += cost[i]
    return out

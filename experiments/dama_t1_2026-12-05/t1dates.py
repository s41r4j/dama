"""T1 (2026-12-05): relative-day tags on packet lines, computed in code (no model change).

Each rendered memory line "[m:<id>] (<date>) speaker: text" becomes "[m:<id>] [<N> days before <ref>] (<date>) speaker: text",
where the day count is between the line's date and the reference date (LongMemEval: the question date; BEAM: the latest
message date of the conversation, since BEAM questions carry no date). Lines whose date doesn't parse are unchanged.
"""
import datetime as _dt
import re

_MONTHS = {m: i for i, m in enumerate(("January", "February", "March", "April", "May", "June", "July", "August", "September",
                                        "October", "November", "December"), 1)}
_LINE = re.compile(r"^(\[m:[^\]]*\] )\((.*)$")
_YMD = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})")
_DMY = re.compile(r"^(\d{1,2}) ([A-Z][a-z]+) (\d{4})")


def parse_date(s):
    s = (s or "").strip().lstrip("(")
    m = _YMD.match(s)
    if m:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DMY.match(s)
    if m and m.group(2) in _MONTHS:
        return _dt.date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    return None


def tag(n, what):
    if n == 0:
        return f"[same day as {what}]"
    d = "day" if abs(n) == 1 else "days"
    return f"[{n} {d} before {what}]" if n > 0 else f"[{-n} {d} after {what}]"


def add_relative_days(text, ref, what):
    """text: a packet (header lines are kept); ref: a date string or datetime.date; what: 'the question' or similar."""
    ref = ref if isinstance(ref, _dt.date) else parse_date(ref)
    if ref is None:
        return text
    out = []
    for line in text.split("\n"):
        m = _LINE.match(line)
        d = parse_date(m.group(2)) if m else None
        out.append(f"{m.group(1)}{tag((ref - d).days, what)} ({m.group(2)}" if d else line)
    return "\n".join(out)

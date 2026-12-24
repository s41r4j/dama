"""Backward-compatible re-export of dama_model.timeparse."""
from dama_model.timeparse import (  # noqa: F401
    MONTHS, NUM, SEASONS, TEMPORAL_QUERY, TIME_HINT, VAGUE, WEEKDAYS,
    annotate, find, fmt_day, fmt_month, parse_date, resolve,
)

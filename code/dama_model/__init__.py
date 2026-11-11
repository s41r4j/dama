"""DAMA-M: the trained memory model (2026-11-11). `selector` picks the lines a question needs from a retrieved pool."""
from .metrics import coverage_table, pack
from .selector import SelectorConfig, SelectorModel, encode_windows

__all__ = ["SelectorConfig", "SelectorModel", "encode_windows", "pack", "coverage_table"]

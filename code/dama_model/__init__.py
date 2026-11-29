"""Query-conditioned DAMA memory packets and their reader interface."""
from .memory import DamaMemory, Turn
from .metrics import coverage_table, pack

__all__ = ["DamaMemory", "Turn", "pack", "coverage_table", "SelectorConfig", "SelectorModel", "encode_windows"]


def __getattr__(name):
    if name in {"SelectorConfig", "SelectorModel", "encode_windows"}:
        from . import selector
        return getattr(selector, name)
    raise AttributeError(name)

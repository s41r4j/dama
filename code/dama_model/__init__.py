"""Query-conditioned DAMA memory packets and their reader interface."""
from .memory import DamaMemory, Turn, base_id, unique_turn_ids
from .metrics import coverage_table, pack, pack_diverse

__all__ = [
    "DamaMemory", "DamaHub", "Turn", "unique_turn_ids", "base_id",
    "pack", "pack_diverse", "coverage_table",
    "SelectorConfig", "SelectorModel", "encode_windows",
    "FastSelector", "ColBERT", "FastNet", "FastStore",
]


def __getattr__(name):
    if name in {"SelectorConfig", "SelectorModel", "encode_windows"}:
        from . import selector
        return getattr(selector, name)
    if name == "DamaHub":
        from . import hub
        return hub.DamaHub
    if name in {"FastSelector", "ColBERT", "FastNet", "FastStore"}:
        from . import fast
        return getattr(fast, name)
    raise AttributeError(name)

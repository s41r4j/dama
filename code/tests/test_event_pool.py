import numpy as np

from dama_model.event_pool import EventPool


def test_fixed_budget_source_coverage_and_day_cap():
    turns = [dict(dia=f"{i//2}:{i%2}", session="b0", date="May", text="hiking") for i in range(100)]
    vectors = np.tile(np.array([1.,0.], dtype=np.float32), (100,1))
    events = EventPool(turns, vectors)
    base = list(range(80))
    def pool(q, **kwargs):
        return events.expand(q, vectors[0], base, np.arange(80,0,-1), **kwargs)
    assert pool("What is hiking?") == base
    for spread, n in ((False, 8), (True, 2)):
        result = pool("Summarize hiking", spread=spread)
        assert result[:64] == base[:64] and len(set(result)) == 80
        assert len(set(result)-set(base)) == n
        assert set(range(40)) <= {i//2 for i in result}
    assert base == list(range(80))


def test_single_chunk_sources_untouched():
    turns = [dict(dia=f"s1:{i}", session="s1", text="hiking") for i in range(90)]
    vectors = np.ones((90,2), dtype=np.float32)
    events = EventPool(turns, vectors)
    assert events.expand("Summarize hiking", vectors[0], range(80), np.ones(80)) == list(range(80))

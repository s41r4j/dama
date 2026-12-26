import numpy as np

from dama_model.memory import DamaMemory
from dama_model.witness import compact_witnesses


def fixture():
    turns = [dict(dia=str(i), speaker="user", text="rent") for i in range(10)]
    turns[5]["speaker"] = "assistant"
    turns[6]["text"] = "lease"
    return turns, np.array([-6., 5., 4., 3., 2., -7., -6., -8., -9., -10.])


def test_role_terms_and_temporal_extremes():
    turns, scores = fixture()
    def kept(q):
        return compact_witnesses(q, list(range(10)), scores, range(10), turns)
    assert kept("What is my rent and lease?") == [1, 2, 3, 4, 5, 6]
    assert kept("What is my current rent and lease?") == [0, 1, 2, 3, 4, 5, 6, 9]
    for q in ["List my rent payments", "How many rent payments?", "How should I pay rent?", "Price?"]:
        assert kept(q) == list(range(10))
    scores[2] = np.nan
    assert kept("My rent?") == list(range(10))


def test_only_full_assistant_reads_opt_in():
    turns, scores = fixture()
    row = dict(q="My rent?", full=True, cap=np.ones(10, dtype=bool), idx=np.arange(10), cost=[10]*10, rrf=np.ones(10))
    def read(enabled=False, degraded=False, style="assistant"):
        mem = DamaMemory(None, None, witness_pack=enabled)
        try:
            return mem._finish([row], [None if degraded else scores], [None], {},
                               degraded=degraded, turns=turns, style=style)[0]["ids"]
        finally:
            mem.close()
    assert read(True) == ["1", "2", "3", "4", "5"]
    assert read() == read(True, True) == read(True, style="two_people") == list(map(str, range(10)))

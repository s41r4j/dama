import numpy as np
import pytest

from dama_model.event_link import link_packet
from dama_model.memory import DamaMemory


def test_link_promotes_support_protects_anchors_and_budget():
    turns = [dict(text=t, speaker="user") for t in
             ["train booking", "destination", "food", "train changed to 11", "train booking"]]
    def pick(q="When was the train changed?", weights=[0]*12+[1], cost=40):
        return link_packet(q, [0,1,2], [5,4,3,2,1], [30,30,40,cost,5],
                           range(5), turns, 100, weights)
    assert pick() == [0,1,3]
    assert pick(cost=41) == [0,1,2]
    assert pick(q="Which train?") == [0,1,2]
    assert pick(weights=[0]*13) == [0,1,2]
    assert pick(q="What changed about dinner?") == [0,1,2]  # shared verb alone is insufficient
    assert pick(q="What was the first dinner?") == [0,1,2]


def test_link_invalid_coefficients():
    for weights in ([0]*12, [float("nan")]*13):
        with pytest.raises(ValueError):
            DamaMemory(None, None, event_weights=weights)

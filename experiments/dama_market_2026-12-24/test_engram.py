import numpy as np
from dmbm.schema import Session,Turn
from dmbm.systems.engram import Engram,ROUTER
from engram_batch import BatchedEngram


def test_prompt_reuse_preserves_order_and_dates(monkeypatch):
    class Encoder:
        def encode(self,lines,**kwargs):
            return np.zeros((len(lines),384))
    def fake(self,prompt):
        if prompt.startswith(ROUTER[:12]):
            return dict(episodic=True,semantic=True,procedural=False)
        return dict(summary="event",fact="item")
    monkeypatch.setattr(Engram,"_ask",fake)
    sessions=[Session(str(i),f"{i} May 2023",[Turn("user","hello",str(i))]) for i in (1,2)]
    def make(cls):
        obj=cls.__new__(cls)
        obj.mem={}
        obj.deadline=None
        obj.truncated=False
        obj.enc=lambda:Encoder()
        obj.ingest("h",sessions)
        return obj
    a,b=make(Engram),make(BatchedEngram)
    assert a.mem["h"][0]==b.mem["h"][0]
    assert b.stats["unique"]==4 and b.stats["asked"]==6 and b.stats["records"]==4
    assert not hasattr(b,"_responses")

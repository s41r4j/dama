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


def test_extended_limits():
    from engram_batch import ExtendedEngram,EPISODIC,SEMANTIC,PROCEDURAL
    from types import SimpleNamespace
    from collections import Counter
    from threading import Lock
    obj=ExtendedEngram.__new__(ExtendedEngram)
    obj.lock=Lock()
    obj.counts=Counter()
    limits=[]
    def create(**kw):
        limits.append(kw["max_tokens"])
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="length",message=SimpleNamespace(content="{"))])
    obj.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    obj.llm_model="mock"
    for t in (ROUTER,EPISODIC,SEMANTIC,PROCEDURAL):
        assert obj.request(t.format(message="example",timestamp="today"))=={}
    assert limits==[300,1024,1024,1024]
    assert len(obj.counts)==4


def test_matched_budget_uses_rank_before_speaker_grouping(monkeypatch):
    from dmbm.systems import base
    from types import SimpleNamespace
    monkeypatch.setattr(base, "_TT", SimpleNamespace(name="o200k_base"))
    monkeypatch.setattr(base, "ntok", len)
    obj = BatchedEngram.__new__(BatchedEngram)
    obj.stats = {}
    recs = [("semantic", speaker, "May", text) for speaker, text in
            [("user", "one"), ("assistant", "two"), ("user", "x")]]
    obj.measure_budget = len(Engram._render(recs, [0, 1]))
    assert obj._render(recs, [0, 1, 2]) == Engram._render(recs, [0, 1, 2])
    assert obj.stats["matched_records"] == 2
    assert obj.stats["matched_tokens"] == obj.measure_budget
    assert obj.matched_packet == Engram._render(recs, [0, 1])

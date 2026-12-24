from train_span import anchor
from span_rank import sentences,features
import numpy as np


def test_anchor():
    s=sentences("I like hiking. Our dog is Pepper. My dog is friendly.")
    assert anchor("What is my dog's name?","Pepper",s)==(1,2)
    assert anchor("What about Pepper?","Pepper",s) is None
    assert anchor("Who?","Pepper",s+s) is None
    assert anchor("What animal?","Our dog was there",s)==(1,1)


def test_padding_excluded():
    q=np.eye(3,dtype=np.float32)
    q[-1]=0
    f=features("test",["a","b"],q,[q,q])
    assert f.shape==(2,16) and f[0,0]==1


def test_context_and_teacher():
    from train_span import semantic_target
    from span_rank import context_features
    q=np.eye(3,dtype=np.float32)
    q[-1]=0
    docs=[q,q[:1],q[1:2]]
    assert semantic_target(q,docs)==(0,0)
    assert semantic_target(q,[q,q]) is None
    x=context_features("When?",["Yes.","It happened.","2025."],q,docs)
    assert x.shape==(3,24) and x[1,-2]==1 and x[2,-1]==1
    assert x[0,16]>0 and x[1,16]==0

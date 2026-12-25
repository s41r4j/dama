import torch
from session_loss import session_loss,targets


def test_cross_session():
    r=dict(dia=["D1:1","D1:2","D2:1","D2:2","D3:1"],labels=[1,1,1,0,0])
    assert [x[0] for x in targets(r)]==[.25,.25,.5,0,0]
    z=torch.zeros(1,6,requires_grad=True)
    session_loss(z,[r],True).backward()
    assert z.grad[0,3]>0 and z.grad[0,2]<0 and not z.grad[0,4:].any()
    assert session_loss(z,[r],False)>session_loss(z,[r],True)
    assert session_loss(z,[dict(dia=["D1:1","D1:2"],labels=[1,0])],False)==0

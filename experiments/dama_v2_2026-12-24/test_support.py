import torch
from support_loss import support_loss


def test_only_weakest_and_hardest_receive_margin():
    scores=torch.tensor([[3.,1.,2.,0.,9.]],requires_grad=True)
    loss=support_loss(scores,torch.tensor([[1,1,0,0,0]]),torch.tensor([[1,1,1,1,0]],dtype=torch.bool))
    loss.backward()
    assert scores.grad[0,1]<0 and scores.grad[0,2]>0
    assert scores.grad[0,[0,3,4]].abs().sum()==0


def test_empty_and_one_class_rows():
    scores=torch.zeros((3,2),requires_grad=True)
    loss=support_loss(scores,torch.tensor([[1,1],[0,0],[1,0]]),
                      torch.tensor([[1,1],[1,1],[0,0]],dtype=torch.bool))
    loss.backward()
    assert loss==0 and scores.grad.abs().sum()==0

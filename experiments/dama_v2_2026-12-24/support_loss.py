"""Supervise every required turn, including the weakest positive in multi-turn answers."""
import torch
from torch.nn.functional import softplus


def support_loss(logits, labels, mask):
    positive = mask & (labels > 0)
    negative = mask & ~positive
    valid = positive.any(-1) & negative.any(-1)
    weakest = logits.masked_fill(~positive, torch.inf).amin(-1)
    hardest = logits.masked_fill(~negative, -torch.inf).amax(-1)
    return softplus(hardest - weakest + 1).masked_fill(~valid,0).sum()/valid.sum().clamp_min(1)

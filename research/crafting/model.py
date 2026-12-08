"""Learned graph planner: no oracle, recursion, rounding of batches or stock subtraction in forward."""
import torch
from torch import nn
import torch.nn.functional as F

class Planner(nn.Module):
    def __init__(self,width=64,rounds=8,exchange=True):
        super().__init__()
        self.rounds=rounds;self.exchange=exchange
        self.input=nn.Linear(5,width)
        self.message=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))
        self.cell=nn.GRUCell(width*3,width)
        self.head=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,4))
    def forward(self,x,edges,mask):
        # Raw edge weights are facts. Learned recurrent aggregation does not
        # compute ingredient demand or apply ceiling/inventory rules.
        h=self.input(x).tanh()*mask[...,None]
        w=torch.log1p(edges)
        if not self.exchange:w=torch.zeros_like(w)
        for _ in range(self.rounds):
            m=self.message(h)*mask[...,None]
            down=w.transpose(1,2)@m;up=w@m
            z=torch.cat([h,down,up],dim=-1)
            h=self.cell(z.flatten(0,1),h.flatten(0,1)).reshape_as(h)*mask[...,None]
        return self.head(h)
def loss(pred,target,mask):
    # Each node has two channels: craft operations and raw purchases.
    present=(target>0).float()
    classification=F.binary_cross_entropy_with_logits(pred[...,:2],present,reduction="none")
    value=F.smooth_l1_loss(F.softplus(pred[...,2:]),torch.log1p(target),reduction="none")
    return ((classification+value*(0.25+present))*mask[...,None]).sum()/(2*mask.sum())
@torch.no_grad()
def decode(pred):
    # Final integer decoding, no solver correction.
    q=torch.expm1(F.softplus(pred[...,2:])).clamp(0,1e8).round().long()
    return q*(pred[...,:2]>0)

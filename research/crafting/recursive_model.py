"""Shared learned policy and predictive recurrent state. Frozen CRAFT R1 backbone."""
import torch
from torch import nn
import torch.nn.functional as F
from model import Planner

class Controller(nn.Module):
    def __init__(self,parent,memory=True):
        super().__init__()
        self.core=Planner()
        self.core.load_state_dict(parent,strict=True)
        self.core.requires_grad_(False)
        self.memory=memory
        self.inp=nn.Linear(64+5+4,64)
        self.msg=nn.Linear(64,64)
        self.local=nn.GRUCell(128,64)
        self.recurrent=nn.GRUCell(64,64)
        self.action=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.quantity=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.forecast=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,2))
    @torch.no_grad()
    def inherited(self,x,e,mask):
        h=self.core.input(x).tanh()*mask[...,None]
        w=torch.log1p(e)
        for _ in range(self.core.rounds):
            m=self.core.message(h)*mask[...,None]
            h=self.core.cell(torch.cat([h,w.transpose(1,2)@m,w@m],-1).flatten(0,1),h.flatten(0,1)).reshape_as(h)*mask[...,None]
        return h
    def forward(self,x,z,e,mask,allowed,previous):
        h=self.inp(torch.cat([self.inherited(x,e,mask),x,z],-1)).tanh()*mask[...,None]
        w=torch.log1p(e)
        for _ in range(2):
            m=self.msg(h)*mask[...,None]
            agg=(w+w.transpose(1,2))@m
            h=self.local(torch.cat([h,agg],-1).flatten(0,1),h.flatten(0,1)).reshape_as(h)*mask[...,None]
        pooled=h.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        memory=self.recurrent(pooled,previous if self.memory else torch.zeros_like(previous))
        v=torch.cat([h,memory[:,None,:].expand_as(h)],-1)
        logits=self.action(v).squeeze(-1).masked_fill(~allowed,-1e9)
        return logits,F.softplus(self.quantity(v).squeeze(-1)),self.forecast(v),memory
def pack(obs):
    B=len(obs);N=max(len(a[0]) for a in obs)
    x=torch.zeros(B,N,5);z=torch.zeros(B,N,4);e=torch.zeros(B,N,N)
    mask=torch.zeros(B,N,dtype=torch.bool);allowed=mask.clone()
    for i,(a,b,c,d) in enumerate(obs):
        n=len(a);x[i,:n]=torch.tensor(a);z[i,:n]=torch.tensor(b);e[i,:n,:n]=torch.tensor(c);mask[i,:n]=True;allowed[i,:n]=torch.tensor(d)
    assert allowed.any(1).all()
    return x,z,e,mask,allowed
def trajectory_loss(model,episodes):
    # Batch only active episodes. Hidden state follows each episode through
    # its real preceding observations; no target actions supplied to model.
    memories=torch.zeros(len(episodes),64);total=0.;count=0
    for t in range(max(map(len,episodes))):
        idx=[i for i,ep in enumerate(episodes) if t<len(ep)]
        rows=[episodes[i][t] for i in idx]
        logits,q,f,mem=model(*pack([r[0] for r in rows]),memories[idx])
        memories=memories.index_copy(0,torch.tensor(idx),mem)
        choices=torch.tensor([r[1] for r in rows]);ii=torch.arange(len(rows))
        qty=torch.tensor([r[2] for r in rows],dtype=torch.float32)
        nxt=torch.tensor([r[3] for r in rows],dtype=torch.float32)
        outcome=torch.tensor([r[4] for r in rows],dtype=torch.float32)
        forecastmask=torch.tensor([r[5] for r in rows])
        iscraft=torch.tensor([1.-r[0][1][0][1] for r in rows])
        policy=F.cross_entropy(logits,choices,reduction="sum")
        numeric=(F.smooth_l1_loss(q[ii,choices],qty.log1p(),reduction="none")*iscraft).sum()
        future=F.smooth_l1_loss(f[ii,choices,0],nxt,reduction="sum")
        binary=(F.binary_cross_entropy_with_logits(f[ii,choices,1],outcome,reduction="none")*forecastmask).sum()
        total=total+policy+2*numeric+.3*future+.2*binary;count+=len(rows)
    return total/count

"""Factorized R1.1 controller. Two immutable specialist parents, learned relational residual.
No integer division, stock subtraction, topological solver, secret or oracle in forward.
"""
import torch
from torch import nn
import torch.nn.functional as F
from recursive_model import Controller,pack

MAX_Q=256

class Numeric(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,128),nn.GELU())
        self.cls=nn.Linear(128,MAX_Q+2)
        self.log=nn.Linear(128,1)
    def forward(self,x):
        h=self.net(x)
        return self.cls(h),F.softplus(self.log(h).squeeze(-1))
    def objective(self,x,q):
        logits,log=self(x);target=q.long().clamp(max=MAX_Q+1)
        return F.cross_entropy(logits,target)+F.smooth_l1_loss(log,q.float().log1p())
    def decode(self,x):
        logits,log=self(x);idx=logits.argmax(-1)
        return torch.where(idx==MAX_Q+1,log,idx.float().log1p())

def load_controller(state):
    parent={k[5:]:v for k,v in state.items() if k.startswith("core.")}
    m=Controller(parent,True);m.load_state_dict(state,strict=True);m.requires_grad_(False)
    return m

class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(9,64)
        self.message=nn.Linear(64,64)
        self.update=nn.GRUCell(192,64)
        self.memory=nn.GRUCell(64,64)
    def forward(self,x,z,e,mask,previous):
        h=self.input(torch.cat([x,z],-1)).tanh()*mask[...,None]
        w=torch.log1p(e)
        for _ in range(3):
            m=self.message(h)*mask[...,None]
            h=self.update(torch.cat([h,w@m,w.transpose(1,2)@m],-1).flatten(0,1),h.flatten(0,1)).reshape_as(h)*mask[...,None]
        pooled=h.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        mem=self.memory(pooled,previous)
        return torch.cat([h,mem[:,None,:].expand_as(h)],-1),mem

class Factor(nn.Module):
    def __init__(self,craft,inquiry,numeric,mode):
        super().__init__()
        self.craft=load_controller(craft);self.inquiry=load_controller(inquiry)
        self.numeric=Numeric();self.numeric.load_state_dict(numeric);self.numeric.requires_grad_(False)
        self.mode=mode
        self.rel=Relation()
        self.other=Relation() if mode=="separate" else None
        if self.other is not None:self.other.load_state_dict(self.rel.state_dict())
        self.action=nn.ModuleList([nn.Linear(128,1),nn.Linear(128,1)])
        self.forecast=nn.ModuleList([nn.Linear(128,2),nn.Linear(128,2)])
        for m in self.action:
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        for m in self.forecast:
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,x,z,e,mask,allowed,previous):
        # Explicit environment identity, not learned organ routing.
        # Previous = frozen specialist memory || trainable relational memory.
        domain=z[:,0,1].long();B,N=x.shape[:2]
        logits=torch.zeros(B,N);qty=torch.zeros(B,N);forecast=torch.zeros(B,N,2);memory=torch.zeros(B,128)
        parent_logits=torch.zeros(B,N)
        for d,parent in enumerate((self.craft,self.inquiry)):
            idx=(domain==d).nonzero().flatten()
            if not idx.numel():continue
            xx,zz,ee,mm,aa=x[idx],z[idx],e[idx],mask[idx],allowed[idx]
            with torch.no_grad():
                old,q,f,pm=parent(xx,zz,ee,mm,aa,previous[idx,:64])
                if d==0:q=self.numeric.decode(xx)
            rel=self.other if d==1 and self.other is not None else self.rel
            rm0=previous[idx,64:] if self.mode!="shared_reset" else torch.zeros_like(previous[idx,64:])
            feat,rm=rel(xx,zz,ee,mm,rm0)
            new=old+self.action[d](feat).squeeze(-1)
            logits=logits.index_copy(0,idx,new.masked_fill(~aa,-1e9))
            parent_logits=parent_logits.index_copy(0,idx,old)
            qty=qty.index_copy(0,idx,q)
            forecast=forecast.index_copy(0,idx,f+self.forecast[d](feat))
            memory=memory.index_copy(0,idx,torch.cat([pm,rm],-1))
        return logits,qty,forecast,memory,parent_logits

def objective(model,episodes):
    memories=torch.zeros(len(episodes),128);total=0.;count=0
    for t in range(max(map(len,episodes))):
        ids=[i for i,ep in enumerate(episodes) if t<len(ep)]
        rows=[episodes[i][t] for i in ids]
        logits,q,f,mem,old=model(*pack([r[0] for r in rows]),memories[ids])
        memories=memories.index_copy(0,torch.tensor(ids),mem)
        choices=torch.tensor([r[1] for r in rows]);ii=torch.arange(len(rows))
        nxt=torch.tensor([r[3] for r in rows],dtype=torch.float32)
        outcome=torch.tensor([r[4] for r in rows],dtype=torch.float32)
        fm=torch.tensor([r[5] for r in rows]);inq=torch.tensor([r[0][1][0][1] for r in rows])
        # Preserve historical inquiry policy through train-only distillation.
        kl=F.kl_div(logits.log_softmax(-1),old.softmax(-1),reduction="none").sum(-1)
        policy=F.cross_entropy(logits,choices,reduction="none")
        future=F.smooth_l1_loss(f[ii,choices,0],nxt,reduction="none")
        binary=F.binary_cross_entropy_with_logits(f[ii,choices,1],outcome,reduction="none")
        total=total+(policy+.75*inq*kl+.3*future+.2*fm*binary).sum();count+=len(rows)
    return total/count

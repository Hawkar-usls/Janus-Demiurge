"""JSON causal convolution adapter for original JanusTinyTransformer.
Frozen incumbent, zero-output initialization, no future token visibility.
Research checkpoint is deliberately incompatible with native promotion.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class JsonLocalAdapter(nn.Module):
    def __init__(self, width, local=True):
        super().__init__()
        self.local=local
        self.norm=nn.LayerNorm(width)
        self.filters=nn.ModuleList([nn.Conv1d(width,width,k,groups=width,bias=False) for k in (3,7)])
        self.mix=nn.Linear(2*width,width,bias=False)
        nn.init.zeros_(self.mix.weight)
    def forward(self,x):
        h=self.norm(x).transpose(1,2)
        parts=[]
        for f in self.filters:
            if self.local:
                y=f(F.pad(h,(f.kernel_size[0]-1,0)))
            else:
                # Identical parameter count and no neighboring-token context.
                # Same convolution arithmetic on repeated current-token values.
                y=sum(h*f.weight[:,0,k][None,:,None] for k in range(f.kernel_size[0]))
            parts.append(F.gelu(y.transpose(1,2)))
        return x+self.mix(torch.cat(parts,dim=-1))

class JsonAttentionCandidate(nn.Module):
    def __init__(self,base,local=True):
        super().__init__()
        self.base=base
        self.base.requires_grad_(False)
        self.base.eval()
        self.adapter=JsonLocalAdapter(base.config.d_model,local)
        self.config=base.config
    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self
    def forward(self,idx,targets=None):
        idx=idx[:,-self.config.context_length:]
        if targets is not None: targets=targets[:,-idx.shape[1]:]
        t=idx.shape[1]
        x=self.base.token(idx)+self.base.pos(torch.arange(t,device=idx.device))[None,:,:]
        x=self.adapter(x)
        mask=torch.triu(torch.full((t,t),float("-inf"),device=x.device),diagonal=1)
        logits=self.base.lm_head(self.base.norm(self.base.blocks(x,mask=mask)))
        loss=None if targets is None else F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
        return logits,loss

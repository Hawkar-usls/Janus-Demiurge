"""Neuro-symbolic decimal arithmetic. All elementary add/subtract
outputs and carry/borrow bits originate in learned weights.
The external scaffold handles digit positions, bounded long division,
comparison via learned borrow, and explicit counting of quotient digits.
It is NOT a purely neural integer arithmetic model.
"""
import torch
from torch import nn
import torch.nn.functional as F
class DigitCell(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(24,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,20))
    def forward(self,x):
        z=torch.cat([F.one_hot(x[:,0],2),F.one_hot(x[:,1],10),F.one_hot(x[:,2],10),F.one_hot(x[:,3],2)],-1).float()
        return self.net(z)
def elementary():
    rows=[];labels=[]
    for op in range(2):
        for a in range(10):
            for b in range(10):
                for c in range(2):
                    v=a+b+c if op==0 else a-b-c
                    rows.append([op,a,b,c])
                    labels.append(v%10+10*int(v>=10 if op==0 else v<0))
    return torch.tensor(rows),torch.tensor(labels)
class ArithmeticErrorLearned(Exception):pass
class DecimalEngine:
    def __init__(self,cell):
        x,_=elementary()
        with torch.no_grad():y=cell(x).argmax(-1).tolist()
        self.table={tuple(k):v for k,v in zip(x.tolist(),y)}
        self.calls=0
    def digit(self,op,a,b,c):
        self.calls+=1
        v=self.table[(op,a,b,c)]
        # Output token decomposition, not computation of operands.
        return v%10,v//10
    def columns(self,op,a,b):
        # Numbers are serialized as exact decimal strings, not float logs.
        aa=list(map(int,str(a)[::-1]));bb=list(map(int,str(b)[::-1]));out=[];c=0
        for i in range(max(len(aa),len(bb))):
            d,c=self.digit(op,aa[i] if i<len(aa) else 0,bb[i] if i<len(bb) else 0,c);out.append(str(d))
        if op==0 and c:out.append(str(c))
        return int("".join(reversed(out))),c
    def add(self,a,b):return self.columns(0,a,b)[0]
    def sub(self,a,b):
        v,borrow=self.columns(1,a,b)
        return 0 if borrow else v
    def divide(self,a,b):
        if b<=0:raise ArithmeticErrorLearned("nonpositive divisor")
        out=[];r=0
        for ch in str(a):
            r=int(str(r)+ch);q=0
            # Repeated learned subtraction: symbolic loop, not Python // of operands.
            for _ in range(10):
                v,borrow=self.columns(1,r,b)
                if borrow:break
                r=v;q+=1
                if q==10:raise ArithmeticErrorLearned("quotient digit overflow")
            out.append(str(q))
        return int("".join(out)),r
    def quantity(self,demand,stock,yield_qty):
        net=self.sub(demand,stock)
        q,r=self.divide(net,yield_qty)
        return self.add(q,1) if r else q

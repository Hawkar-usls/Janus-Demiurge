"""R2.7C shadow: persistent warm-start and past-only expert calibration."""
import math
from tools.flow_r27b_predictive import Online

def restore(s):
    m=Online(len(s["weights"]),s["rate"])
    m.w=list(s["weights"]);m.count=s["count"];m.total=s["total"];m.last=s["last"]
    if not all(math.isfinite(v) for v in m.w) or m.count<0 or not 0<=m.total<=m.count:
        raise ValueError("checkpoint")
    return m

class Experts:
    """Hedge aggregation: weights use only previously resolved forecasts."""
    def __init__(self,warm):
        self.cold=Online(7); self.warm=restore(warm)
        self.loss=[0.0]*4; self.count=0
        self.provider={}
    def predict(self,x,provider):
        n,y=self.provider.get(provider,(0,0.0))
        ps=[self.cold.predict(x),self.warm.predict(x),self.cold.baseline(),(1+y)/(2+n)]
        best=min(self.loss); w=[math.exp(-4*(v-best)) for v in self.loss]
        return dict(x=x,provider=provider,p=sum(a*b for a,b in zip(ps,w))/sum(w),
            components=ps,incumbent=ps[0],baseline=ps[2],persistence=self.cold.persistence())
    def update(self,row,y):
        for i,p in enumerate(row["components"]):self.loss[i]+=(p-y)**2
        x=row["x"];self.cold.update(x,y);self.warm.update(x,y)
        n,v=self.provider.get(row["provider"],(0,0.0))
        self.provider[row["provider"]]=(n+1,v+y);self.count+=1
    def snapshot(self):
        return dict(cold=self.cold.snapshot(),warm=self.warm.snapshot(),loss=self.loss,
            count=self.count,provider=self.provider)

def cold_start_cap(decision,history,spent,total):
    """Before first observed useful result, total spend, not just probes, is escrowed."""
    if decision is None:return None,False
    positive=any(h["status"]!="UNKNOWN" and h["useful"]>0 for h in history)
    if not positive and spent+decision["cost"]>total*15//100:
        return None,True
    return decision,False

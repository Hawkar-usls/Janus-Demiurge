"""R2.7B: past-only learned predictors, no authority or external calls."""
import math

class Online:
    """Small logistic learner; predict before update, no future labels."""
    def __init__(self, n, rate=0.15):
        self.w=[0.0]*n
        self.rate=rate
        self.count=0
        self.total=0.0
        self.last=None
    def predict(self,x):
        if len(x)!=len(self.w) or not all(math.isfinite(v) for v in x):
            raise ValueError("features")
        z=max(-30,min(30,sum(a*b for a,b in zip(self.w,x))))
        return 1/(1+math.exp(-z))
    def baseline(self):
        return (self.total+1)/(self.count+2)
    def persistence(self):
        return 0.5 if self.last is None else self.last
    def update(self,x,y):
        if not 0<=y<=1:raise ValueError("label")
        p=self.predict(x)
        self.w=[w+self.rate*(y-p)*v for w,v in zip(self.w,x)]
        self.count+=1;self.total+=y;self.last=y
    def snapshot(self):
        return dict(weights=list(self.w),count=self.count,total=self.total,last=self.last,rate=self.rate)

def features(epoch,horizon,obs,history,provider,price):
    past=[h for h in history if h["provider"]==provider and h["status"]!="UNKNOWN"]
    n=len(past); recent=past[-4:]
    rate=(1+sum(h["useful"] for h in recent))/(2+sum(h["size"] for h in recent))
    o=obs[provider]
    return [1.0,epoch/horizon, min(o["unit_cost"],8)/8,
            float(price),rate,min(n,8)/8, min(o["quota"] or 0,8)/8]

def risk_features(epoch,horizon,state,previous):
    return [1.0,epoch/horizon,float(state=="CRITICAL"),float(state=="IMPAIRED"),
            float(state=="FLOW"),float(state=="UNKNOWN"),float(previous in ("CRITICAL","IMPAIRED"))]

def predictive_gate(decision,report,model,x,price,epoch,last_defer):
    # Only optional curiosity recommendations can be deferred. No new action,
    # no expansion of reserve, no relaxation of verified immunity.
    if decision is None or report["mode"]!="CURIOSITY":return decision,False
    if model.count>=8 and model.predict(x)<float(price)*decision["cost"]/decision["size"] and epoch-last_defer>4:
        return None,True
    return decision,False

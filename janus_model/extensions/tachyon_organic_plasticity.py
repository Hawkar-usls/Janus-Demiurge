"""R3.8 native TACHYON residual plasticity, shadow only.

One sigmoid neuron per workflow. Its bias learns only from unique resolved
prospective R3.7 errors. No synthetic rows, no cross-task pooling, no
production weight or scheduling authority.
"""
import math
from janus_model.extensions import temporal_address as t

MIN_ROWS=8
STEPS=80
LR=.1
L2=.05
def prob(x):
    if type(x) not in (float,int) or not math.isfinite(x) or not 0<x<1:
        raise ValueError("PROBABILITY")
    return float(x)
def predict(p,b):
    p=prob(p)
    if not math.isfinite(b) or abs(b)>8:raise ValueError("BIAS")
    return 1/(1+math.exp(-(math.log(p/(1-p))+b)))
def fit(rows):
    if not isinstance(rows,list) or len(rows)>256:raise ValueError("ROWS")
    seen=set()
    for r in rows:
        if (type(r["outcome_run_id"]) is not int or r["outcome_run_id"] in seen
            or type(r["actual_success"]) is not int or r["actual_success"] not in (0,1)):
            raise ValueError("OUTCOME_REPLAY")
        seen.add(r["outcome_run_id"]);prob(r["p_success"])
    classes=sorted({r["actual_success"] for r in rows})
    base={"schema":"janus.tachyon.organic.residual.r38.v1","n":len(rows),"classes":classes,
          "training_rows_sha256":t.digest(rows),"steps":0,"bias":None,
          "production_authority":False,"authority_delta":0}
    if len(rows)<MIN_ROWS or classes!=[0,1]:
        return t.seal(dict(base,status="HOLD_INSUFFICIENT_UNIQUE_MIXED_OUTCOMES"))
    b=0.
    def loss(b):
        return sum(-r["actual_success"]*math.log(predict(r["p_success"],b))
                   -(1-r["actual_success"])*math.log1p(-predict(r["p_success"],b))
                   for r in rows)/len(rows)+L2*b*b/2
    initial=loss(b)
    for _ in range(STEPS):
        grad=sum(predict(r["p_success"],b)-r["actual_success"] for r in rows)/len(rows)+L2*b
        b-=LR*grad
    return t.seal(dict(base,status="SHADOW_TRAINED",steps=STEPS,bias=b,
                       initial_objective=initial,final_objective=loss(b),
                       learning_rate=LR,l2=L2,parameters=1))

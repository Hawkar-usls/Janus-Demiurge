"""FLOW R2.3: cost-aware reserve switching and bounded terminal release.
Offline advisory code only; no external calls or production authority.
"""
from fractions import Fraction as F
from tools.flow_r2_flight import NAMES,plan
from tools.flow_r22_adaptive import adaptive,envelope

def estimate(epoch,p,obs,history):
    known=[h for h in history if h["provider"]==p and h["status"]!="UNKNOWN"][-6:]
    weights=[F(1,2**min(8,(epoch-h["epoch"])//4)) for h in known]
    n=sum(w*h["size"] for w,h in zip(weights,known))
    u=sum(w*h["useful"] for w,h in zip(weights,known))
    rate=(1+u)/(2+n)
    # current cost, not old cost, prices predicted useful work.
    current=obs[p]["unit_cost"]
    last=F(known[-1]["useful"],known[-1]["size"]) if known else F(1,2)
    return rate/current,n,last/current

def homeostasis(epoch,obs,history,total,spent,horizon,*,terminal=True,cancelled=False):
    if type(cancelled) is not bool or type(terminal) is not bool:raise ValueError("flags")
    if cancelled:return None,dict(mode="STOP",cap=0,alternatives={})
    hard=envelope(epoch,horizon,total)
    if type(spent) is not int or not 0<=spent<=total or spent>hard:raise ValueError("spent")
    da,ra=adaptive(epoch,obs,history,total,spent,horizon)
    dl,rl=adaptive(epoch,obs,history,total,spent,horizon,linear=True)
    alternatives={"adaptive":da,"linear":dl}
    left=total-spent;steps=horizon-epoch
    cap=max(0,hard-spent)
    eligible=[]
    for p in NAMES:
        o=obs[p]
        if (o["availability"]!="OBSERVED" or o["quota"] is None or o["quota"]<1
                or not o["free_confirmed"] or not o["authorized"] or not o["drained"] or o["in_flight"]):
            continue
        rate,n,last=estimate(epoch,p,obs,history)
        unit=o["unit_cost"]
        sizes=[s for s in (1,2,4,8) if s<=o["quota"] and s*unit<=cap]
        if sizes:eligible.append((p,rate,n,last,unit,sizes))
    best=max(eligible,key=lambda c:(c[1],c[2],-c[4],c[0])) if eligible else None
    # React to recent cost changes without treating old reward/cost as a current price.
    cost_shift=any(h["cost"]//h["size"]!=obs[h["provider"]]["unit_cost"] for h in history[-4:] if h["status"]!="UNKNOWN")
    mode="ADAPTIVE";d=da;limit=ra["cap"]
    if dl and (cost_shift or (da is None and best and best[1]>=F(2,5) and best[2]>=2)):
        mode="LINEAR";d=dl;limit=rl["cap"]
    elif da and dl:
        ar,an,_=estimate(epoch,da["provider"],obs,history)
        lr,ln,_=estimate(epoch,dl["provider"],obs,history)
        if ln>=2 and lr>ar+F(1,10):
            mode="LINEAR";d=dl;limit=rl["cap"]
    # Terminal release only for verified, recent positive evidence; not use-it-or-lose-it.
    # A large wave needs effective sample >= 3 and last observed success.
    if terminal and best and steps<=12 and left>0:
        p,rate,n,last,unit,sizes=best
        pressure=left>=2*steps or steps<=4
        if pressure and n>=3 and rate>=F(1,4) and last>0:
            size=max(sizes)
            if d is None or size*rate*unit>=d["size"]*estimate(epoch,d["provider"],obs,history)[0]*obs[d["provider"]]["unit_cost"]:
                d=dict(provider=p,size=size,cost=size*unit,epoch=epoch,execution_permitted=False)
                mode="TERMINAL";limit=cap
    if d is not None:
        assert d["cost"]<=limit<=cap and d["cost"]<=left
    return d,dict(mode=mode,cap=limit,hard_ceiling=hard,remaining=left,cost_shift=cost_shift,
        alternatives=alternatives,estimate=str(best[1]) if best else None)

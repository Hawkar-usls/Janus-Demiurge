"""FLOW R2.2: bounded online reserve adaptation; shadow only."""
from fractions import Fraction as F
from tools.flow_r2_flight import NAMES,plan
from tools.flow_i0_wave import choose

PROFILES=("conserve","neutral","release")
def envelope(epoch,horizon,total):
    if any(type(x) is not int for x in (epoch,horizon,total)) or not 0<=epoch<horizon or total<0:
        raise ValueError("clock or budget")
    t=epoch+1
    # Even aggressive release leaves at least a quarter of budget at midpoint.
    return min(total,total*t*3//(2*horizon))

def reserve_policy(epoch,horizon,total,spent,history,observations,*,linear=False):
    upper=envelope(epoch,horizon,total)
    if type(spent) is not int or not 0<=spent<=total: raise ValueError("spent")
    normal=total*(epoch+1)//horizon
    known=[h for h in history if h["status"]!="UNKNOWN"]
    recent=known[-4:]
    past=known[-12:-4]
    def rate(rows):
        return F(sum(h["useful"] for h in rows),sum(h["cost"] for h in rows)) if rows else None
    fast=rate(recent); slow=rate(past)
    open_count=sum(o["availability"]=="OBSERVED" and type(o["quota"]) is int and o["quota"]>0
        and o["free_confirmed"] is True and o["authorized"] is True and o["drained"] is True and o["in_flight"]==0
        for o in observations.values())
    shift=fast-slow if fast is not None and slow is not None else None
    # Profiles are re-evaluated after every finalized receipt, not selected by future outcomes.
    profile="neutral"
    if not linear and epoch+1<horizon:
        if open_count<=1 or (len(recent)>=2 and fast<F(1,4)): profile="conserve"
        elif len(recent)>=3 and fast>=F(3,5) and (shift is None or shift>=F(1,10)): profile="release"
    # Conserve delays up to 1/3 of linear allowance; release advances at most 1/2.
    limit={"conserve":normal*2//3,"neutral":normal,"release":upper}[profile]
    if epoch+1>=horizon:limit=total
    return dict(profile=profile,cap=max(0,limit-spent),ceiling=limit,hard_ceiling=upper,
                recent_rate=str(fast) if fast is not None else None,
                change=str(shift) if shift is not None else None,eligible_observed=open_count)

def adaptive(epoch,obs,history,total,spent,horizon,*,linear=False,cancelled=False):
    if type(cancelled) is not bool:raise ValueError("cancelled")
    if cancelled:return None,{"profile":"stop","cap":0}
    upper=envelope(epoch,horizon,total)
    # Parent validates the operational fields and receipt chain even when reserve is exhausted.
    plan(epoch,obs,history,max(1,total-spent),group="flow")
    rp=reserve_policy(epoch,horizon,total,spent,history,obs,linear=linear)
    cap=rp["cap"]
    if cap==0:return None,rp
    cs=[]
    for p in NAMES:
        o=obs[p];q=o["quota"];unit=o["unit_cost"]
        past=[{k:v for k,v in h.items() if k!="provider"} for h in history if h["provider"]==p]
        st=dict(epoch=epoch,available=o["availability"],quota=None if q is None else min(q,cap//unit),
                free_confirmed=o["free_confirmed"],authorized=o["authorized"],cancelled=False,
                in_flight=o["in_flight"],drained=o["drained"])
        a=choose(st,past)
        if a["action"] not in ("PROBE","GLIDE"):continue
        known=[h for h in past if h["status"]!="UNKNOWN"][-6:]
        weights=[F(1,2**min(8,(epoch-h["epoch"])//5)) for h in known]
        n=sum(w*h["size"] for w,h in zip(weights,known))
        u=sum(w*h["useful"] for w,h in zip(weights,known))
        mean=(1+u)/(2+n)
        # Small uncertainty bonus, bounded and decays with verified exposure.
        bonus=F(1,3)/(1+n)
        score=(mean+bonus)/unit
        cs.append((p,a["suggested_batch"],score,n,unit,mean))
    if not cs:return None,rp
    p,size,score,n,unit,mean=max(cs,key=lambda c:(c[2],-c[4],c[0]))
    # Never spend a large wave on a poorly sampled resource.
    if n<2:size=1
    # Wait only when weak observed evidence and sufficiently long runway remain.
    if mean<F(1,5) and n>=3 and epoch<horizon-8 and cap<=3:return None,rp
    return dict(provider=p,size=size,cost=size*unit,epoch=epoch,execution_permitted=False),rp

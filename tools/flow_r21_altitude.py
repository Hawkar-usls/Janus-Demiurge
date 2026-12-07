"""FLOW R2.1: shadow budget pacing + recency-weighted decision policy.
No provider calls, production dispatch or native learning.
"""
from fractions import Fraction
from tools.flow_r2_flight import NAMES, plan
from tools.flow_i0_wave import choose

def allowance(epoch, horizon, total, spent):
    if any(type(v) is not int for v in (epoch,horizon,total,spent)) or not 0<=epoch<horizon or not 0<=spent<=total:
        raise ValueError("invalid pacing state")
    # Release only the cumulative linear budget; unused allowance carries.
    return max(0, total*(epoch+1)//horizon-spent)

def altitude(epoch, observations, history, total, spent, horizon, *, cancelled=False):
    if type(cancelled) is not bool: raise ValueError("cancelled")
    if cancelled: return None
    cap=allowance(epoch,horizon,total,spent)
    if cap==0: return None
    # Parent validates the complete receipt sequence and operational fields.
    plan(epoch,observations,history,cap,group="flow")
    candidates=[]
    for p in NAMES:
        o=observations[p]
        q=o["quota"]
        past=[{k:v for k,v in h.items() if k!="provider"} for h in history if h["provider"]==p]
        st=dict(epoch=epoch,available=o["availability"],quota=None if q is None else min(q,cap//o["unit_cost"]),
                free_confirmed=o["free_confirmed"],authorized=o["authorized"],cancelled=False,
                in_flight=o["in_flight"],drained=o["drained"])
        a=choose(st,past)
        if a["action"] not in ("PROBE","GLIDE"):continue
        known=[h for h in past if h["status"]!="UNKNOWN"]
        recent=known[-4:]
        unit=o["unit_cost"]
        # Blend discounted mean with last observation; stale evidence shrinks to prior.
        weight=[Fraction(1,2**min(8,(epoch-h["epoch"])//4)) for h in recent]
        num=sum(w*h["useful"] for w,h in zip(weight,recent))
        den=sum(w*h["size"] for w,h in zip(weight,recent))
        mean=(Fraction(1)+num)/(2+den)
        last=Fraction(recent[-1]["useful"],recent[-1]["size"]) if recent else Fraction(1,2)
        freshness=Fraction(1,2**min(8,(epoch-recent[-1]["epoch"])//4)) if recent else 0
        score=(mean*(1-freshness/2)+last*freshness/2)/unit
        size=a["suggested_batch"]
        candidates.append((p,size,score,known,unit))
    if not candidates:return None
    ranked=sorted(candidates,key=lambda c:(-c[2],c[4],c[0]))
    p,size,score,known,unit=ranked[0]
    # Small probes only for unmeasured or stale resources; no full-wave exploration.
    stale=[c for c in ranked if not c[3] or epoch-c[3][-1]["epoch"]>=12]
    if stale and epoch<horizon-4 and (not known or epoch%6==0 or score<Fraction(1,4)):
        p,_,_,_,unit=stale[0];size=1
    elif known and score<Fraction(1,8) and epoch<horizon-8 and cap<4:
        return None  # conserve altitude under weak recent utility
    return {"provider":p,"size":size,"cost":size*unit,"epoch":epoch,"execution_permitted":False}

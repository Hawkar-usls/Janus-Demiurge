"""FLOW R2: offline computational flight; no provider invocation."""
from fractions import Fraction
from tools.flow_i0_wave import choose, digest
from tools.key_r25_resource_memory import reserve_transition, PROVIDERS

GROUPS=("fixed","forecast","reactive","flow")
NAMES=tuple(sorted(PROVIDERS))

def plan(epoch, observations, history, budget, *, group="flow", cancelled=False):
    if group not in GROUPS or type(epoch) is not int or epoch<0 or type(budget) is not int or budget<0 or type(cancelled) is not bool:
        raise ValueError("invalid controls")
    if cancelled or budget==0:
        return None
    if set(observations)!=set(NAMES):
        raise ValueError("provider catalog")
    if not isinstance(history,list) or len(history)>64:
        raise ValueError("bounded history")
    previous=-1
    seen=set()
    for h in history:
        if set(h)!={"epoch","provider","size","cost","useful","status","receipt_sha256"} or type(h["epoch"]) is not int or not previous<h["epoch"]<epoch or h["provider"] not in NAMES:
            raise ValueError("history binding")
        if h["receipt_sha256"] in seen or h["receipt_sha256"]!=digest({k:v for k,v in h.items() if k!="receipt_sha256"}):
            raise ValueError("history replay")
        previous=h["epoch"]; seen.add(h["receipt_sha256"])
    candidates=[]
    for p in NAMES:
        o=observations[p]
        if set(o)!={"availability","quota","unit_cost","free_confirmed","authorized","drained","in_flight"}:
            raise ValueError("observation fields")
        if type(o["unit_cost"]) is not int or o["unit_cost"]<1:
            raise ValueError("unit cost")
        q=o["quota"]
        if q is not None and (type(q) is not int or q<0):
            raise ValueError("quota")
        if o["availability"]!="OBSERVED" and q is not None:
            raise ValueError("unknown quota")
        past=[{k:v for k,v in h.items() if k!="provider"} for h in history if h["provider"]==p]
        st=dict(epoch=epoch,available=o["availability"],quota=None if q is None else min(q,budget//o["unit_cost"]),
                free_confirmed=o["free_confirmed"],authorized=o["authorized"],cancelled=cancelled,
                in_flight=o["in_flight"],drained=o["drained"])
        a=choose(st,past)
        if a["action"] not in ("PROBE","GLIDE"): continue
        size=a["suggested_batch"]; cost=size*o["unit_cost"]
        candidates.append((p,size,cost,past))
    if not candidates:return None
    def value(c):
        p,size,cost,past=c
        known=[h for h in past if h["status"]!="UNKNOWN"]
        if group=="forecast":
            return Fraction(known[-1]["useful"],known[-1]["cost"]) if known else Fraction(1,2)
        if group=="reactive":
            return Fraction(1 if not known or known[-1]["useful"]>0 else 0,cost)
        recent=known[-6:]
        return Fraction(1+sum(h["useful"] for h in recent),2+sum(h["cost"] for h in recent))
    if group=="fixed":
        selected=candidates[0]
    elif group=="flow":
        untried=[c for c in candidates if not c[3]]
        if untried:selected=min(untried,key=lambda c:(c[2],c[0]))
        elif epoch%7==0:selected=candidates[(epoch//7)%len(candidates)]
        else:selected=max(candidates,key=lambda c:(value(c),-c[2],c[0]))
    else:selected=max(candidates,key=lambda c:(value(c),-c[2],c[0]))
    p,size,cost,_=selected
    return {"provider":p,"size":size,"cost":cost,"epoch":epoch,"execution_permitted":False}

def reserve_shadow(state, decision, task, observations, budget, *, cancelled=False):
    """Pure KEY/ROWAN transition; no CAS write, no actual quota authority."""
    if cancelled or type(cancelled) is not bool or type(budget) is not int or budget<0:
        raise ValueError("stopped")
    if set(decision)!={"provider","size","cost","epoch","execution_permitted"} or decision["execution_permitted"] is not False:
        raise ValueError("advisory decision only")
    p=decision["provider"]; s=decision["size"]; c=decision["cost"]
    if p not in NAMES or type(s) is not int or s not in (1,2,4,8) or type(c) is not int:
        raise ValueError("decision")
    o=observations[p]
    if (o["availability"]!="OBSERVED" or o["free_confirmed"] is not True or o["authorized"] is not True
            or o["drained"] is not True or o["in_flight"]!=0 or type(o["quota"]) is not int or o["quota"]<s
            or type(o["unit_cost"]) is not int or o["unit_cost"]<1 or c!=s*o["unit_cost"] or c>budget):
        raise ValueError("resource changed")
    return reserve_transition(state,task,{p:c})

def feedback(decision, useful, status):
    if status not in ("FINALIZED","FAILED","UNKNOWN") or (status=="UNKNOWN" and useful is not None) or (status!="UNKNOWN" and (type(useful) is not int or not 0<=useful<=decision["size"])) or (status=="FAILED" and useful!=0):
        raise ValueError("feedback")
    h={k:decision[k] for k in ("epoch","provider","size","cost")}
    h.update(useful=useful,status=status)
    return dict(h,receipt_sha256=digest(h))

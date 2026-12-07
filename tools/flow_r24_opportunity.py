"""R2.4: explicit shadow resource value, opportunity comparison and bounded learning."""
from fractions import Fraction as F
from tools.flow_r2_flight import NAMES
from tools.flow_r22_adaptive import adaptive,envelope
from tools.flow_r23_homeostasis import homeostasis

PRICES=(F(1,4),F(1,2),F(3,4))

def evidence(epoch,p,obs,history):
    rows=[h for h in history if h["provider"]==p and h["status"]!="UNKNOWN"][-8:]
    weights=[F(1,2**min(8,(epoch-h["epoch"])//4)) for h in rows]
    n=sum(w*h["size"] for w,h in zip(weights,rows))
    u=sum(w*h["useful"] for w,h in zip(weights,rows))
    rate=(1+u)/(2+n)
    last=F(rows[-1]["useful"],rows[-1]["size"]) if rows else None
    # Recent observed shift, not an inferred latent regime.
    prior=rows[-5:-1]
    old=F(sum(h["useful"] for h in prior),sum(h["size"] for h in prior)) if prior else None
    change=last-old if last is not None and old is not None else None
    if change is not None and abs(change)>=F(1,3):
        rate=(rate+last)/2
    return rate,n,change

def opportunity(epoch,obs,history,total,spent,horizon,*,price=F(1,2),zero_price=False,cancelled=False):
    if type(cancelled) is not bool or type(zero_price) is not bool or price not in PRICES:
        raise ValueError("control")
    if cancelled:return None,dict(mode="STOP",cap=0,alternatives=[])
    hard=envelope(epoch,horizon,total)
    if type(spent) is not int or not 0<=spent<=hard:raise ValueError("spent")
    # Existing R2.3 / R2.2 gates validate inputs and history.
    dh,rh=homeostasis(epoch,obs,history,total,spent,horizon)
    da,ra=adaptive(epoch,obs,history,total,spent,horizon)
    dl,rl=adaptive(epoch,obs,history,total,spent,horizon,linear=True)
    cap=hard-spent;steps=horizon-epoch
    if not cap:return None,dict(mode="WAIT",cap=0,alternatives=[])
    rates={p:evidence(epoch,p,obs,history) for p in NAMES}
    eligible=[p for p in NAMES if obs[p]["availability"]=="OBSERVED" and obs[p]["quota"] is not None and obs[p]["quota"]>0 and obs[p]["free_confirmed"] is True and obs[p]["authorized"] is True and obs[p]["drained"] is True and obs[p]["in_flight"]==0]
    # Value of saved resources is external task policy, not an inferred real price.
    # The online alternative-value estimate is bounded and decreases near deadline.
    measured=[rates[p][0]/obs[p]["unit_cost"] for p in eligible if rates[p][1]>=2]
    best_rate=max(measured,default=F(0))
    continuation=best_rate*F(min(steps-1,12),12)*F(3,4)
    shadow=F(0) if zero_price else max(price,continuation)
    options=[(None,"WAIT",F(0),F(0),F(0))]
    seen=set()
    def add(d,label):
        if not d:return
        p,s,c=d["provider"],d["size"],d["cost"]
        if p not in eligible or c>cap or c>total-spent or s>obs[p]["quota"] or c!=s*obs[p]["unit_cost"]:raise ValueError("inadmissible candidate")
        key=(p,s)
        if key in seen:return
        seen.add(key)
        rate,n,change=rates[p]
        # Diminishing exploration value, restricted to one-unit probes.
        info=F(1,4)/(1+n) if s==1 and steps>8 else F(0)
        if s>1 and n<2:return
        gain=s*rate
        net=gain-shadow*c+info
        options.append((d,label,net,gain,info))
    add(da,"ADAPTIVE");add(dl,"LINEAR");add(dh,"HOMEOSTASIS")
    for p in eligible:
        unit=obs[p]["unit_cost"];rate,n,_=rates[p]
        for s in (1,2,4,8):
            if s>obs[p]["quota"] or s*unit>cap:continue
            # Expanded waves only on measured resources and within parent hard ceiling.
            add(dict(provider=p,size=s,cost=s*unit,epoch=epoch,execution_permitted=False),"PROBE" if s==1 and n<2 else "DIRECT")
    selected=max(options,key=lambda x:(x[2],-(x[0]["cost"] if x[0] else 0)))
    d,mode,net,gain,info=selected
    return d,dict(mode=mode,cap=cap,shadow_price=str(shadow),continuation_proxy=str(continuation),
        net_estimate=str(net),expected_useful=str(gain),information_bonus=str(info),
        wind={p:{"rate":str(rates[p][0]),"effective_exposure":str(rates[p][1]),"change":None if rates[p][2] is None else str(rates[p][2])} for p in NAMES},
        alternatives=[dict(decision=x[0],policy=x[1],net=str(x[2])) for x in options])

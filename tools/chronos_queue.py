"""Real paired dispatch evidence, carried only in sealed BE_MY_BABY state."""
from itertools import combinations

from tools.essence_v23_continuous_pulse import iso, MAX_DISPATCHES_PER_PULSE

WINDOW = 12
TTL = 30*86400


def estimates(state, now):
    timing=state.get("timing",{})
    pending=timing.get("pending")
    track=state.get("timeline",[])
    if not pending or len(track)!=39 or not (track[-1]["id"]==pending["after"]==state["cursor"]):
        return None
    if not 0 <= (now-iso(track[-1]["finished"])).total_seconds() <= 86400:
        return None
    return [state["forecast"][state["method"]],pending[pending["method"]]]


def confirm(history):
    # Policy thresholds, not a claim of statistical independence.
    if len(history)!=WINDOW:
        return "HOLD_SUPPORT"
    if len({i for x in history for i in x["ids"]})!=2*WINDOW:
        return "HOLD_DUPLICATE"
    if sum(x["gain"]>0 for x in history)<10:
        return "HOLD_WINS"
    for block in (history[:6],history[6:]):
        if sum(x["gain"] for x in block)<=0:
            return "HOLD_DRIFT"
    if sum(x["gain"] for x in history)<.05*sum(x["base"] for x in history):
        return "HOLD_MARGIN"
    return "PASS"


def route(order, rows, state, parent, cutoff):
    now=iso(cutoff)
    previous=parent["state"] if parent else {}
    sealed=iso(parent["sealed_at"]) if parent else None
    forecasts={k:estimates(v,now) for k,v in state.items()}
    for name,s in state.items():
        s["r34"]={"forecast":forecasts[name],"pairs":{}}
    counts={}
    for a,b in combinations(sorted(state),2):
        key=a+"/"+b
        old=[previous.get(k,{}).get("r34",{}) for k in (a,b)]
        history=[x for x in old[0].get("pairs",{}).get(b,[])
                 if 0 <= (now-iso(x["end"])).total_seconds() <= TTL]
        fresh=[[s for s in rows.get(k,{}).get("samples",[]) if s["id"] in state[k]["added"]]
               for k in (a,b)]
        if any(s["outcome"]!="success" for group in fresh for s in group):
            history=[]
        elif all(x.get("forecast") for x in old) and all(len(x)==1 for x in fresh):
            x,y=[group[0] for group in fresh]
            starts=[iso(s["created"]) for s in (x,y)]
            ends=[iso(s["finished"]) for s in (x,y)]
            base,trial=zip(*(o["forecast"] for o in old))
            if (base[0]-base[1])*(trial[0]-trial[1])<0 and (
                x["id"]!=y["id"] and sealed<min(starts) and max(ends)<=now and
                (max(starts)-min(starts)).total_seconds()<=1800 and
                (max(starts)-iso(parent["cutoff"])).total_seconds()<=86400 and
                all(0 < (end-start).total_seconds()==s["seconds"]
                    for start,end,s in zip(starts,ends,(x,y)))):
                durations=[x["seconds"],y["seconds"]]
                cost=durations[int(base[1]<base[0])]
                history.append(dict(ids=[x["id"],y["id"]],end=max(ends).isoformat(),
                                    receipt=parent["receipt_sha256"],base=cost,
                                    gain=cost-durations[int(trial[1]<trial[0])]))
        history=history[-WINDOW:]
        state[a]["r34"]["pairs"][b]=history
        counts[key]=[len(history),confirm(history)]
    # At most one adjacent exchange. Preserve tier, debt, cold starts and Cortex.
    ranked=list(order)
    applied=None
    for i in range(min(len(order)-1,MAX_DISPATCHES_PER_PULSE)):
        a,b=order[i:i+2]
        key="/".join(sorted((a,b)))
        if ("memory_cortex_intake" in (a,b) or rows[a]["tier"]!=2 or rows[b]["tier"]!=2
                or state[a]["deferred"]!=state[b]["deferred"] or counts[key][1]!="PASS"):
            continue
        x,y=forecasts[a],forecasts[b]
        if x and y and x[0]<y[0] and x[1]>y[1]:
            ranked[i:i+2]=[b,a]
            applied=key
            break
    return dict(schema="chronos.queue.r34",baseline=order,order=ranked,
                pairs=counts,applied=applied,metric="shorter_observed_dispatch_duration",
                speedup_proven=False)

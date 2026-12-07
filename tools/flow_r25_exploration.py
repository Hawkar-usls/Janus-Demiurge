"""FLOW R2.5: bounded curiosity reserve, no authority or external calls."""
from fractions import Fraction as F
from tools.flow_r2_flight import NAMES
from tools.flow_r22_adaptive import envelope
from tools.flow_r24_opportunity import opportunity,evidence,PRICES

def explore(epoch,obs,history,total,spent,horizon,probe_receipts,*,price=F(1,2),enabled=True,cancelled=False):
    if type(cancelled) is not bool or type(enabled) is not bool or price not in PRICES:raise ValueError("controls")
    if cancelled:return None,dict(mode="STOP",cap=0,probe_spent=0)
    hard=envelope(epoch,horizon,total)
    if type(spent) is not int or not 0<=spent<=hard:raise ValueError("spent")
    # Parent validates receipt chain and current operational observations.
    d,r=opportunity(epoch,obs,history,total,spent,horizon,price=price)
    if sum(h["cost"] for h in history)!=spent:raise ValueError("spent receipt mismatch")
    if not isinstance(probe_receipts,list) or len(set(probe_receipts))!=len(probe_receipts):raise ValueError("probe ledger")
    by_id={h["receipt_sha256"]:h for h in history}
    if any(x not in by_id or by_id[x]["size"]!=1 for x in probe_receipts):raise ValueError("probe binding")
    probes=sum(by_id[x]["cost"] for x in probe_receipts)
    reserve=total*15//100 if enabled else 0
    if probes>reserve:raise ValueError("curiosity budget")
    cap=hard-spent
    eligible=[p for p in NAMES if obs[p]["availability"]=="OBSERVED" and obs[p]["quota"] is not None and obs[p]["quota"]>0 and obs[p]["free_confirmed"] is True and obs[p]["authorized"] is True and obs[p]["drained"] is True and obs[p]["in_flight"]==0]
    # Preserve unspent curiosity allowance until the last four steps.
    exploit_cap=min(cap,max(0,total-spent-(reserve-probes))) if horizon-epoch>4 else cap
    if d and d["cost"]>exploit_cap:
        alternatives=[x for x in r.get("alternatives",[]) if x["decision"] and x["decision"]["cost"]<=exploit_cap and F(x["net"])>0]
        d=max(alternatives,key=lambda x:(F(x["net"]),-x["decision"]["cost"]))["decision"] if alternatives else None
    last=history[-1]["epoch"] if history else -4
    gap=epoch-last
    mode="FLY" if d else "WAIT"
    reason="positive_estimate" if d else "no_positive_action"
    if not eligible:mode="BLOCKED";reason="no_authorized_observed_resource"
    elif not cap:mode="BLOCKED";reason="hard_budget_gate"
    elif not d and enabled and gap>=4 and horizon-epoch>=2:
        candidates=[]
        for p in eligible:
            cost=obs[p]["unit_cost"]
            if cost>cap or cost>reserve-probes:continue
            past=[h for h in history if h["provider"]==p]
            last_p=past[-1]["epoch"] if past else -100
            if epoch-last_p<4:continue
            rate,n,change=evidence(epoch,p,obs,history)
            # Probe stale or poorly sampled options; favor lower current cost.
            candidates.append((p,cost,n,last_p))
        if candidates:
            p,cost,n,last_p=min(candidates,key=lambda x:(x[2],x[1],x[3],x[0]))
            d=dict(provider=p,size=1,cost=cost,epoch=epoch,execution_permitted=False)
            mode="CURIOSITY";reason="bounded_evidence_refresh"
        elif probes>=reserve:reason="curiosity_exhausted"
        else:reason="no_affordable_stale_probe"
    if d:
        assert d["cost"]<=cap and d["cost"]<=total-spent
        if mode=="CURIOSITY":assert probes+d["cost"]<=reserve
        else:assert d["cost"]<=exploit_cap
    return d,dict(mode=mode,reason=reason,cap=cap,exploit_cap=exploit_cap,probe_spent=probes,probe_budget=reserve,
        evidence_age=gap,eligible=eligible,opportunity=r)

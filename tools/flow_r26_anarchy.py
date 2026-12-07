"""R2.6 shadow coupling to exact ANARCHY R1 evaluator; no actuator."""
from fractions import Fraction as F
from tools.anarchy_r1_shadow import Snapshot,Observation,evaluate
from tools.flow_r25_exploration import explore
from tools.flow_r24_opportunity import evidence,opportunity,PRICES
from tools.flow_r22_adaptive import envelope
from tools.flow_r2_flight import NAMES
from tools.flow_i0_wave import digest

def sense(previous,epoch,events):
    if set(events)!=set(NAMES):raise ValueError("inventory")
    rows=[]
    for p,x in events.items():
        if set(x)!={"state","verified","receipt"} or type(x["verified"]) is not bool:raise ValueError("event")
        # Verified is a synthetic fixture assertion, not authenticated live evidence.
        rows.append(Observation(p,x["state"],x["receipt"],x["verified"]))
    s,r=evaluate(previous,epoch,rows,free_budget=0)
    accepted=set(r["accepted_receipts"])
    # Only current accepted operational impairment can restrict advice. Historical debt
    # and unknown observations cannot independently block exploration.
    restricted=sorted(p for p,x in events.items() if x["verified"] and x["receipt"] in accepted
        and x["state"] in ("IMPAIRED","CRITICAL"))
    return s,r,restricted

def curiosity(epoch,obs,history,total,spent,horizon,probe_receipts,*,price=F(1,2),restricted=(),adaptive=True,cancelled=False):
    if type(cancelled) is not bool or type(adaptive) is not bool or price not in PRICES:raise ValueError("control")
    if cancelled:return None,dict(mode="STOP",cap=0,probe_budget=0)
    if not set(restricted)<=set(NAMES):raise ValueError("scope")
    effective={p:dict(o) for p,o in obs.items()}
    for p in restricted:effective[p]["authorized"]=False
    # Reuse R2.5 validation, protected reserve, and candidate logic.
    d,r=explore(epoch,effective,history,total,spent,horizon,probe_receipts,price=price)
    if not adaptive:return d,r
    by_id={h["receipt_sha256"]:h for h in history}
    probes=[by_id[x] for x in probe_receipts]
    known=[h for h in probes if h["status"]!="UNKNOWN"]
    # Negative outcomes change only exploration pacing, never ANARCHY debt.
    recent=known[-4:]
    fail_streak=0
    for h in reversed(recent):
        if h["useful"]!=0:break
        fail_streak+=1
    cooldown=4+2*fail_streak
    # Preserve late discovery capacity; release it progressively.
    cap=total*15//100
    early=cap//2
    dynamic=min(cap,early+(cap-early)*max(0,2*(epoch+1)-horizon)//horizon)
    used=sum(h["cost"] for h in probes)
    if d and r["mode"]=="CURIOSITY":
        if r["evidence_age"]<cooldown or used+d["cost"]>dynamic:
            d=None;r=dict(r,mode="WAIT",reason="adaptive_probe_pacing")
    return d,dict(r,adaptive_probe_cap=dynamic,cooldown=cooldown,probe_failure_streak=fail_streak,
        restricted=list(restricted),authority=False)

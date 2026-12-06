"""BEACON-style bounded adaptive planner. No model training or mutation authority."""
import argparse,hashlib,json,math,os,re,time,urllib.request
from pathlib import Path
SCHEMA="janus.evolution.scheduler.v1"
REG="https://api.github.com/repos/Hawkar-usls/janus-meta-registry"
MIN=900
MAX=14400
MAX_ATTEMPTS=2
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def seal(x):return {**x,"sha256":sha(x)}
def verify(x):return isinstance(x,dict) and x.get("schema")==SCHEMA and x.get("sha256")==sha({k:v for k,v in x.items() if k!="sha256"})
def fresh():return {"schema":SCHEMA,"seen":{},"pending":{},"interval_ema":3600.,"last_arrival":None,"idle_polls":0,"next_due":0,"attempts":{},"history":[]}
def decide(old,observed,identity,now,terminal=None,force=False):
    if old and not verify(old):raise ValueError("STATE_CORRUPT")
    s={k:v for k,v in old.items() if k!="sha256"} if old else fresh()
    if not re.fullmatch("[0-9a-f]{64}",identity):raise ValueError("IDENTITY")
    if len(observed)>4096 or any(not re.fullmatch("[0-9a-f]{40}",v) for v in observed.values()):raise ValueError("OBSERVATION_BOUND")
    if now<s.get("last_check",0):raise ValueError("CLOCK_REGRESSION")
    seen=s["seen"];changes={k:v for k,v in observed.items() if seen.get(k)!=v}
    pending=s["pending"].copy()
    for k,v in changes.items():pending[k]={"blob":v,"first_seen":now,"status":"UNCLASSIFIED_REQUIRES_TYPED_INTAKE"}
    # A disappearing item is not erased or interpreted as a successful admission.
    for k in set(pending)-set(observed):pending[k]={**pending[k],"status":"SOURCE_NOT_CURRENTLY_VISIBLE"}
    if changes:
        last=s["last_arrival"]
        if last is not None:
            delta=max(MIN,min(MAX,now-last))
            s["interval_ema"]=.7*s["interval_ema"]+.3*delta
        s["last_arrival"]=now;s["idle_polls"]=0
    else:s["idle_polls"]=min(8,s["idle_polls"]+1)
    backlog=sum(v["status"]=="UNCLASSIFIED_REQUIRES_TYPED_INTAKE" for v in pending.values())
    # Existing R1.1 supports exactly one pinned candidate. Do not confuse new
    # registry reports with eligible executable updates.
    attempts=s["attempts"].copy();entry=attempts.get(identity,{"count":0,"run":None,"last":0,"terminal":None}).copy()
    if terminal and entry["run"]==terminal.get("run") and terminal.get("status") in ("ADMITTED_SCOPED","HOLD_SELECTIVE_GATE","HOLD_REBASE_REQUIRED"):
        entry["terminal"]=terminal["status"]
    eligible=entry["terminal"] is None and entry["count"]<MAX_ATTEMPTS
    cooldown=MIN if entry["count"]==0 else 3600
    audit=eligible and (entry["count"]==0 or now-entry["last"]>=cooldown)
    reason="NEW_SUPPORTED_IDENTITY" if audit and not entry["count"] else "BOUNDED_RETRY" if audit else "TERMINAL_ALREADY_EVALUATED" if entry["terminal"] else "RETRY_BUDGET_EXHAUSTED" if not eligible else "COOLDOWN"
    if force and not audit:reason="MANUAL_CHECK_"+reason
    if audit:
        entry.update(count=entry["count"]+1,last=now,run=os.environ.get("GITHUB_RUN_ID","fixture"))
    attempts[identity]=entry
    if len(attempts)>256:raise ValueError("ATTEMPT_LEDGER_CAP_REQUIRES_ARCHIVE")
    interval=max(MIN,min(MAX,int(s["interval_ema"]*.5*(1+min(s["idle_polls"],4)))))
    if changes and len(changes)>=3:interval=MIN
    # Unclassified backlog is a recovery signal, not automatic execution.
    predicted=(s["last_arrival"] or now)+int(s["interval_ema"])
    if s["last_arrival"] and predicted>now:interval=min(interval,max(MIN,predicted-now))
    if audit or (eligible and not entry["terminal"]):interval=min(interval,3600)
    interval=int(math.ceil(interval/MIN)*MIN)
    decision={"at":now,"identity":identity,"observed_changes":len(changes),"unclassified_backlog":backlog,"audit":audit,"reason":reason,"next_due":now+interval,"interval_seconds":interval,"predicted_arrival":predicted,"run":entry["run"]}
    s.update(seen=observed,pending=pending,attempts=attempts,last_check=now,next_due=decision["next_due"],history=(s["history"]+[decision])[-128:])
    return seal(s),decision
def request(url):
    # Fixed GitHub endpoint; no URLs from registry data.
    req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+os.environ["GH_TOKEN"],"User-Agent":"janus-evolution-planner"})
    with urllib.request.urlopen(req,timeout=20) as r:raw=r.read(4000001)
    if len(raw)>4000000:raise ValueError("API_BOUND")
    return json.loads(raw)
def observe():
    root=request(REG+"/git/trees/main")
    if root.get("truncated"):raise ValueError("TREE_TRUNCATED")
    d=next(x for x in root["tree"] if x["path"]=="data" and x["type"]=="tree")["sha"]
    if not re.fullmatch("[0-9a-f]{40}",d):raise ValueError("TREE_SHA")
    tree=request(REG+"/git/trees/"+d)
    if tree.get("truncated"):raise ValueError("TREE_TRUNCATED")
    return {x["path"]:x["sha"] for x in tree["tree"] if x["type"]=="blob" and re.fullmatch(r"[A-Za-z0-9_.-]*EXAM[A-Za-z0-9_.-]*\.json",x["path"],re.I)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--state",type=Path,required=True);p.add_argument("--identity",required=True);p.add_argument("--terminal",type=Path);p.add_argument("--force",action="store_true");a=p.parse_args()
    old=json.loads(a.state.read_text()) if a.state.exists() else None
    if old and not verify(old):raise ValueError("STATE_CORRUPT")
    now=int(time.time())
    if old and now<old["next_due"] and not a.force and a.identity in old["attempts"]:
        print("EVOLUTION_PLANNER=NOT_DUE");print("audit=false",file=open(os.environ["GITHUB_OUTPUT"],"a"));return
    terminal=json.loads(a.terminal.read_text()) if a.terminal and a.terminal.exists() else None
    s,d=decide(old,observe(),a.identity,now,terminal,a.force)
    a.state.parent.mkdir(parents=True,exist_ok=True)
    temp=a.state.with_suffix(".tmp");temp.write_bytes(canonical(s)+b"\n");os.replace(temp,a.state)
    print("EVOLUTION_PLANNER="+canonical(d).decode())
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:print("audit="+str(d["audit"]).lower(),file=f)
if __name__=="__main__":main()

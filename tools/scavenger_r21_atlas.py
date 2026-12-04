"""SCAVENGER R2.1: offline resource atlas and shared-bucket quota planner.
No credential discovery or network execution. Trusted operator/evaluator must
authenticate policy and quota evidence outside this module. SQLite coordinates
only workers sharing the same database, not independent Actions runners.
"""
import json, sqlite3, re, math
from pathlib import Path

class Hold(RuntimeError): pass
IDENT=re.compile(r"[A-Za-z0-9_.:/@-]{1,160}")
SHA=re.compile(r"[a-f0-9]{64}")

def ident(v):
    if not isinstance(v,str) or not IDENT.fullmatch(v):raise Hold("invalid identifier")
    return v

def integer(v,minimum=0):
    if type(v) is not int or v<minimum:raise Hold("invalid integer")
    return v

def digest(v):
    if not isinstance(v,str) or not SHA.fullmatch(v):raise Hold("invalid evidence hash")
    return v

def atlas_diff(old,new):
    """Propose additions/removals; never auto-admit discovered entries."""
    def entries(doc):
        return {(g["name"],r["label"]): (r.get("reported_rpm"),r.get("reported_rpd"),r.get("reported_tpm"),r["url"])
                for g in doc["groups"] for r in g["rows"]}
    a,b=entries(old),entries(new)
    return {"added":sorted(b.keys()-a.keys()),"removed":sorted(a.keys()-b.keys()),
            "changed":sorted(k for k in a.keys()&b.keys() if a[k]!=b[k]),
            "admission":"HOLD_REVIEW_REQUIRED"}

class QuotaLedger:
    def __init__(self,path):
        self.path=str(path)
        if not self.path or self.path==":memory:":raise Hold("persistent path required")
        with sqlite3.connect(self.path,timeout=10) as c:
            c.execute("CREATE TABLE IF NOT EXISTS buckets (id TEXT PRIMARY KEY, remaining INTEGER NOT NULL, observed INTEGER NOT NULL, expiry INTEGER NOT NULL, reset INTEGER NOT NULL, evidence TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS reservations (id TEXT PRIMARY KEY, costs TEXT NOT NULL)")
    def observe(self,bucket,remaining,observed,expiry,reset,evidence,*,reviewed=False):
        # An authenticated caller must attest; this is not provider authentication.
        if reviewed is not True:raise Hold("unreviewed quota")
        ident(bucket);digest(evidence)
        for x in (remaining,observed,expiry,reset):integer(x)
        if not observed<expiry<=reset:raise Hold("invalid quota interval")
        with sqlite3.connect(self.path,timeout=10) as c:
            c.execute("BEGIN IMMEDIATE")
            old=c.execute("SELECT remaining,observed,reset FROM buckets WHERE id=?",(bucket,)).fetchone()
            if old:
                if observed<=old[1] or reset<old[2]:raise Hold("stale observation")
                if observed<old[2]:
                    if reset!=old[2]:raise Hold("cycle change before reset")
                    # Provider telemetry can lag reservations. Never replenish mid-cycle.
                    remaining=min(remaining,old[0])
            c.execute("INSERT OR REPLACE INTO buckets VALUES (?,?,?,?,?,?)",(bucket,remaining,observed,expiry,reset,evidence))
    def inspect(self,bucket,now):
        integer(now);ident(bucket)
        with sqlite3.connect(self.path,timeout=10) as c:
            row=c.execute("SELECT remaining,observed,expiry,reset FROM buckets WHERE id=?",(bucket,)).fetchone()
        if not row:return {"status":"UNKNOWN","remaining":None,"refresh_at":None}
        r,o,e,t=row
        return {"status":"FRESH" if o<=now<e else "REFRESH_REQUIRED","remaining":r if o<=now<e else None,"refresh_at":t if r==0 or now>=e else None}
    def reserve(self,request_id,costs,now):
        ident(request_id);integer(now)
        if not isinstance(costs,dict) or not costs:raise Hold("no quota mapping")
        for k,v in costs.items():ident(k);integer(v,1)
        with sqlite3.connect(self.path,timeout=10) as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT 1 FROM reservations WHERE id=?",(request_id,)).fetchone():raise Hold("duplicate reservation")
            for k,v in costs.items():
                r=c.execute("UPDATE buckets SET remaining=remaining-? WHERE id=? AND remaining>=? AND observed<=? AND expiry>?",(v,k,v,now,now))
                if r.rowcount!=1:raise Hold("quota exhausted or stale")
            c.execute("INSERT INTO reservations VALUES (?,?)",(request_id,json.dumps(costs,sort_keys=True)))
        return {"reservation":request_id,"costs":costs,"execution_authority":False}

def choose(routes,ledger,now,*,baseline_pass,public_input):
    """A ranked plan only; policy and utility must be reviewed and current."""
    integer(now)
    if type(baseline_pass) is not bool:raise Hold("baseline verdict required")
    if baseline_pass:return {"status":"LOCAL_SUFFICIENT"}
    if public_input is not True:return {"status":"HOLD_PRIVATE"}
    ready=[];refresh=[]
    for r in routes:
        if r.get("provider","").lower()=="groq":continue
        if not all(r.get(k) is True for k in ("owner_authorized","terms_reviewed","nonbillable_verified","utility_reviewed")):continue
        if r.get("paid_fallback") is not False:continue
        if type(r.get("terms_until")) is not int or now>=r["terms_until"]:continue
        if not isinstance(r.get("terms_evidence"),str) or not SHA.fullmatch(r["terms_evidence"]):continue
        u=r.get("utility")
        if type(u) not in (int,float) or not math.isfinite(u) or u<=0:continue
        costs=r.get("costs")
        if not isinstance(costs,dict) or not costs:continue
        for k,v in costs.items():ident(k);integer(v,1)
        states=[(ledger.inspect(k,now),v) for k,v in costs.items()]
        if any(s["status"]!="FRESH" or s["remaining"]<v for s,v in states):
            refresh.extend(s["refresh_at"] for s,v in states if s["refresh_at"] is not None)
            continue
        ready.append((u,ident(r["route"]),costs))
    if not ready:return {"status":"HIBERNATE_REVIEW","refresh_hint":min(refresh) if refresh else None,"auto_refill":False}
    _,route,costs=max(ready,key=lambda x:(x[0],x[1]))
    return {"status":"SHADOW_PLAN","route":route,"costs":costs,"execution_authority":False}

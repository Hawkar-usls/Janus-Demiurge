"""MIT-inspired research documentation convention; no MIT affiliation implied."""
from datetime import datetime, timezone, timedelta
import re
BEGIN=b"<!-- JANUS-RUN-STATUS:BEGIN -->"
END=b"<!-- JANUS-RUN-STATUS:END -->"
SAFE=re.compile(r"[A-Za-z0-9_.-]+")
PRIMARY={"Hawkar-usls/Janus-Demiurge":"janus-demiurge-conductor.yml"}
def render(repo, runs, now=None, default_branch="main"):
    now=now or datetime.now(timezone.utc)
    primary=PRIMARY.get(repo)
    valid=[]
    for r in runs:
        if not isinstance(r,dict) or type(r.get("id")) is not int or r["id"]<=0:continue
        p=str(r.get("path","")).removeprefix(".github/workflows/")
        if r.get("head_branch")!=default_branch or not SAFE.fullmatch(p) or (primary and p!=primary) or r.get("event") not in ("schedule","workflow_dispatch","push","repository_dispatch","workflow_run"):continue
        try:
            t=datetime.fromisoformat(r["updated_at"].replace("Z","+00:00"))
            if t.tzinfo is None or t>now:continue
        except (ValueError,TypeError,KeyError,AttributeError):continue
        if r.get("status") not in ("queued","pending","waiting","requested","in_progress","completed"):continue
        if r.get("status")=="completed" and r.get("conclusion") not in ("success","failure","cancelled","timed_out","skipped","neutral","action_required"):continue
        valid.append((t,r["id"],p,r))
    best=max(valid,key=lambda x:(x[0],x[1]),default=None)
    lines=["## Operational status","", "| Metric | Last observed state |","|---|---|"]
    if best:
        t,rid,p,r=best
        state=r["conclusion"].upper() if r["status"]=="completed" else r["status"].upper()
        stale=t<now-timedelta(hours=48)
        lines += ["| Execution observation | "+("STALE — "+state if stale else state)+" |",
                  "| Last status update (UTC) | "+t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")+" |",
                  "| Last status update (Kyiv) | "+kyiv(t)+" |",
                  "| Source | ["+p+" · run "+str(rid)+"](https://github.com/"+repo+"/actions/runs/"+str(rid)+") |",
                  "| Scope | "+("Designated primary workflow" if primary else "Latest eligible repository workflow; primary organ launch not designated")+" |"]
    else:
        lines += ["| Execution observation | UNKNOWN |","| Last status update (UTC) | UNKNOWN |","| Last status update (Kyiv) | UNKNOWN |","| Source | No eligible observed run |","| Scope | "+("Designated primary workflow" if primary else "Primary organ launch not designated")+" |"]
    if primary:
        lines += ["| GitHub workflow badge | [![Workflow status](https://github.com/"+repo+"/actions/workflows/"+primary+"/badge.svg?branch="+default_branch+")](https://github.com/"+repo+"/actions/workflows/"+primary+") |"]
    lines += ["| Independent organ liveness | UNKNOWN |","", "Snapshot only; workflow execution is not proof of organ liveness. Freshness window: 48 hours at observation. [Current Actions](https://github.com/"+repo+"/actions).", ""]
    return "\n".join(lines).encode()
def kyiv(t):
    from zoneinfo import ZoneInfo
    return t.astimezone(ZoneInfo("Europe/Kyiv")).strftime("%Y-%m-%d %H:%M:%S %Z")
def insert(raw,body):
    if BEGIN in body or END in body or raw.count(BEGIN)!=raw.count(END) or raw.count(BEGIN)>1:raise ValueError("STATUS_MARKERS")
    block=BEGIN+b"\n"+body.rstrip()+b"\n"+END+b"\n"
    if BEGIN in raw:
        i,j=raw.index(BEGIN),raw.index(END)
        if j<i:raise ValueError("REVERSED_STATUS")
        stop=j+len(END)
        if raw[stop:stop+1]==b"\n":stop+=1
        return raw[:i]+block+raw[stop:]
    # Preserve existing bytes: insert directly after closing title div or before first h2.
    i=raw.find(b"</div>")
    if i>=0 and i<1500:
        i+=len(b"</div>")
        return raw[:i]+b"\n\n"+block+raw[i:]
    i=raw.find(b"\n## ")
    if i>=0:return raw[:i]+b"\n\n"+block+raw[i:]
    return block+b"\n"+raw
def self_test():
    from datetime import datetime,timezone
    n=datetime(2026,12,10,22,tzinfo=timezone.utc)
    r={"id":1,"path":".github/workflows/janus-demiurge-conductor.yml","event":"schedule","head_branch":"main","status":"completed","conclusion":"success","updated_at":"2026-12-10T21:00:00Z"}
    b=render("Hawkar-usls/Janus-Demiurge",[r,dict(r,id=2,event="pull_request")],n)
    assert b"run 1" in b and b"run 2" not in b and b"UNKNOWN" in b and b"23:00:00" in b
    raw=b"# Original\n\n## Method\nText.\n"
    out=insert(raw,b)
    assert insert(out,b)==out and out.replace(b"\n\n"+BEGIN+b"\n"+b.rstrip()+b"\n"+END+b"\n",b"",1)==raw
    assert b"STALE" in render("Hawkar-usls/Janus-Demiurge",[r],n+timedelta(days=3))
    assert b"UNKNOWN" in render("Hawkar-usls/Janus-Demiurge",[dict(r,event="pull_request")],n)

"""Publish only the existing local README status membrane. No cross-repo writes."""
import base64, hashlib, json, os, re, subprocess, sys
from datetime import datetime,timezone
from zoneinfo import ZoneInfo

REPO="Hawkar-usls/Janus-Demiurge"
WF="janus-demiurge-conductor.yml"
BEGIN=b"<!-- JANUS-RUN-STATUS:BEGIN -->"
END=b"<!-- JANUS-RUN-STATUS:END -->"
CONCLUSIONS={"success","failure","cancelled","timed_out","skipped","neutral","action_required","stale","startup_failure"}
def read(endpoint):
    return json.loads(subprocess.check_output(["gh","api","--method","GET",endpoint],timeout=20))
def timestamp(s):
    if not isinstance(s,str) or not s.endswith("Z"):raise ValueError("TIME")
    return datetime.fromisoformat(s.replace("Z","+00:00"))
def select(rows,current,now):
    valid=[]
    for r in rows:
        if not isinstance(r,dict) or type(r.get("id")) is not int or r["id"]==current or r["id"]<=0:continue
        if r.get("path")!=".github/workflows/"+WF or r.get("head_branch")!="main" or r.get("event") not in ("schedule","workflow_dispatch","push"):continue
        if r.get("status")!="completed" or r.get("conclusion") not in CONCLUSIONS:continue
        if not isinstance(r.get("head_repository"),dict) or r["head_repository"].get("full_name")!=REPO:continue
        if not re.fullmatch(r"[0-9a-f]{40}",str(r.get("head_sha"))):continue
        try:t=timestamp(r["updated_at"])
        except (KeyError,ValueError,TypeError):continue
        if t<=now:valid.append((t,r["id"],r))
    return max(valid,key=lambda a:a[:2],default=(None,None,None))[2]
def render(r):
    t=timestamp(r["updated_at"])
    utc=t.strftime("%Y-%m-%d %H:%M:%S UTC")
    local=t.astimezone(ZoneInfo("Europe/Kyiv")).strftime("%Y-%m-%d %H:%M:%S")
    base="https://github.com/"+REPO
    return ("\n## Operational status\n\n"
       f"[![Workflow status]({base}/actions/workflows/{WF}/badge.svg?branch=main)]({base}/actions/workflows/{WF})\n\n"
       "| Metric | Last verified observation |\n|---|---|\n"
       "| Observed workflow | CONDUCTOR orchestration |\n"
       f"| Last observed execution | **{r['conclusion'].upper()}** |\n"
       f"| Last status update (Kyiv) | **{local}** (Europe/Kyiv) |\n"
       f"| Last status update (UTC) | {utc} |\n"
       f"| Source | [Run {r['id']}]({base}/actions/runs/{r['id']}) · \u0060{r['head_sha'][:12]}\u0060 |\n"
       "| Independent organ liveness | UNKNOWN |\n\n"
       f"The badge follows GitHub workflow results. The table is the last completed observed run, not continuous liveness. [Current execution history]({base}/actions). Research documentation follows the JANUS MIT-inspired convention; no MIT affiliation or license change is implied.\n").encode()
def patch(raw,r):
    if len(raw)>262144 or raw.count(BEGIN)!=1 or raw.count(END)!=1:raise ValueError("MEMBRANE")
    i,j=raw.index(BEGIN)+len(BEGIN),raw.index(END)
    if j<i:raise ValueError("MEMBRANE_ORDER")
    prior=re.search(rb"\| Last status update \(UTC\) \| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) UTC \|",raw[i:j])
    if not prior:raise ValueError("PRIOR_TIMESTAMP")
    previous=datetime.strptime(prior[1].decode(),"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    if timestamp(r["updated_at"])<=previous:return raw
    return raw[:i]+render(r)+raw[j:]
def self_test():
    r={"id":7,"path":".github/workflows/"+WF,"head_branch":"main","event":"schedule","status":"completed","conclusion":"success","head_sha":"a"*40,"head_repository":{"full_name":REPO},"updated_at":"2026-12-10T21:49:01Z"}
    now=timestamp("2026-12-11T00:00:00Z")
    assert select([r,dict(r,id=8,event="pull_request"),dict(r,id=9,head_branch="dev")],0,now)==r
    assert select([r],7,now) is None
    raw=b"# Original\n"+BEGIN+b"\n| Last status update (UTC) | 2026-12-10 20:00:00 UTC |\n"+END+b"\nOriginal history."
    x=patch(raw,r)
    assert x.startswith(b"# Original\n"+BEGIN) and x.endswith(END+b"\nOriginal history.") and b"23:49:01" in x and patch(x,r)==x
    assert patch(x,dict(r,updated_at="2026-12-10T20:30:00Z"))==x
    try:patch(raw+BEGIN,r)
    except ValueError:pass
    else:raise AssertionError("INVALID_MEMBRANE")
    print("LIVING_README_LOCAL_PUBLISH_CONTROLS=PASS")
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_EVENT_NAME") not in ("schedule","workflow_dispatch","push"):raise ValueError("SCOPE")
    meta=read("repos/"+REPO)
    if meta.get("private") is not False or meta.get("default_branch")!="main":raise ValueError("REPO")
    current=int(os.environ["GITHUB_RUN_ID"])
    rows=read("repos/"+REPO+"/actions/workflows/"+WF+"/runs?branch=main&per_page=30")["workflow_runs"]
    r=select(rows,current,datetime.now(timezone.utc))
    if r is None:print("LIVING_README_HOLD_NO_COMPLETED_RUN");return
    # Verify full run identity and conclusion via exact run endpoint before writing.
    exact=read("repos/"+REPO+"/actions/runs/"+str(r["id"]))
    if select([exact],current,datetime.now(timezone.utc))!=exact or any(exact.get(k)!=r.get(k) for k in ("id","head_sha","conclusion","updated_at")):raise ValueError("RUN_DRIFT")
    doc=read("repos/"+REPO+"/contents/README.md?ref=main")
    raw=base64.b64decode("".join(doc["content"].split()),validate=True)
    if doc.get("encoding")!="base64" or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=doc["sha"]:raise ValueError("BLOB")
    out=patch(raw,exact)
    if out==raw:print("LIVING_README_NO_CHANGE");return
    payload={"message":"docs: refresh verified CONDUCTOR execution timestamp","content":base64.b64encode(out).decode(),"sha":doc["sha"],"branch":"main"}
    # GitHub contents API checks prior blob; conflict is terminal, never force-push.
    response=subprocess.run(["gh","api","--method","PUT","repos/"+REPO+"/contents/README.md","--input","-"],input=json.dumps(payload),text=True,capture_output=True,timeout=30)
    if response.returncode:raise ValueError("PUBLISH_CONFLICT_OR_DENIED")
    print("LIVING_README_PUBLISHED",json.loads(response.stdout)["commit"]["sha"],r["id"])
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    else:main()

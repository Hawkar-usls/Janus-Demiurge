"""Data-only causal receipts, bound to the existing CAS manifest.
Never dispatch; never publish state directly; never include upstream payloads.
Pause flags are job-context snapshots, not a live administrative interlock.
"""
import argparse
import json
import os
import re
from pathlib import Path
from tools.beacon_external_receiver import seal, check
from tools.beacon_atomic_cas import DIR, bundle, verify, hashes, git, context, remote_head
from tools.beacon_wake_gate import source, has_new, PAUSE

SCHEMA="janus.beacon.causal.wake.v1"

def positive(v):
    if type(v) is not int or v<1:
        raise ValueError("RUN_ID_OR_ATTEMPT")
    return v

def sha(v):
    if not isinstance(v,str) or not re.fullmatch(r"[0-9a-f]{40}",v):
        raise ValueError("GIT_SHA")
    return v

def identity(event,payload,repo,ref,flags,ctx):
    kind=source(event,payload,repo,ref,flags)
    child={"id":positive(int(ctx["GITHUB_RUN_ID"])),
           "attempt":positive(int(ctx["GITHUB_RUN_ATTEMPT"])),
           "sha":sha(ctx["GITHUB_SHA"]),"event":event}
    upstream=None
    if event=="workflow_run":
        r=payload["workflow_run"]
        upstream={"id":positive(r["id"]),"attempt":positive(r.get("run_attempt")),
                  "sha":sha(r.get("head_sha")),"workflow_id":positive(r["workflow_id"]),
                  "event":r["event"],"repository":repo,"branch":r["head_branch"]}
        if upstream["id"]==child["id"]:
            raise ValueError("SELF_WAKE")
    return {"source":kind,"child":child,"parent_run":upstream,
            "pause_snapshot":{k:str(flags.get(k,"")).lower()=="true" for k in PAUSE},
            "pause_semantics":"JOB_CONTEXT_SNAPSHOT_NOT_LIVE_INTERLOCK"}

def build(wake, before, after, manifest, head, ctx):
    fresh=has_new(before,after)
    if (manifest["parent"]!=head or manifest["run"]!=ctx or
        manifest["before"]!=hashes(before) or manifest["after"]!=hashes(after)):
        raise ValueError("CAS_BINDING")
    b,bf=verify(before);a,af=verify(after)
    uuids=sorted(set(a["records"])-set(b["records"]))
    prior={"receiver":b["sha256"],"feedback":bf["sha256"]}
    candidate={"receiver":a["sha256"],"feedback":af["sha256"]}
    return seal({"schema":SCHEMA,"wake":wake,"state_parent":sha(head),
                 "cas_manifest_sha256":seal(manifest)["sha256"],
                 "new_uuids":uuids,"before_roots":prior,"candidate_roots":candidate,
                 "decision":"CANDIDATE" if fresh else "NOOP",
                 "effective_roots":None if fresh else prior,
                 "production":False,"dispatch_authorized":False})

def confirm(trace,head,parents,actual,manifest):
    t=check(trace)
    if t["schema"]!=SCHEMA or t["decision"]!="CANDIDATE" or not t["new_uuids"]:
        raise ValueError("NOT_CANDIDATE")
    if parents!=[t["state_parent"]] or head==t["state_parent"]:
        raise ValueError("COMMIT_PARENT")
    if seal(manifest)["sha256"]!=t["cas_manifest_sha256"] or hashes(actual)!=manifest["after"]:
        raise ValueError("COMMIT_CONTENT")
    s,f=verify(actual)
    roots={"receiver":s["sha256"],"feedback":f["sha256"]}
    if roots!=t["candidate_roots"] or not set(t["new_uuids"])<=set(s["records"]):
        raise ValueError("COMMIT_ROOTS")
    return seal({"schema":"janus.beacon.causal.persist.v1",
                 "trace_sha256":trace["sha256"],"wake":t["wake"],
                 "state_parent":t["state_parent"],"published_commit":sha(head),
                 "new_uuids":t["new_uuids"],"before_roots":t["before_roots"],
                 "effective_roots":roots,"decision":"PUBLISHED",
                 "production":False,"dispatch_authorized":False})

def snapshot():
    return identity(os.environ["GITHUB_EVENT_NAME"],
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
        os.environ["GITHUB_REPOSITORY"],os.environ["GITHUB_REF"],os.environ,context())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["candidate","preflight","published"])
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    m=json.loads((a.out/"cas-manifest.json").read_text())
    path=a.out/"causal-wake.json"
    if a.mode in ("candidate","preflight"):
        trace=build(snapshot(),bundle(a.repo/DIR),bundle(a.out,True),m,
                    git(a.repo,"rev-parse","HEAD"),context())
        if a.mode=="preflight":
            stored=json.loads(path.read_text())
            if stored!=trace or trace["decision"]!="CANDIDATE":
                raise ValueError("TRACE_MISMATCH")
        else:
            path.write_text(json.dumps(trace,sort_keys=True)+"\n")
        print("BEACON_CAUSAL_"+a.mode.upper(),json.dumps(trace,sort_keys=True),flush=True)
    else:
        trace=json.loads(path.read_text())
        head=git(a.repo,"rev-parse","HEAD")
        if remote_head(a.repo)!=head:
            raise ValueError("REMOTE_CONFIRMATION")
        result=confirm(trace,head,git(a.repo,"rev-list","--parents","-n","1","HEAD").split()[1:],
                       bundle(a.repo/DIR),m)
        (a.out/"causal-persist.json").write_text(json.dumps(result,sort_keys=True)+"\n")
        print("BEACON_CAUSAL_PUBLISHED",json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    main()

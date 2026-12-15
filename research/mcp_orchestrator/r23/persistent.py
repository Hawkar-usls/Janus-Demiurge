"""R2.3 fixed historical preservation and fresh cross-workflow recovery.
No arbitrary user commands or external compute. Only exact R22 checkpoint lineage.
"""
import argparse, hashlib, json, os, re, shutil, sys
from pathlib import Path
from research.mcp_orchestrator.r21.recovery_policy import seal, verify, canonical, sha
HISTORICAL_RUN=47652715339
HISTORICAL_HEAD="cf85edb2b45f06335636493b6b5b7e8d5356e325"
HISTORICAL_CHECKPOINT="61537960f913f85e3cec0e26adc5030f88b0cec29437b27858531c93f2665d13"
HISTORICAL_INTERRUPTION="22465b79e3f241b77030c507e282d8015718851b683dcd224c37db0c2347dbe7"
FILES=("step09.pt","checkpoint.json","interrupted.json","nimb.sqlite")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=canonical(x)+b"\n"
    if p.exists():
        if p.read_bytes()!=raw:raise ValueError("IMMUTABLE_CONFLICT")
    else:p.write_bytes(raw)
def validate(source,run,head,expected_checkpoint=None,expected_interruption=None):
    manifest={}
    for n in FILES:
        p=source/n
        if not p.is_file() or p.is_symlink() or not 0<p.stat().st_size<=2000000:raise ValueError("FILE_MISSING_OR_BOUND")
        manifest[n]={"sha256":digest(p),"bytes":p.stat().st_size}
    c=read(source/"checkpoint.json");i=read(source/"interrupted.json");identity=c["identity"]
    if not(verify(c) and verify(i) and i["identity"]==identity and i["baseline"]["identity"]==identity and identity["run"]==run and identity["head"]==head and identity["attempt"]==1 and c["step"]==9 and i["child_exit"]==-9 and i["checkpoint_receipt"]==c["sha256"] and c["checkpoint_sha256"]==manifest["step09.pt"]["sha256"] and c["checkpoint_bytes"]==manifest["step09.pt"]["bytes"]):
        raise ValueError("SOURCE_IDENTITY_OR_HASH")
    if expected_checkpoint and expected_checkpoint!=c["checkpoint_sha256"]:raise ValueError("HISTORICAL_CHECKPOINT")
    if expected_interruption and expected_interruption!=i["sha256"]:raise ValueError("HISTORICAL_INTERRUPTION")
    return seal({"schema":"janus.mcp.r23.snapshot","producer":identity,"files":manifest,"saved_step":9,"remaining_steps":15,"interruption_sha256":i["sha256"],"production_authority":False})
def preserve(source,dest,run,head,historical=False):
    m=validate(source,run,head,HISTORICAL_CHECKPOINT if historical else None,HISTORICAL_INTERRUPTION if historical else None)
    dest.mkdir(parents=True,exist_ok=True)
    for n in FILES:
        q=dest/n
        if q.exists():
            if digest(q)!=m["files"][n]["sha256"]:raise ValueError("IMMUTABLE_BYTES_CONFLICT")
        else:shutil.copyfile(source/n,q)
    write(dest/"manifest.json",m)
    if validate(dest,run,head)!=m:raise ValueError("READBACK")
    print("MCP_R23_SNAPSHOT="+canonical(m).decode(),flush=True)
def check_terminal(api,manifest,consumer_run):
    i=manifest["producer"]
    if api.get("id")!=i["run"] or api.get("head_sha")!=i["head"] or api.get("run_attempt")!=i["attempt"] or (api.get("head_repository") or {}).get("full_name")!="Hawkar-usls/Janus-Demiurge":raise ValueError("PRODUCER_IDENTITY")
    if api.get("status")!="completed" or api.get("conclusion")!="cancelled":raise ValueError("PRODUCER_NOT_CANCELLED")
    if consumer_run==i["run"]:raise ValueError("SAME_WORKFLOW")
def resume(source,out,api):
    from research.mcp_orchestrator.r22 import recovery_exam as e
    from research.mcp_orchestrator.r22.recovery_contract import validate_receipt
    m=read(source/"manifest.json");i=m["producer"]
    if not verify(m) or validate(source,i["run"],i["head"])!=m:raise ValueError("ARCHIVE_TAMPER")
    current=e.identity()
    check_terminal(api,m,current["run"])
    for k in ("parent","torch","python","contract"):
        if current[k]!=i[k]:raise ValueError("RUNTIME_MISMATCH:"+k)
    # Reuse exact R22 training/recovery contract only after checking authenticated
    # producer metadata, immutable archive bytes and current runtime equivalence.
    e.identity=lambda:i.copy()
    out.mkdir(parents=True,exist_ok=True)
    e.recover(out,source,m["sha256"])
    r=read(out/"report.json")
    if validate_receipt(r)["status"]!="PASS_CONTENT_ONLY":raise ValueError("RECOVERY_HOLD")
    report=seal({"schema":"janus.mcp.r23.cross_workflow","producer":i,"consumer":current,"producer_conclusion":api["conclusion"],"snapshot_sha256":m["sha256"],"transport":"GIT_PINNED_COMMIT_NOT_ACTIONS_ARTIFACT","r22_equivalence":r,"repeat_completed_steps":r["repeat_completed_steps"],"resumed_updates":r["resumed_updates"],"gs_credit":0,"production_authority":False,"status":"PASS"})
    write(out/"cross_workflow.json",report)
    print("MCP_R23_RECOVERY="+canonical(report).decode(),flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument("mode",choices=("historical","preserve","resume"));a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--api",type=Path)
    v=a.parse_args()
    if v.mode=="historical":preserve(v.source,v.out,HISTORICAL_RUN,HISTORICAL_HEAD,True)
    elif v.mode=="preserve":preserve(v.source,v.out,int(os.environ["GITHUB_RUN_ID"]),os.environ["WORKER_COMMIT"])
    else:resume(v.source,v.out,read(v.api))
if __name__=="__main__":main()

"""BELL R1.3 exact peer intake; historical evidence is not a wake permit."""
import argparse, hashlib, json, pathlib, subprocess, tempfile
from tools.beacon_external_receiver import seal, check
from tools.conductor_bell_r12 import ROOT, observe_cycle, digest
from tools.conductor_organism_observation import gh_read
from tools.conductor_bell_r1 import ring
import base64

PEERS=(("operator_hands","Hawkar-usls/-Terminal-for-Janus",48430858661),
       ("observatory","Hawkar-usls/Janus-Cosmos",48430880396))
SOURCE="bb7f07d254a2f6da4418cca0b2a016633bc8d448"
CYCLE="demiurge-20261209T232328Z-9afd296d"
MANIFEST="6e7ea10c106ee385fd3fd8b628fda13a20fcce19"
MANIFEST_HASH="fb2225fb420fb9711ebd61eb57cef53e3927c1628810822af1148f379288af46"
FAIL=48430002400

def require(value, reason):
    if not value: raise ValueError(reason)

def read_file(repo,path,ref):
    item=gh_read(f"repos/{repo}/contents/{path}?ref={ref}")
    require(isinstance(item,dict) and item.get("encoding")=="base64","SOURCE_UNAVAILABLE")
    return base64.b64decode("".join(item["content"].split()),validate=True)

def read_peer(key,repo,rid):
    run=gh_read(f"repos/{repo}/actions/runs/{rid}")
    require(isinstance(run,dict) and run.get("id")==rid and run.get("run_attempt")==1
        and run.get("path")==".github/workflows/conductor-repository-node.yml"
        and run.get("event")=="pull_request" and run.get("status")=="completed"
        and run.get("conclusion")=="success" and (run.get("head_repository") or {}).get("full_name")==repo,"PEER_RUN")
    name=f"bell-r13-peer-{rid}-1"
    listing=gh_read(f"repos/{repo}/actions/runs/{rid}/artifacts")
    require(isinstance(listing,dict),"ARTIFACT_INVENTORY")
    rows=[x for x in listing.get("artifacts",[]) if x.get("name")==name and x.get("expired") is False]
    require(len(rows)==1 and 0<rows[0].get("size_in_bytes",0)<100000,"ARTIFACT_SCOPE")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gh","run","download",str(rid),"--repo",repo,"--name",name,"--dir",tmp],check=True,timeout=60)
        file=pathlib.Path(tmp)/"bell-peer-observation.json"
        require(file.is_file() and not file.is_symlink() and file.stat().st_size<50000,"PEER_FILE")
        raw=file.read_bytes()
    obj=json.loads(raw)
    require(obj.get("execution_sha") in {run.get("head_sha"),run.get("head_commit",{}).get("id")} or run.get("event")=="pull_request","EXECUTION_SHA")
    require(obj.get("schema")=="janus.bell.r13.independent_peer_observation.v1"
        and obj.get("peer")==key and obj.get("peer_repository")==repo and obj.get("peer_run_id")==rid
        and obj.get("peer_run_attempt")==1 and obj.get("event")=="pull_request"
        and obj.get("manifest_sha")==MANIFEST and obj.get("manifest_sha256")==MANIFEST_HASH
        and obj.get("target")=="orchestrator" and obj.get("target_repository")==ROOT
        and obj.get("target_read_sha")==SOURCE
        and obj.get("authority_delta")==obj.get("dispatch_count")==0
        and obj.get("wake_authorized") is False and obj.get("paid_allowed") is False,"PEER_BINDING")
    return {"repository":repo,"run_id":rid,"artifact_id":rows[0]["id"],"payload_sha256":hashlib.sha256(raw).hexdigest(),"observation":obj}

def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=pathlib.Path);a=p.parse_args()
    manifest_raw=read_file("Hawkar-usls/Janus","organism/JANUS_ORGANISM_v1.json",MANIFEST)
    require(hashlib.sha256(manifest_raw).hexdigest()==MANIFEST_HASH,"MANIFEST_DIGEST")
    nodes=ring(json.loads(manifest_raw)["members"])
    require(nodes["orchestrator"]["watched_by"]==[x[0] for x in PEERS],"TOPOLOGY")
    state=json.loads(read_file(ROOT,"demiurge/conductor/state/JANUS_CONDUCTOR_STATE.json",SOURCE))
    receipt=json.loads(read_file(ROOT,f"demiurge/conductor/runs/{CYCLE}.json",SOURCE))
    evidence=observe_cycle(state,receipt)
    require(evidence["status"]=="VERIFIED_CHILD_FAILURE" and evidence["failed_run_id"]==FAIL,"FAILURE")
    peers=[read_peer(*x) for x in PEERS]
    require(all(x["observation"]["evidence"]==evidence for x in peers),"PEER_DISAGREEMENT")
    # A known-good durable checkpoint is not a proof that the failed task can resume.
    good=json.loads(read_file(ROOT,"demiurge/conductor/runs/demiurge-20261209T231424Z-2bfca65b.json",SOURCE))
    expected=good["native_checkpoint_sha256"]
    checkpoint=pathlib.Path("janus_model/checkpoints/promoted.pt")
    require(checkpoint.is_file() and not checkpoint.is_symlink(),"CHECKPOINT_MISSING")
    actual=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    require(actual==expected,"CHECKPOINT_MISMATCH")
    policy=json.loads(read_file(ROOT,"demiurge/JANUS_CONDUCTOR_POLICY.json",SOURCE))
    resource=policy["resource_policy"]
    require(resource["runner"]=="github-hosted-linux-standard" and resource["paid_provider_calls"] is False and resource["external_model_calls"] is False,"RESOURCE_POLICY")
    report=seal({"schema":"janus.bell.r13.intake.v1","mode":"HISTORICAL_ONLY",
        "evidence":evidence,"peers":peers,"beacon":"EXACT_ARTIFACTS_READ_BACK",
        "nimb":{"checkpoint_sha256":actual,"status":"DURABLE_INCUMBENT_HASH_VERIFIED","task_resume":"HOLD"},
        "key":{"resource_policy":resource,"reservation":"HOLD"},"rowan":"HOLD_ATOMIC_RESERVATION",
        "anarchy":"HOLD_RECOVERY_ADMISSION","automatic_dispatch":False,"authority_delta":0,"dispatch_count":0})
    check(report)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("BELL_R13_INTAKE",json.dumps({k:report[k] for k in ("beacon","nimb","key","rowan","anarchy","sha256")},sort_keys=True))

if __name__=="__main__": main()

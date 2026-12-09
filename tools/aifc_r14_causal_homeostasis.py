"""Append-only candidate replica restoration, using actual historical Git payloads.
No mutation of source replicas; no authority or learning promotion.
"""
import copy, hashlib, json, os, sys, tempfile, zipfile
from io import BytesIO
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.aifc_r13_distributed_quarantine import PINS, HASH, RECEIPT, fetch, verify, evaluate, req, sha
from tools.beacon_external_receiver import seal, check

def restored_payload(v):
    req(sha(v["zip"])==HASH and sha(v["json"])==RECEIPT,"RESTORED_DIGEST")
    with zipfile.ZipFile(BytesIO(v["zip"])) as z:
        req(z.namelist()==["candidate-admission.json"] and z.read("candidate-admission.json")==v["json"],"RESTORED_BINDING")
    p=json.loads(v["json"])
    req(p["scientific_status"]=="HOLD" and p["anarchy"]["authority_promotion"] is False and p["ego"]["gs_delta"]==0,"RESTORED_SCOPE")

def recover(rows,target,dest,run):
    req(target in PINS and set(rows)<=set(PINS),"ROLE")
    before=evaluate(rows)
    condition=before["replicas"][target]["state"]
    req(condition in ("UNKNOWN","QUARANTINE"),"TARGET_NOT_IMPAIRED")
    donors=[role for role in PINS if role!=target and before["replicas"][role]["state"]=="VERIFIED_CANDIDATE_REPLICA"]
    req(len(donors)==1,"NO_VERIFIED_DONOR")
    donor=donors[0]
    v=rows[donor]
    proof=verify(donor,v)
    restored_payload(v)
    # Store in a new generation, never replace source files or imitate its receipt.
    req(not dest.exists(),"GENERATION_EXISTS")
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"original.zip").write_bytes(v["zip"])
    (dest/"candidate-admission.json").write_bytes(v["json"])
    (dest/"donor-receipt.json").write_bytes(v["receipt"])
    restored_payload({"zip":(dest/"original.zip").read_bytes(),"json":(dest/"candidate-admission.json").read_bytes()})
    report=seal({"schema":"janus.aifc.r14.recovery.v1","run":str(run),"executor":os.environ["GITHUB_REPOSITORY"],
        "executor_sha":os.environ["GITHUB_SHA"],"target_role":target,"target_before":condition,"donor_role":donor,
        "donor_repo":proof["repo"],"donor_commit":proof["commit"],"donor_seal":proof["receipt_sha256"],
        "original_zip_sha256":HASH,"candidate_receipt_sha256":RECEIPT,"donor_receipt_bytes_sha256":sha(v["receipt"]),
        "decision":"RECOVERED_CANDIDATE_NEW_GENERATION","source_overwritten":False,
        "target_native_readmission":False,"learning_authorized":False,"authority":False,"scientific_status":"HOLD","gs_delta":0})
    check(report)
    (dest/"recovery-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report

def reject(rows,target,dest,run,reason):
    try:recover(rows,target,dest,run)
    except ValueError as e:
        req(str(e)==reason and not dest.exists(),"UNEXPECTED_REJECTION:"+str(e))
        return True
    raise ValueError("UNSAFE_RECOVERY_ACCEPTED")

def main():
    rows={role:fetch(role) for role in PINS}
    req(evaluate(rows)["decision"]=="CANDIDATE_CHAIN_VERIFIED","BASELINE_UNVERIFIED")
    run=os.environ["GITHUB_RUN_ID"]
    root=Path("research/aifc_causal_immunity/48405426641/recovery")/run
    req(not root.exists(),"RUN_REPLAY")
    root.mkdir(parents=True)
    damaged=copy.deepcopy(rows);damaged["BEACON"]["zip"]+=b"X"
    a=recover(damaged,"BEACON",root/"beacon-from-nimb",run)
    missing=copy.deepcopy(rows);missing["NIMB"]=None
    b=recover(missing,"NIMB",root/"nimb-from-beacon",run)
    with tempfile.TemporaryDirectory() as td:
        t=Path(td)
        both=copy.deepcopy(damaged);both["NIMB"]=None
        tests={"both_unavailable_or_corrupt":reject(both,"BEACON",t/"no-donor",run,"NO_VERIFIED_DONOR"),
               "healthy_target_not_overwritten":reject(rows,"BEACON",t/"healthy",run,"TARGET_NOT_IMPAIRED")}
        substituted=copy.deepcopy(damaged);substituted["NIMB"]["receipt"]=rows["BEACON"]["receipt"]
        tests["wrong_role_donor_rejected"]=reject(substituted,"BEACON",t/"wrong-donor",run,"NO_VERIFIED_DONOR")
        req(all(tests.values()),"NEGATIVE_CONTROL")
    summary=seal({"schema":"janus.aifc.r14.homeostasis.exam.v1","run":run,"baseline":"2/2_VERIFIED",
        "recoveries":[a,b],"negative_controls":tests,"native_readmission":False,"scientific_status":"HOLD","gs_delta":0})
    (root/"report.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("CAUSAL_HOMEOSTASIS_RECOVERY=2/2; NEGATIVE_CONTROLS=3/3; SCIENTIFIC_HOLD")
if __name__=="__main__":main()

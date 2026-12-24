"""Read-only bridge from real G67 historical evidence into generation controller.

This does not assert missing independent exams or authorize promotion.
"""
import hashlib,json,os
from pathlib import Path
from tools.janus_generation_controller_r1 import decide,digest
def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

ROOT=Path("runtime/generation-controller")
PARENT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
def bridge():
    training=Path("runtime/g67-maat-input/training-receipt.json")
    candidate=Path("runtime/g67-maat-input/candidate.pt")
    readback=Path("runtime/g67-maat/readback.json")
    maat=Path("runtime/g67-maat/maat-entry.json")
    found={k:p.is_file() for k,p in (("training",training),("candidate",candidate),("readback",readback),("maat",maat))}
    evidence={"generation":67,"parent_sha256":PARENT}
    identity_checks={}
    candidate_sha=None
    if found["training"] and found["candidate"] and found["readback"]:
        t=json.loads(training.read_text())
        r=json.loads(readback.read_text())
        m=json.loads(maat.read_text()) if found["maat"] else {}
        child=filehash(candidate)
        candidate_sha=child
        identity_checks={
            "training_candidate_matches_file":t.get("candidate_checkpoint_sha256")==child,
            "training_parent_matches_champion":t.get("parent_checkpoint_sha256")==PARENT,
            "readback_candidate_matches_file":r.get("candidate_checkpoint_sha256")==child,
        }
        if all(identity_checks.values()):
            evidence["candidate_sha256"]=child
        if found["maat"]:
            identity_checks.update({
                "maat_candidate_matches_file":m.get("candidate_sha256")==child,
                "maat_training_receipt_matches_file":m.get("producer_receipt_sha256")==filehash(training),
                "maat_readback_matches_file":m.get("independent_readback_sha256")==filehash(readback),
            })
            # No receipt is fabricated: missing generation-agnostic proof
            # fields remain absent and controller must HOLD.
    result=decide({"generation":66,"champion_sha256":PARENT},evidence)
    result["real_artifacts_found"]=found
    result["candidate_checkpoint_sha256"]=candidate_sha
    result["identity_checks"]=identity_checks
    result["historical_identity_verified"]=bool(identity_checks) and all(identity_checks[k] for k in ("training_candidate_matches_file","training_parent_matches_champion","readback_candidate_matches_file"))
    result["independent_maat_receipt_verified"]=found["maat"] and all(identity_checks.values())
    result["source"]="G67_HISTORICAL_CANDIDATE_AND_INDEPENDENT_READBACK"
    result["reason"]="INDEPENDENT_FIVE_EXAM_MAAT_AND_PROSPECTIVE_ISOLATION_NOT_PROVEN"
    result["sha256"]=digest({k:v for k,v in result.items() if k!="sha256"})
    return result
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.getenv("GITHUB_REF")!="refs/heads/main":raise RuntimeError("MAIN_ACTIONS_ONLY")
    result=bridge();ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"real-evidence-decision.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("GENERATION_REAL_EVIDENCE="+json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

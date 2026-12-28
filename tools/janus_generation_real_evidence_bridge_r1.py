"""Read-only bridge from real G67 historical evidence into generation controller.

This does not assert missing independent exams or authorize promotion.
"""
import hashlib,json,os
from pathlib import Path
from tools.janus_generation_controller_r1 import decide,digest,read_champion_state
def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

ROOT=Path("runtime/generation-controller")
PARENT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
PROOF_KINDS=("hereditary_state","source_isolation","survive","independent_maat")
def attach_verified_receipts(evidence, root=ROOT, *, expected_parent):
    """Only forward pre-existing, parent/candidate-bound receipts; never synthesize PASS.

    Receipt files are inputs from separately audited producers, not assertions
    generated from the training or readback metadata by this bridge.
    """
    child=evidence.get("candidate_sha256")
    parent=evidence.get("parent_sha256")
    if not child or not isinstance(parent,str) or parent!=expected_parent:
        return evidence
    from tools.janus_generation_controller_r1 import valid_receipt
    for kind in PROOF_KINDS:
        path=root/"receipts"/(kind+".json")
        if not path.is_file():
            continue
        try:
            receipt=json.loads(path.read_text())
        except (OSError,ValueError,UnicodeError):
            continue
        if not valid_receipt(receipt,kind,parent,child):
            continue
        # Independent evaluations must identify a distinct, existing executor.
        if kind in ("survive","independent_maat"):
            producer=receipt.get("producer_run_id")
            examiner=receipt.get("exam_run_id")
            if not (isinstance(producer,str) and producer.isdecimal()
                    and isinstance(examiner,str) and examiner.isdecimal()
                    and producer!=examiner):
                continue
        evidence[kind]=receipt
    return evidence

G67_EXAM_WORKFLOW_ID=466124161
G67_TRAINING_RUN="51458053365"

def attach_g67_independent_readback(evidence, training, root=ROOT, *, expected_parent):
    """Consume existing authenticated Actions readback receipts; never regrade MAAT.

    The workflow downloads from the canonical examiner, not the trainer or
    user-supplied exam paths. Source metadata, report and every receipt must
    bind the same immutable producer, exam, parent and checkpoint.
    """
    from tools.janus_generation_controller_r1 import valid_receipt,HEX
    parent=evidence.get("parent_sha256")
    child=evidence.get("candidate_sha256")
    if expected_parent!=PARENT or parent!=expected_parent or not child:
        return evidence
    directory=root/"independent-readback"
    try:
        run=json.loads((directory/"source-run.json").read_bytes())
        report_raw=(directory/"report.json").read_bytes()
        report=json.loads(report_raw)
        run_id=str(run["id"])
        if not (run_id.isdecimal() and run_id!=G67_TRAINING_RUN
                and run.get("workflow_id")==G67_EXAM_WORKFLOW_ID
                and run.get("head_branch")=="main"
                and run.get("repository",{}).get("full_name")=="Hawkar-usls/Janus-Demiurge"
                and run.get("head_repository",{}).get("full_name")=="Hawkar-usls/Janus-Demiurge"
                and run.get("status")=="completed" and run.get("conclusion")=="success"
                and run.get("event") in ("push","workflow_dispatch")
                and run.get("run_attempt")==1
                and report.get("sha256")==digest({k:v for k,v in report.items() if k!="sha256"})
                and report.get("source_run")==G67_TRAINING_RUN
                and report.get("exam_run")==run_id
                and report.get("parent_checkpoint_sha256")==parent
                and report.get("candidate_checkpoint_sha256")==child
                and report.get("producer_receipt_sha256")==filehash(training)
                and report.get("cold_restore")=="PASS"
                and report.get("protection_capsule_verified") is True
                and report.get("production_authority") is False):
            return evidence
        accepted={}
        for kind in ("hereditary_state","survive"):
            try:
                proof_raw=(directory/(kind+".json")).read_bytes()
                proof=json.loads(proof_raw)
            except (OSError,ValueError,UnicodeError):
                continue
            if not (valid_receipt(proof,kind,parent,child)
                    and proof.get("producer_run_id")==G67_TRAINING_RUN
                    and proof.get("exam_run_id")==run_id
                    and proof.get("readback_report_sha256")==report["sha256"]):
                continue
            if kind=="hereditary_state":
                rng=report.get("rng_restoration_verified",{})
                if not isinstance(rng,dict) or not (
                    proof.get("continuity_manifest_sha256")==report.get("candidate_continuity_manifest_sha256")
                    and isinstance(proof.get("continuity_manifest_sha256"),str)
                    and HEX.fullmatch(proof["continuity_manifest_sha256"])
                    and all(proof.get(k+"_restored") is (rng.get(k) is True)
                            for k in ("python_rng","torch_rng","batch_rng"))
                    and proof.get("status") in ("PASS","HOLD")
                    and proof.get("scope")=="SEALED_CANDIDATE_CONTINUITY_STATE_RESTORE_ONLY"):
                    continue
            elif not (proof.get("status") in ("FAIL","HOLD")
                      and proof.get("protected_skill_replay_complete") is False
                      and proof.get("production_authority") is False):
                # This examiner is only a frozen-loss diagnostic, never full SURVIVE.
                continue
            evidence[kind]=proof
            accepted[kind]=hashlib.sha256(proof_raw).hexdigest()
        if accepted:
            evidence["independent_readback_source"]={
                "run_id":run_id,"workflow_id":G67_EXAM_WORKFLOW_ID,
                "report_sha256":report["sha256"],
                "report_file_sha256":hashlib.sha256(report_raw).hexdigest(),
                "receipt_file_sha256":accepted}
    except (OSError,ValueError,UnicodeError,TypeError,KeyError,AttributeError):
        pass
    return evidence

def bridge(state):
    training=Path("runtime/g67-maat-input/training-receipt.json")
    candidate=Path("runtime/g67-maat-input/candidate.pt")
    readback=Path("runtime/g67-maat/readback.json")
    maat=Path("runtime/g67-maat/maat-entry.json")
    found={k:p.is_file() for k,p in (("training",training),("candidate",candidate),("readback",readback),("maat",maat))}
    evidence={"generation":67,"parent_sha256":PARENT}
    # The fixed historical producer is valid only for its actual G66 parent.
    # After any valid canonical advance, never relabel that artifact as a successor.
    if (state["generation"]==66 and state["champion_sha256"]==PARENT
            and found["training"] and found["candidate"] and found["readback"]):
        t=json.loads(training.read_text())
        r=json.loads(readback.read_text())
        m=json.loads(maat.read_text()) if found["maat"] else {}
        child=filehash(candidate)
        if (t.get("candidate_checkpoint_sha256")==child
            and t.get("parent_checkpoint_sha256")==PARENT
            and r.get("candidate_checkpoint_sha256")==child
            and m.get("candidate_sha256")==child
            and m.get("producer_receipt_sha256")==filehash(training)
            and m.get("independent_readback_sha256")==filehash(readback)):
            evidence["candidate_sha256"]=child
            # No receipt is fabricated: missing generation-agnostic proof
            # fields remain absent and controller must HOLD.
    attach_verified_receipts(evidence, expected_parent=state["champion_sha256"])
    attach_g67_independent_readback(evidence,training,expected_parent=state["champion_sha256"])
    result=decide(state,evidence)
    result["candidate_evidence"]=evidence
    result["real_artifacts_found"]=found
    result["source"]="G67_HISTORICAL_CANDIDATE_AND_INDEPENDENT_READBACK"
    result["reason"]=("HISTORICAL_PARENT_NO_LONGER_CANONICAL" if
                      state["generation"]!=66 or state["champion_sha256"]!=PARENT else
                      "INDEPENDENT_FIVE_EXAM_MAAT_AND_PROSPECTIVE_ISOLATION_NOT_PROVEN")
    result["sha256"]=digest({k:v for k,v in result.items() if k!="sha256"})
    return result
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.getenv("GITHUB_REF")!="refs/heads/main":raise RuntimeError("MAIN_ACTIONS_ONLY")
    result=bridge(read_champion_state());ROOT.mkdir(parents=True,exist_ok=True)
    evidence=result.pop("candidate_evidence")
    (ROOT/"candidate-evidence.json").write_text(json.dumps(evidence,sort_keys=True,indent=2)+"\n")
    result["sha256"]=digest({k:v for k,v in result.items() if k!="sha256"})
    (ROOT/"real-evidence-decision.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("GENERATION_REAL_EVIDENCE="+json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

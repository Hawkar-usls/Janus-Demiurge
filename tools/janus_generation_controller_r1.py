"""Fail-closed generation admission controller; no unverified candidate can become champion."""
import hashlib,json,os,re
from pathlib import Path
EXAMS=("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")
HEX=re.compile(r"^[0-9a-f]{64}$")
ROOT=Path("runtime/generation-controller")
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def valid_receipt(obj,kind,parent,candidate):
    if not isinstance(obj,dict) or obj.get("kind")!=kind or obj.get("parent_sha256")!=parent or obj.get("candidate_sha256")!=candidate:return False
    h=obj.get("sha256")
    return isinstance(h,str) and HEX.fullmatch(h) and h==digest({k:v for k,v in obj.items() if k!="sha256"})
def read_champion_state(root=Path(".")):
    """Use the existing canonical Native Model verifier, not a runtime override."""
    from daddy_keymaster.champion_release import authoritative_state
    native, actual = authoritative_state(Path(root))
    generation = native.get("promotion_count")
    # A rollback preserves the promotion counter but may restore an older
    # checkpoint. Do not infer generation identity from that ambiguous counter.
    if (type(generation) is not int or generation < 1
            or native.get("status") != "NATIVE_MODEL_PROMOTED"
            or native.get("rollback_count", 0) != 0):
        raise ValueError("CANONICAL_GENERATION_IDENTITY_UNPROVEN")
    return {"generation": generation, "champion_sha256": actual,
            "state_source": "janus_model/state/JANUS_MODEL_STATE.json",
            "state_canonical_sha256": digest(native)}

def decide(state,evidence):
    generation=state["generation"]
    parent=state["champion_sha256"]
    if type(generation) is not int or generation<1 or not isinstance(parent,str) or not HEX.fullmatch(parent):raise ValueError("INVALID_CHAMPION_STATE")
    out={"schema":"janus.generation.controller.r1","generation":generation,"next_generation":generation+1,
         "champion_sha256":parent,"decision":"HOLD","production_authority":False,
         "next_champion_sha256":parent,"reasons":[]}
    for field in ("state_source","state_canonical_sha256"):
        if field in state:out[field]=state[field]
    if not isinstance(evidence,dict) or evidence.get("parent_sha256")!=parent or evidence.get("generation")!=generation+1:
        out["reasons"].append("MISSING_PARENT_BOUND_CANDIDATE");return out
    candidate=evidence.get("candidate_sha256")
    if not isinstance(candidate,str) or not HEX.fullmatch(candidate) or candidate==parent:
        out["reasons"].append("INVALID_CANDIDATE_IDENTITY");return out
    out["candidate_sha256"]=candidate
    for kind in ("hereditary_state","source_isolation","survive","independent_maat"):
        receipt=evidence.get(kind)
        if not valid_receipt(receipt,kind,parent,candidate):
            out["reasons"].append("MISSING_OR_INVALID_"+kind.upper());continue
        if receipt.get("status")=="FAIL":out["reasons"].append(kind.upper()+"_FAIL")
        elif receipt.get("status")!="PASS":out["reasons"].append(kind.upper()+"_HOLD")
        if kind=="hereditary_state" and not all(receipt.get(k) is True for k in ("weights_restored","adamw_restored","python_rng_restored","torch_rng_restored","batch_rng_restored","survive_maps_restored")):
            out["reasons"].append("INCOMPLETE_HEREDITARY_STATE")
        if kind=="source_isolation" and not all(receipt.get(k) is True for k in ("training_membership_proven","validation_membership_proven","spent_exam_excluded","semantic_disjointness_proven","pre_scoring_freeze_proven")):
            out["reasons"].append("SOURCE_ISOLATION_UNPROVEN")
        if kind=="independent_maat":
            exams=receipt.get("exams",{})
            if not isinstance(exams,dict) or any(exams.get(x)!="PASS" for x in EXAMS):
                out["reasons"].append("FIVE_EXAMS_NOT_ALL_PASS")
    if any(x.endswith("_FAIL") for x in out["reasons"]):out["decision"]="REJECT"
    elif not out["reasons"]:out["decision"]="ELIGIBLE_FOR_SEPARATE_ATOMIC_PROMOTION"
    # This controller never writes champion state. A protected, single-writer
    # promotion service must compare-and-swap the parent SHA before committing.
    return out

def enforce_r2_ocean_admission(report, evidence, root=ROOT):
    """Fail closed on the source-to-candidate join; never infer admission from CI success.

    This is an additional veto over the R1 decision, not a new controller or
    promotion authority. A future trusted producer must supply the exact
    independently verified receipt at the established runtime path.
    """
    if report["decision"] != "ELIGIBLE_FOR_SEPARATE_ATOMIC_PROMOTION":
        return report
    path = root / "ocean-admission.json"
    try:
        admission = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeError):
        admission = None
    parent = report["champion_sha256"]
    candidate = report["candidate_sha256"]
    valid = (valid_receipt(admission, "ocean_admission", parent, candidate)
             and admission.get("status") == "PASS"
             and admission.get("training_authorized") is True
             and admission.get("source_isolation_verified") is True
             and admission.get("independent_exam_exclusion_verified") is True
             and isinstance(admission.get("admission_run_id"), str)
             and admission["admission_run_id"].isdecimal()
             and isinstance(admission.get("producer_run_id"), str)
             and admission["producer_run_id"].isdecimal()
             and admission["admission_run_id"] != admission["producer_run_id"]
             and isinstance(admission.get("source_sha256"), str)
             and HEX.fullmatch(admission["source_sha256"]))
    if not valid:
        report["decision"] = "HOLD"
        report["reasons"].append("R2_OCEAN_ADMISSION_UNVERIFIED")
    return report

def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.getenv("GITHUB_REF")!="refs/heads/main":raise RuntimeError("MAIN_ACTIONS_ONLY")
    state=read_champion_state()
    evidence_path=ROOT/"candidate-evidence.json"
    evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
    report=enforce_r2_ocean_admission(decide(state,evidence),evidence)
    # CSTL is a separate mandatory shadow-admission lane, never a substitute for canonical exams.
    from tools.janus_generation_cstl_shadow_r1 import bind
    report["cstl_shadow_admission"]=bind(state,ROOT/"cstl-shadow-evidence.json")
    ROOT.mkdir(parents=True,exist_ok=True)
    report["sha256"]=digest(report)
    (ROOT/"decision.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("GENERATION_CONTROLLER_DECISION="+json.dumps(report,sort_keys=True))
if __name__=="__main__":main()

"""Read-only recovery of historical LIVE training group membership, not an exam freeze."""
import json,os,subprocess
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_live_experience_intake_r1 as intake
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

ROOT=Path("runtime/g67-maat-membership-r4")
def git(*args):
    return subprocess.check_output(["git",*args],timeout=30).decode()
def audit():
    contract=proof.load_protocol()
    observations=panels.verified_observations(contract)
    by_root={}
    for row in observations:by_root.setdefault(row["root"],[]).append(row)
    paths=git("ls-tree","-r","--name-only","HEAD","--","demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1").splitlines()
    plans=[p for p in paths if p.endswith("/plan.json") or p=="demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1/plan.json"]
    history=[];missing=[];claimed=set()
    for path in sorted(plans):
        try:
            obj=lane.published(Path(path))
            if not isinstance(obj.get("groups"),list):raise ValueError("NO_GROUPS")
            entries=[]
            for g in obj["groups"]:
                root=g["root"]
                source=lane.published(intake.ROOT/"candidates"/(root+".json"))
                intake.validate_candidate(source,root)
                if source["sha256"]!=g["receipt"] or source["identity"]!=g["identity"]:
                    raise ValueError("SOURCE_BIND")
                entries.append({"root":root,"source_receipt_sha256":g["receipt"],
                                "inventory_rows":len(by_root.get(root,[])),
                                "inventory_present":root in by_root})
                claimed.add(root)
            history.append({"path":path,"plan_sha256":obj["sha256"],
                            "groups":entries,"status":"VERIFIED_PLAN_GROUP_MEMBERSHIP_ONLY"})
        except (ValueError,KeyError,TypeError,FileNotFoundError) as e:
            missing.append({"path":path,"reason":type(e).__name__+":"+str(e)[:120]})
    overlap=sorted(claimed&set(by_root))
    report={"schema":"janus.maat.g67.historical_membership_audit.r4",
            "source":"committed LIVE_EXPERIENCE_TRAIN_R1 plans and sealed intake candidate receipts",
            "historical_plans":history,"unverified_plans":missing,
            "historical_training_group_roots":len(claimed),
            "inventory_group_roots":len(by_root),
            "overlapping_inventory_group_roots":len(overlap),
            "overlapping_roots":overlap,
            "membership_scope":"TRAINING_PLAN_GROUPS_NOT_PROOF_OF_EXECUTED_GRADIENT_INPUTS",
            "exact_training_task_membership_proven":False,
            "validation_membership_proven":False,"spent_exam_membership_proven":False,
            "future_exam_membership_proven":False,"freeze_proven":False,
            "candidate_scored":False,"exam_admitted":False,"maat_status":"HOLD",
            "next":"VERIFY_RESULT_TRACES_AND_EXACT_TRAINING_TASKS_THEN_PROSPECTIVE_POST_CANDIDATE_PANELS"}
    report["sha256"]=proof.sha(report)
    return report
def main():
    if any(os.getenv(k)!=v for k,v in (("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"),("GITHUB_REF","refs/heads/main"))):
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    r=audit();ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"receipt.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print("G67_MEMBERSHIP_SUMMARY="+json.dumps({k:v for k,v in r.items() if k not in ("historical_plans","overlapping_roots")},sort_keys=True))
if __name__=="__main__":main()

"""BELL R1.5: original measured MonkeyPatcher history and AGAPE advisory on a real incident."""
import argparse, base64, hashlib, importlib.util, json, pathlib, re, subprocess
from tools.beacon_external_receiver import seal, check
from tools.conductor_bell_r12 import ROOT, observe_cycle
from tools.conductor_organism_observation import gh_read
from janus_model.extensions import temporal_address as nimb

HIST="bb7f07d254a2f6da4418cca0b2a016633bc8d448"
CID="demiurge-20261209T232328Z-9afd296d"
MONKEY="1cb2d422d344459495b51b3b9243eb888efddaba"
AGAPE="9acd0415e31836ce7f6e885b84aa0dc88e87b1c07dad47acee725add77e9d412"
GUARDIAN="1b7a04e5c5010fc4250d5cea8b2e8b5a6a629696"

def req(ok,why):
    if not ok: raise ValueError(why)
def file(repo,path,ref):
    item=gh_read(f"repos/{repo}/contents/{path}?ref={ref}")
    req(isinstance(item,dict) and item.get("encoding")=="base64","SOURCE_UNKNOWN")
    raw=base64.b64decode("".join(item["content"].split()),validate=True)
    req(len(raw)==item["size"],"SOURCE_SIZE")
    blob=b"blob "+str(len(raw)).encode()+b"\0"+raw
    algo=hashlib.sha256 if len(item["sha"])==64 else hashlib.sha1
    req(algo(blob).hexdigest()==item["sha"],"BLOB_BINDING")
    return raw
def module(path,name):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def artifact(folder,name):
    matches=list(folder.rglob(name))
    req(len(matches)==1 and matches[0].is_file() and not matches[0].is_symlink() and matches[0].stat().st_size<2000000,"ARTIFACT_LAYOUT")
    return json.loads(matches[0].read_bytes())
def main():
    a=argparse.ArgumentParser();a.add_argument("--history",type=pathlib.Path,required=True);a.add_argument("--replayed",type=pathlib.Path,required=True);a.add_argument("--neural",type=pathlib.Path,required=True);a.add_argument("--out",type=pathlib.Path,required=True);v=a.parse_args()
    state=json.loads(file(ROOT,"demiurge/conductor/state/JANUS_CONDUCTOR_STATE.json",HIST))
    receipt=json.loads(file(ROOT,f"demiurge/conductor/runs/{CID}.json",HIST))
    incident=observe_cycle(state,receipt)
    req(incident["status"]=="VERIFIED_CHILD_FAILURE" and incident["failed_run_id"]==48430002400,"INCIDENT")
    original=artifact(v.history,"intake.json")
    replay=artifact(v.replayed,"intake.json")
    neural=artifact(v.neural,"exam.json")
    req(nimb.verified(original) and nimb.verified(replay) and original==replay,"MONKEY_ORIGINAL_REPLAY")
    req(nimb.verified(neural) and neural["sha256"]=="b4b0fc47abde613e130d82bec35d977792149bd7c5900ac89e9ef0c4e69592b5" and neural["status"]=="SHADOW_PASS" and neural["production_admission"] is False,"MONKEY_NEURAL_HISTORY")
    summary=original["summary"]
    req(summary["status"]=="HOLD_NEW_INDEPENDENT_DEFECTS_REQUIRED" and summary["new_training_rows"]==0 and summary["production_admission"] is False,"MONKEY_SCOPE")
    families=sorted({x["defect_family"] for x in original["pairs"]})
    req(families==["collection_membership_mutation_during_iteration"],"DEFECT_SCOPE")
    # Historical result does not justify a patch for a different incident.
    # Use the original AGAPE for an actual bounded read-only diagnosis proposal.
    root=v.out.parent/"bell-source";root.mkdir(parents=True,exist_ok=True)
    ag=root/"agape_conductor.py";ag.write_bytes(file("Hawkar-usls/Janus-AGAPE","agape/conductor.py",AGAPE))
    gp=root/"guardian/tools/nexus_guardian_ingress.py";gp.parent.mkdir(parents=True,exist_ok=True);gp.write_bytes(file("Hawkar-usls/Demi_Head","tools/nexus_guardian_ingress.py",GUARDIAN))
    m=module(ag,"original_agape_conductor")
    req(m.DEMIHEAD_SHA==GUARDIAN,"GUARDIAN_PIN")
    proposal={"schema":m.SCHEMA,"proposal_id":"bell-diagnosis-"+str(incident["failed_run_id"]),
        "consent_verified":None,"harm_reviewed":None,"reversible":True,
        "benefit_evidence_verified":False,"uncertainty_resolved":False,
        "affected_parties_reviewed":None,"stop_requested":False}
    advisory=m.route(proposal)
    guard=m.review(advisory,m.guardian_module(root/"guardian"))
    req(advisory["phase"]=="HOLD" and advisory["execution_permitted"] is False and guard["status"]=="GUARDIAN_ADVISORY_RECEIPT","AGAPE_GATE")
    report=seal({"schema":"janus.bell.r15.adaptive_regeneration.v1",
        "incident":incident,"monkey":{"source_commit":MONKEY,"history_sha256":original["sha256"],
        "replay_exact":True,"historical_summary":summary,"known_families":families,
        "neural_exam_sha256":neural["sha256"],"trained_correct":neural["trained_head"]["correct"],
        "algorithm_correct":neural["algorithm_correct"],"old_skill_losses":neural["old_skill_losses"],
        "new_incident_family":"transport_dispatch_failure","transfer_admitted":False,
        "patch_status":"HOLD_NEW_DEFECT_FAMILY_NO_MEASURED_PATCH"},
        "agape":{"source_commit":AGAPE,"guardian_commit":GUARDIAN,"proposal":proposal,
        "advisory":advisory,"guardian":guard},
        "anarchy":"HOLD_NO_PRODUCTION_ADMISSION","nimb":"HISTORICAL_EXPERIENCE_REPLAY_ONLY",
        "production_modified":False,"dispatch_count":0,"paid_calls":0,"authority_delta":0,"gs_delta":0})
    check(report)
    v.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("BELL_R15_REGENERATION",json.dumps({"status":"HOLD_PATCH_NOT_ADMITTED","monkey_replay_exact":True,"historical_pairs":summary["paired_observations"],"agape":advisory["phase"],"guardian":guard["status"],"sha256":report["sha256"]},sort_keys=True))
if __name__=="__main__": main()

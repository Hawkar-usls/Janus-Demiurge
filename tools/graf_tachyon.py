"""GRAF R1 — prospective relay update proposal, no release or dispatch authority."""
import argparse, hashlib, json, pathlib, math, os, re
from datetime import datetime, timezone
from tools.conductor_bell_r12 import ROOT, STATE, verify_cycle
from tools.conductor_bell_renewal import read_file
from tools.conductor_organism_observation import gh_read
from restored.module_integration_planner import plan
from janus_model.extensions.temporal_address import seal, verified
from tachyon_engine import TachyonEngine

CANDIDATE="81cc6832430ef6a5dc49fa6d0cadbcb5e027f6ab"
REFERENCE="36dcfb8267f925c8090ba5051be8c6574a2ffc8e"
EXPECTED={
    "full-first":"b7c9a99c44dd17bc9189ec108d9d2843df5259d044485c93c31688a7a3cc8c0f",
    "shallow-first":"55055e57745a71aa2385fb8ac463cadc7601432c7f429d03758866ac7d75fca6",
}
def req(x,code):
    if not x:raise ValueError(code)
def read_json(root):
    paths=list(root.rglob("CONDUCTOR_R3_METABOLISM.json"))
    req(len(paths)==1 and paths[0].is_file() and not paths[0].is_symlink() and paths[0].stat().st_size<2000000,"EXAM_ARTIFACT")
    return json.loads(paths[0].read_bytes())
def blob(path,ref):
    obj=gh_read(f"repos/{ROOT}/contents/{path}?ref={ref}")
    req(isinstance(obj,dict) and re.fullmatch("[0-9a-f]{40}",str(obj.get("sha"))),"SOURCE_BLOB")
    return obj["sha"]
def precommit(arms):
    ns=[]
    for name,report in arms.items():
        req(verified(report) and report["sha256"]==EXPECTED[name],"EXAM_SEAL")
        req(report["status"]=="PASS_EXACT_HISTORICAL_CHOICE_AND_TREE_PARITY" and report["production_modified"] is False and report["authority_delta"]==0,"EXAM_SCOPE")
        req(len(report["cycles"])==3 and all(len(c["decisions"])==5 and all(d["same_choice"] is True for d in c["decisions"]) for c in report["cycles"]),"EXAM_COVERAGE")
        value=(report["native_scoring_ns"]-report["singleton_ns"])/3e9
        req(math.isfinite(value) and value>0,"MEASURED_GAIN")
        ns.append(value)
    # Original engine must abstain without domain-trained weights; never call random action fallback.
    engine=TachyonEngine.__new__(TachyonEngine)
    engine.trained=False;engine.model=None
    req(engine.predict_outcome({}) is None,"UNTRAINED_TACHYON_MUST_ABSTAIN")
    return {"method":"PAIRED_OBSERVED_OPERATION_BASELINE_NOT_NEURAL_FORECAST",
        "estimated_gross_selection_seconds_saved_per_five_singleton_cycle":sum(ns)/len(ns),
        "observed_pair_range_seconds":[min(ns),max(ns)],
        "paired_runner_count":len(ns),
        "original_tachyon_source_sha256":hashlib.sha256(pathlib.Path("tachyon_engine.py").read_bytes()).hexdigest(),
        "tachyon_model_status":"HOLD_NO_DOMAIN_TRAINED_UPDATE_EFFECT_WEIGHTS",
        "net_cycle_seconds_saved":None,"regression_probability":None,"gs_gain":None,
        "forecast_scope":"selection operation only, not end-to-end; no automatic release"}
def main():
    a=argparse.ArgumentParser();a.add_argument("--full",type=pathlib.Path,required=True);a.add_argument("--shallow",type=pathlib.Path,required=True);a.add_argument("--out",type=pathlib.Path,required=True);v=a.parse_args()
    state=read_file(STATE,REFERENCE)
    receipt=read_file("demiurge/conductor/runs/"+state["last_cycle_id"]+".json",REFERENCE)
    prior=verify_cycle(state,receipt)
    model=read_file("janus_model/state/JANUS_MODEL_STATE.json",REFERENCE)
    req(re.fullmatch("[0-9a-f]{64}",str(model["checkpoint_sha256"])),"NIMB_CHECKPOINT")
    paths=["tools/demiurge_conductor.py","tests/test_demiurge_conductor.py"]
    candidate={x:blob(x,CANDIDATE) for x in paths}
    manifest=[{"id":"NIMB","dependencies":[]},{"id":"TACHYON","dependencies":["NIMB"]},{"id":"ModuleIntegrator","dependencies":[]},{"id":"GRAF","dependencies":["TACHYON","ModuleIntegrator"]},{"id":"CONDUCTOR","dependencies":["GRAF"]}]
    route=plan(manifest)
    req(route["status"]=="PLAN_ONLY" and set(route["order"])=={x["id"] for x in manifest},"INTEGRATION_PLAN")
    forecast=precommit({"full-first":read_json(v.full),"shallow-first":read_json(v.shallow)})
    report=seal({"schema":"janus.graf.tachyon.r1.prospective_update.v1","status":"SHADOW_FORECAST_PENDING_ADMISSION",
       "issued_at":datetime.now(timezone.utc).isoformat(),"forecast_run_id":os.environ["GITHUB_RUN_ID"],
       "reference_main_sha":REFERENCE,"previous_cell":prior,"inherited_checkpoint_sha256":model["checkpoint_sha256"],
       "candidate_head_sha":CANDIDATE,"candidate_blobs":candidate,"module_plan":route,
       "evidence_run":48493812010,"evidence_sha256":EXPECTED,"forecast":forecast,
       "resolution_contract":{"candidate_must_be_reviewed_and_merged":True,"exact_candidate_blobs_required":True,
          "future_cell_must_begin_after_forecast_artifact_publication":True,"required_observations":["exact_cycle_receipt","checkpoint_lineage","metabolism_metrics","protected_skill_exam"],"required_new_independent_measurements":2},
       "release_authorized":False,"dispatch_authorized":False,"production_modified":False,"paid_calls":0,"authority_delta":0,"gs_delta":0})
    req(verified(report),"GRAF_SEAL")
    v.out.parent.mkdir(parents=True,exist_ok=True);v.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("GRAF_TACHYON",json.dumps({"status":report["status"],"previous_cell":prior["cycle_id"],"candidate":CANDIDATE,"forecast":forecast,"sha256":report["sha256"]},sort_keys=True))
if __name__=="__main__":main()

"""R5.9A: preserve actual R5.8 state and build measured utility targets.
No training, external model calls, production promotion, or claimed prediction.
"""
import gzip, math, os
from pathlib import Path
from janus_model.extensions import native_continuity as c,native_portable as p
from tools import native_hereditary_optimization_r58 as h

SOURCE_RUN="48997147852"
D=h.DEST/"r59-evidence"
LAMBDA=1.0
MU=1.0
GAMMA=1e-6
def need(ok,why):
    if not ok:raise ValueError(why)
def utility(row):
    base,loss=row["baseline"],row["losses"]
    delta={k:loss[k]-base[k] for k in ("adaptive","anchor","additional")}
    need(all(math.isfinite(v) for v in delta.values()),"R59_NONFINITE")
    cost=row["gradient_updates"]
    value=-delta["adaptive"]-LAMBDA*max(0.,delta["anchor"])-MU*max(0.,delta["additional"])-GAMMA*cost
    return delta,value

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","R59_SCOPE")
    h.git("fetch","origin","main")
    plan=h.read(h.DEST/"plan.json");result=h.read(h.DEST/"result.json")
    need(p.verify(plan) and p.verify(result) and plan["run"]==result["run"]==SOURCE_RUN and result["plan_sha256"]==plan["sha256"],"R59_SOURCE")
    need(h.read(h.OUT/"plan.json")==plan and h.read(h.OUT/"result.json")==result,"R59_ARTIFACT_BIND")
    expected={(seed,arm) for seed in plan["seeds"] for arm in plan["arms"]}
    rows=result["arms"]
    need(len(rows)==len(expected)==14 and {(r["seed"],r["arm"]) for r in rows}==expected and sum(r["gradient_updates"] for r in rows)==result["gradient_updates"]==plan["maximum_updates"]==224,"R59_COMPLETE_MATRIX")
    need(result["matched_batches_per_seed"] is True and result["additional_holdout_distinct"] is True and plan["additional_sha256"]!=plan["holdout_sha256"],"R59_EVAL_SEPARATION")
    need(c.filehash(h.OUT/"additional.bin")==plan["additional_sha256"]==c.filehash(h.DEST/"additional.bin"),"R59_ADDITIONAL")
    cold_path=h.DEST/"cold.json";cold=None
    if cold_path.is_file():
        cold=h.read(cold_path)
        need(p.verify(cold) and cold["run"]==SOURCE_RUN and cold["result_sha256"]==result["sha256"] and len(cold["checked"])==14,"R59_COLD_BIND")
    if (D/"receipt.json").is_file():
        done=h.read(D/"receipt.json")
        need(p.verify(done) and done["result_sha256"]==result["sha256"],"R59_EXISTING_RECEIPT")
        for entry in done["archives"]:
            raw=(D/entry["file"]).read_bytes()
            need(p.digest(raw)==entry["compressed_sha256"] and p.digest(gzip.decompress(raw))==entry["wrapper_sha256"],"R59_EXISTING_ARCHIVE")
        print("R59_ALREADY_ARCHIVED=PASS");return
    D.mkdir(parents=True,exist_ok=False)
    archives=[];targets=[];files=[]
    for row in rows:
        need(p.verify(row) and row["plan_sha256"]==plan["sha256"] and row["gradient_updates"]==plan["steps_per_arm"] and row["missing_gradients"]==0,"R59_ROW")
        label=f'{row["seed"]}-{row["arm"]}'
        root=h.OUT/"arms"/label
        need(h.read(root/"receipt.json")==row and h.read(h.DEST/(label+".json"))==row,"R59_ROW_READBACK")
        path=root/"continuity/latest.json";receipt=row["continuity"]
        wrap=h.read(path);ident=wrap["manifest"]["identity"]
        need(p.verify(receipt) and ident["parent"]==plan["candidate"] and ident["heredity_plan_sha256"]==plan["sha256"] and ident["seed"]==row["seed"] and ident["heredity_arm"]==row["arm"] and ident["lr"]==row["lr"] and ident["train"]==plan["train_sha256"],"R59_PAYLOAD_ID")
        state,manifest=c.read(root/"continuity",ident,receipt["manifest_sha256"])
        need(manifest["payload_sha256"]==receipt["payload_sha256"] and len(state["trace"])==row["gradient_updates"] and p.digest(p.canonical(state["trace"]))==receipt["trace_sha256"],"R59_PAYLOAD")
        need(len(state["optimizer"]["state"])==28 and all(v["step"].item()==row["optimizer_end_step"] for v in state["optimizer"]["state"].values()),"R59_OPTIMIZER_STEP")
        if cold is not None:
            checked=[v for v in cold["checked"] if (v["seed"],v["arm"])==(row["seed"],row["arm"])]
            need(len(checked)==1 and checked[0]["payload_sha256"]==receipt["payload_sha256"] and checked[0]["optimizer_states"]==28,"R59_COLD_PAYLOAD")
        raw=path.read_bytes();compressed=gzip.compress(raw,compresslevel=6,mtime=0)
        need(gzip.decompress(compressed)==raw and len(compressed)<=c.MAX_FILE,"R59_ARCHIVE_ROUNDTRIP")
        dest=D/(label+".continuity.json.gz");c.atomic(dest,compressed);files.append(dest)
        archives.append({"file":dest.name,"arm":row["arm"],"seed":row["seed"],"compressed_bytes":len(compressed),"compressed_sha256":p.digest(compressed),"wrapper_sha256":p.digest(raw),"manifest_sha256":receipt["manifest_sha256"],"payload_sha256":receipt["payload_sha256"]})
        delta,u=utility(row)
        targets.append({"arm":row["arm"],"seed":row["seed"],"alpha":row["alpha"],"beta":row["beta"],"lr":row["lr"],"optimizer_start_step":row["optimizer_start_step"],"delta_loss":delta,"utility":u,"compute_steps":row["gradient_updates"],"measured_train_wall_ns":row["train_wall_ns"],"maat_gate":row["gate"]["promote"],"eligible":row["gate"]["promote"] and row["additional_improved"] and u>0,"receipt_sha256":row["sha256"]})
    # HOLD is a defined no-change control against the same parent, not a fake training run.
    for seed in plan["seeds"]:
        targets.append({"arm":"HOLD","seed":seed,"alpha":None,"beta":None,"lr":None,"delta_loss":{"adaptive":0.0,"anchor":0.0,"additional":0.0},"utility":0.0,"compute_steps":0,"measured_train_wall_ns":None,"maat_gate":None,"eligible":True,"kind":"unchanged_parent_control"})
    eligible=[a for a in plan["arms"] if all(t["eligible"] for t in targets if t["arm"]==a)]
    prior=h.read(h.PREV/"result.json")
    need(p.verify(prior) and prior["sha256"]==plan["prior_result_sha256"],"R59_RIVER_PREDECESSOR")
    # Repeated seeds on a single corpus do not establish independent contexts.
    # No fitting or calibrated p_hold before independent prospective data exist.
    evidence=p.seal({"schema":"janus.hereditary.utility.evidence.r59.v1","run":os.environ["GITHUB_RUN_ID"],"source_run":SOURCE_RUN,"result_sha256":result["sha256"],"prior_result_sha256":prior["sha256"],"plan_sha256":plan["sha256"],"cold_sha256":cold["sha256"] if cold else None,"archives":archives,"total_compressed_bytes":sum(x["compressed_bytes"] for x in archives),"targets":targets,"coefficients":{"lambda":LAMBDA,"mu":MU,"gamma_per_gradient_step":GAMMA},"retention_proxy":"additional EYE heldout; not a proven skill-retention or lifetime-unseen exam","observed_eligible_strategies":eligible,"observed_safe_action":"HOLD" if not eligible else "REVIEW_REQUIRED","prediction_status":"HOLD_INSUFFICIENT_INDEPENDENT_CONTEXTS","p_hold":None,"predictor_trained":False,"gradient_updates":0,"authority":False,"production_promotion":False,"independent_ego_attestation":None,"gs_delta":0})
    h.write(D/"receipt.json",evidence)
    h.publish(files+[D/"receipt.json"])
    print("R59_ARCHIVE_MAIN_READBACK=PASS",flush=True)
    print("R59_UTILITY_RESULT="+p.canonical({k:v for k,v in evidence.items() if k not in ("archives","targets")}).decode(),flush=True)
if __name__=="__main__":main()

"""Fresh-runner portability and organic failure scope audit, no provider calls."""
import json
from pathlib import Path
from tools.beacon_external_receiver import check,seal,sha
from tools.rubicon_teacher_distillation_r13d2 import read,forward,initial,STEPS,save
PARENT="95c12e955c749dfa9ba81204ac759aa676e03f8cd10cc14f1107c2d2af7990c6"
OFFLINE="7092acb7b490b7d60a27e899e5f651018577e1c1f81e9a3b79bce7e16dc48045"
def main():
    a=read("weights/parent.json");b=read("weights/offline.json")
    report=read("prior/result.json");d=read("holdout/data.json")
    assert a["sha256"]==PARENT and b["sha256"]==OFFLINE
    assert a["weights"]==initial() and b["steps"]==STEPS and a["dataset"]==b["dataset"]
    assert report["parent_sha"]==PARENT and report["offline_sha"]==OFFLINE and report["teacher_arm"] is None
    assert d["split"]=="holdout" and not set(b["train_keys"])&{r["key"] for r in d["rows"]}
    rows=[{**r,"parent":int(forward(a["weights"],r["x"])[1]>=.5),"offline":int(forward(b["weights"],r["x"])[1]>=.5)} for r in d["rows"]]
    assert rows==report["rows"]
    scores={k:sum(r[k]==r["y"] for r in rows) for k in ("parent","offline","weak","strong")}
    assert scores==report["scores"]=={"parent":16,"offline":28,"weak":4,"strong":28}
    # Complete input space for the six binary flags, not a real-defect exam.
    exhaustive=[]
    for i in range(64):
        x=[(i>>j)&1 for j in range(6)]
        y=int(not any(x))
        exhaustive.append({"x":x,"reference":y,"parent":int(forward(a["weights"],x)[1]>=.5),"offline":int(forward(b["weights"],x)[1]>=.5)})
    exhaustive_scores={k:sum(r[k]==r["reference"] for r in exhaustive) for k in ("parent","offline")}
    paths=list(Path("organic").rglob("RUBICON_ORGANIC_FAILURE_R13C.json"))
    assert len(paths)==1
    live=json.loads(paths[0].read_bytes());check(live)
    assert live["schema"]=="janus.rubicon.organic_failure.r13c.v1" and live["run_id"]=="48616788664"
    assert live["production_authority"] is False and live["provider_calls"]==0 and live["training_eligible_count"]==0
    assert len(live["selected"])==live["selected_count"]
    cases=[]
    for row in live["selected"]:
        assert row["status"]=="FAILURE_OBSERVED_CAUSE_UNVERIFIED"
        assert row["id"]==sha({"repo":row["repository"],"id":row["run_id"],"head":row["head"]})
        cases.append({"id":row["id"],"repository":row["repository"],"run_id":row["run_id"],"status":"HOLD_OUT_OF_SCOPE_NO_CAUSAL_LABEL","prediction":None})
    out={"schema":"janus.rubicon.r13d3.transfer.v1","status":"HOLD_TEACHER_AND_REAL_DEFECT_TRANSFER","parent_sha":PARENT,"offline_sha":OFFLINE,"source_report":report["sha256"],"restored_predictions_equal":True,"heldout_scores":scores,"exhaustive_scores":exhaustive_scores,"exhaustive_n":64,"exhaustive_rows":exhaustive,"exhaustive_scope":"BOOLEAN_FLAG_SPACE_NOT_REAL_DEFECTS","organic_source":live["sha256"],"organic_cases":cases,"organic_n":len(cases),"observed_repositories":live["observed_repositories"],"organic_training_eligible":0,"teacher_arm":None,"provider_calls":0,"new_weight_updates":0,"native_weights_changed":False,"independent_snap":False,"gs_delta":0,"ipc":None}
    save("transfer/result.json",out)
    print(json.dumps({k:v for k,v in out.items() if k!="exhaustive_rows"},sort_keys=True))
if __name__=="__main__":main()

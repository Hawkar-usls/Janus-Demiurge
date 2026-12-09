"""R2.5 independent-run causal memory recovery, with immutable registry checkpoint.
No prior trial acquisition, external admission, model training or production mutation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from monkey_patcher_r2_exam import load, causal_transfer_exam

REGISTRY_COMMIT="9f0af4de65a103a360e8ca7f69a698c4fc19361d"
REGISTRY_BLOB="86683bcc75ec7fa8d153628316f08ea5dc1f7734"
FILE="data/MONKEY_PATCHER_R2_5_CAUSAL_MEMORY_R24_48424630536.json"
SOURCE_RUN=48424630536
SOURCE_SHA="c0c857a6cebc5919a8a444a7806b3e69b3bfd099"
HISTORY_SHA="c9660090eccabdab379114acd78aa04a2dc280ed7a48cd68d05762489e88e699"
REPORTS={
    "seed41.json":("e511b3a8886de3381e3df2a023f0423e54b0cca82f1760cc0ae6e6e59eedfcfe","f180ee7093f9eef143e372f3caa1dacaad3ebb4a8d036edf7b31229821dc7435"),
    "seed83.json":("9c22dc3eca1add2a4672a48fce6a9b015f059321e2e99c1396673c280e2b856d","799615068bd3ff61e190b48b40019d3809ab6e703021833d5ac1194ff47fcb22"),
}
def sha(raw): return hashlib.sha256(raw).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--source-artifact",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run=int(os.environ["GITHUB_RUN_ID"])
    require(run!=SOURCE_RUN,"NOT_INDEPENDENT_RUN")
    raw=(a.registry/FILE).read_bytes()
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==REGISTRY_BLOB,"REGISTRY_BLOB")
    doc=json.loads(raw)
    require(doc["source"]["run_id"]==SOURCE_RUN and doc["source"]["head_sha"]==SOURCE_SHA,"SOURCE_IDENTITY")
    state=doc["history"]
    require(sha(json.dumps(state,sort_keys=True).encode())==HISTORY_SHA,"HISTORY_DIGEST")
    temporal=load("janus_reviewed_temporal_r25","janus_model/extensions/temporal_address.py")
    for name,(expected,seal) in REPORTS.items():
        b=(a.source_artifact/name).read_bytes()
        require(sha(b)==expected,"SOURCE_REPORT_BYTES")
        report=json.loads(b)
        require(report["sha256"]==seal and temporal.verified(report),"SOURCE_REPORT_SEAL")
        require(report["history"]==state,"SOURCE_HISTORY_MISMATCH")
        require(report["r2_4_causal_transfer"]["source_experience_sha256"]==HISTORY_SHA,"SOURCE_CHECKPOINT")
        require(report["r2_4_causal_transfer"]["retention_losses"]==0 and report["r2_4_causal_transfer"]["rollback_exact"],"SOURCE_RETENTION")
    patcher=load("janus_reviewed_monkey_r25","janus_genesis/monkey_patcher.py")
    integrator=load("janus_reviewed_integrator","janus_genesis/module_integrator.py",patcher.INTEGRATOR_BLOB)
    trend=load("janus_reviewed_trend_r25","restored/metric_trend_forecaster.py","62e81e319ab4a17bd4d98b873373f20e211a2472")
    cold=patcher.MonkeyPatcher(None)
    require(cold.select_candidate(trend.MetricTrendForecaster)["status"]=="HOLD","COLD_NOT_EMPTY")
    cold.load_state(state)
    selected=cold.select_candidate(trend.MetricTrendForecaster)
    require(selected["selected"]==patcher.PATCH_ID,"SELECTION_CHANGED")
    require(not next(r for r in selected["ranking"] if r["patch_id"]==patcher.NEGATIVE_CONTROL)["eligible"],"NEGATIVE_EXPERIENCE_LOST")
    # No experience_exam() invocation: only the restored checkpoint is used.
    result=causal_transfer_exam(cold,patcher,integrator,temporal,127)
    require(result["conditional_effect"]==1.0 and result["retention_losses"]==0 and result["rollback_exact"],"TRANSFER_REGRESSION")
    require(cold.save_state()==state,"UNEXPECTED_HISTORY_MUTATION")
    ledger=temporal.Ledger()
    origin=ledger.append("GENESIS","r24_"+str(SOURCE_RUN),{"parents":[],"checkpoint_sha256":HISTORY_SHA,"evidence_sha256":sha(raw),"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r25_"+str(run),{"parents":[origin["id"]],"checkpoint_sha256":HISTORY_SHA,"evidence_sha256":temporal.digest(result),"outcome":"OBSERVED"})
    require(temporal.Ledger(ledger.events).tip==ledger.tip,"NIMB_JOURNAL_REPLAY")
    receipt=temporal.seal({"schema":"janus.monkey_patcher.r25.cross_run.v1","status":"CROSS_RUN_CAUSAL_MEMORY_RESTORE_PASS","source_run":SOURCE_RUN,"current_run":run,"registry_commit":REGISTRY_COMMIT,"registry_blob":REGISTRY_BLOB,"history_sha256":HISTORY_SHA,"reacquisition_trials":0,"new_control_seed":127,"negative_experience_retained":True,"selection":selected,"transfer":result,"nimb_journal":ledger.document(),"production_admission":False,"gear_score_delta":0,"authority_delta":0})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    essence=load("janus_reviewed_essence_r25","tools/essence_v43_staging_rollback.py","12e8bd4007072e2c448f18b43736aa0738cb75b3")
    essence.immutable_json(a.out,receipt)
    print(json.dumps({"status":receipt["status"],"source_run":SOURCE_RUN,"current_run":run,"reacquisition_trials":0,"groups":result["groups"],"sha256":receipt["sha256"]},sort_keys=True))
if __name__=="__main__":main()

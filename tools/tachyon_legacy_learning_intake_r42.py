"""Read-only historical memory quarantine verifier; no fit or promotion."""
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

REG="Hawkar-usls/janus-meta-registry"
REF="2843e79047b914a118fcae51959ff4ff0e707a6a"
PATH="data/legacy-learning/r42/JGPT-NUMERIC-QUARANTINE-2026-12-11.json"
PIN="14398ef9691e6f6f2294121c71e3ecc0583f94345fe50cace13113c5a128ea7c"
COUNTS={"evolutionary":1103,"metric":512,"failure":32,"tachyon":143}
METRICS={
 "evolutionary":set("lr gain temperature n_embd n_head n_layer score val_loss diversity mutual_info_unbiased gap grad_norm_mean step_time_ms".split()),
 "metric":set("train_loss val_raw val_smooth honest_reward mi".split()),
 "failure":set("divergence prediction_error train_loss val_smooth".split())}
def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def valid_hash(x):return isinstance(x,str) and re.fullmatch("[a-f0-9]{64}",x) is not None
def require(ok,label):
    if not ok:raise ValueError(label)
def verify(d):
    require(d["sha256"]==PIN==digest({k:v for k,v in d.items() if k!="sha256"}),"PIN")
    require(d["schema"]=="janus.legacy.learning.numeric_quarantine.r42.v1" and d["training_admission"] is False and d["production_authority"] is False and d["gs_delta"]==0,"AUTHORITY")
    require(d["replay"]=="METADATA_ONLY_NO_TEXT_EXPORTED","REPLAY")
    require(set(d["sources"])=={"evolutionary_memory.json","metric_memory.json","failure_memory.json","replay_memory.json","tachyon_memory_state.json"},"SOURCE_LIST")
    require(all(valid_hash(v["sha256"]) and v["rows"]==v["exact_unique"] for v in d["sources"].values()),"SOURCE_MANIFEST")
    require(sum(v["rows"] for v in d["sources"].values())==2302,"SOURCE_COUNT")
    findings={}
    for name,count in COUNTS.items():
        rows=d[name];require(len(rows)==count,name+"_COUNT")
        require(len({r["record_sha256"] for r in rows})==count,name+"_EXACT_UNIQUE")
        dates=[];missing=0
        for i,r in enumerate(rows):
            require(r["index"]==i and valid_hash(r["record_sha256"]),name+"_IDENTITY")
            if name=="tachyon":
                require(set(r)=={"index","x","y","record_sha256"} and len(r["x"])==12 and all(finite(x) for x in r["x"]+[r["y"]]),"TACHYON_SHAPE")
                continue
            keys={"index","timestamp","record_sha256","metrics"}|({"procedural_core"} if name=="evolutionary" else {"cycle","rollback"} if name=="metric" else {"cycle"})
            require(set(r)==keys and set(r["metrics"])==METRICS[name],name+"_SCHEMA")
            require(all(v is None or finite(v) for v in r["metrics"].values()),name+"_NUMERIC")
            missing+=sum(v is None for v in r["metrics"].values())
            ts=dt.datetime.fromisoformat(r["timestamp"]);require(ts.tzinfo is not None,name+"_TIMEZONE");dates.append(ts)
            if name=="evolutionary":require(r["procedural_core"] is None or type(r["procedural_core"]) is bool,"PROCEDURAL")
            else:require(type(r["cycle"]) is int,"CYCLE")
            if name=="metric":require(type(r["rollback"]) is bool,"ROLLBACK")
        require(all(a<=b for a,b in zip(dates,dates[1:])),name+"_TIME_ORDER")
        findings[name]={"records":count,"missing_numeric_fields":missing,"timestamped":len(dates)}
    e=d["evolutionary"];m=d["metric"]
    findings["evolutionary"].update(procedural_true=sum(r["procedural_core"] is True for r in e),procedural_unknown=sum(r["procedural_core"] is None for r in e))
    findings["metric"].update(unique_cycle_ids=len({r["cycle"] for r in m}),cycle_reversals=sum(b["cycle"]<a["cycle"] for a,b in zip(m,m[1:])),rollback_true=sum(r["rollback"] for r in m))
    findings["tachyon"].update(feature_width=12,chronology="UNKNOWN",target_identity="UNKNOWN")
    return {"schema":"janus.tachyon.legacy_learning.intake.r42.v1","registry_commit":REF,"packet_sha256":PIN,"consumer_run":os.environ.get("GITHUB_RUN_ID"),"findings":findings,"source_original_bytes_independently_verified":False,"numerical_structure_verified":True,"corpus_identity_verified":False,"checkpoint_lineage_verified":False,"training_admitted_rows":0,"training_admission":False,"production_authority":False,"gs_delta":0}
def main():
    p=subprocess.run(["gh","api",f"repos/{REG}/contents/{PATH}?ref={REF}","-H","Accept: application/vnd.github.raw+json"],capture_output=True,timeout=30,check=True)
    require(len(p.stdout)<=1500000,"BOUND")
    result=verify(json.loads(p.stdout));result["sha256"]=digest(result)
    (Path(os.environ["RUNNER_TEMP"])/"legacy-learning-r42.json").write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("R42_LEGACY_ATTESTATION",json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

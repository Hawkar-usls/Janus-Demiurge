"""R1B-A: actual Tachyon learning on conservation outcomes, not semantic claims."""
from __future__ import annotations
import hashlib,json,math,os,statistics,subprocess,time,zlib
from pathlib import Path
from restored.ascended_demon_conservation import restore
from tools.demiurge_unified_memory_v2_consumer import validate,project
from tachyon_engine import TachyonEngine

PIN="c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
ROOT=Path("runtime/ascended-r1b")
SOURCE=Path("beetle-history")
def require(x,msg):
    if not x: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def write(name,x):
    b=canon(x)
    with (ROOT/name).open("xb") as f:f.write(b)
    return sha(b)
def features(p):
    # Only file metadata is used before compression; no target-derived features.
    return {"importance":.5,"prompt_len":math.log1p(p.stat().st_size)*10,
            "steps":6,"seed_mod":0,"cpu":0,"ram":0,"gpu":0,
            "event_type":"DEFAULT","style":""}
def measure(p):
    start=time.process_time_ns()
    b=p.read_bytes();packed=zlib.compress(b,6)
    decoded=restore(packed,sha(b),len(b))
    require(decoded==b and p.read_bytes()==b,"BYTE_INTEGRITY")
    elapsed=(time.process_time_ns()-start)/1e9
    return {"quality":1.0,"time":elapsed,"size":len(packed),"score":1-len(packed)/len(b),
            "source_sha256":sha(b),"source_bytes":len(b),"packed_bytes":len(packed)}
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    require(subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()==PIN,"SOURCE_PIN")
    verify=json.loads((ROOT/"memory-verify.json").read_bytes())
    packet=json.loads((ROOT/"demihead-packet.json").read_bytes())
    require(verify["sha256_integrity"]=="PASS" and verify["sqlite_integrity"]=="PASS","MEMORY_VERIFICATION")
    validate(packet,source_commit=verify["source_commit"],manifest_sha256=verify["source_manifest_sha256"])
    context=project(packet,source_commit=verify["source_commit"],manifest_sha256=verify["source_manifest_sha256"])
    require(packet["matches"],"NO_REAL_MEMORY_MATCHES")
    context_hash=write("demiurge-context.json",context)
    gate=(ROOT/"aifc-terminal.txt").read_text()
    require("AIFC_INTERNAL_TERMINAL_HANDOFF_V1 = PASS" in gate and "EXTERNAL_BOOTSTRAP_RATIFICATION = NOT_PERFORMED" in gate and "AIFC_V1_FROZEN = FALSE" in gate,"AIFC_BOUNDARY")
    # Real tracked corpus. Deterministic heldout partition by path, not a prospective claim.
    names=subprocess.check_output(["git","-C",str(SOURCE),"ls-files","-z","--","data/beetle-inbox","data/beetle-runtime"]).split(b"\0")
    files=[]
    seen=set()
    for raw in sorted(names):
        if not raw:continue
        p=SOURCE/os.fsdecode(raw)
        if p.is_symlink() or not p.is_file() or p.suffix not in {".json",".jsonl",".txt",".md"}:continue
        if not 0<p.stat().st_size<=1024*1024:continue
        digest=sha(p.read_bytes())
        if digest in seen:continue
        seen.add(digest);files.append(p)
    require(len(files)>=74,"INSUFFICIENT_DISJOINT_REAL_FILES")
    count=min(120,len(files))
    files=[files[i*(len(files)-1)//(count-1)] for i in range(count)]
    split=max(50,int(count*.72))
    train,test=files[:split],files[split:]
    require(len(test)>=20,"HOLDOUT_COUNT")
    plan={"schema":"janus.ascended.r1b.conservation_plan.v1","source_pin":PIN,
          "train":[str(p) for p in train],"test":[str(p) for p in test],
          "memory_packet_sha256":packet["packet_sha256"],"memory_context_sha256":context_hash,
          "aifc_terminal_sha256":sha(gate.encode()),"metric":"absolute error of actual byte-saving fraction",
          "baseline":"mean training byte-saving fraction","independent_custody":False}
    plan_hash=write("plan.json",plan)
    model_path=ROOT/"tachyon-conservation.joblib"
    require(not model_path.exists(),"CHECKPOINT_ALREADY_EXISTS")
    engine=TachyonEngine(model_path=str(model_path))
    require(engine.predict_outcome(features(train[0])) is None,"EXPECTED_FRESH_SPECIALIST")
    outcomes=[]
    for p in train:
        f=features(p);o=measure(p);engine.add_sample(f,o);outcomes.append(o)
    require(engine.train() and model_path.is_file(),"ORIGINAL_TACHYON_TRAINING_FAILED")
    weights_hash=sha(model_path.read_bytes())
    baseline=statistics.mean(o["score"] for o in outcomes)
    reloaded=TachyonEngine(model_path=str(model_path))
    predictions=[]
    for p in test:
        f=features(p);pred=engine.predict_outcome(f);again=reloaded.predict_outcome(f)
        require(pred is not None and pred==again and all(math.isfinite(v) for v in pred.values()),"WEIGHTS_RELOAD")
        predictions.append({"path":str(p),"features":f,"prediction":pred,"baseline":baseline})
    frozen_hash=write("frozen-predictions.json",{"plan_sha256":plan_hash,"weights_sha256":weights_hash,"predictions":predictions})
    # This is a local freeze before measuring heldout compression outcomes; not an external AIFC witness.
    errors=[];baseline_errors=[];rows=[]
    for p,pred in zip(test,predictions):
        o=measure(p)
        errors.append(abs(pred["prediction"]["score"]-o["score"]))
        baseline_errors.append(abs(baseline-o["score"]))
        rows.append({"path":str(p),"prediction":pred["prediction"],"observed":o})
    require(sha(model_path.read_bytes())==weights_hash,"WEIGHTS_MUTATED")
    mae=statistics.mean(errors);base=statistics.mean(baseline_errors)
    report={"schema":"janus.ascended.r1b.conservation_result.v1","run_id":os.getenv("GITHUB_RUN_ID"),
            "original_tachyon_invoked":True,"train_files":len(train),"heldout_files":len(test),
            "native_tachyon_mlp_trained":True,"weights_sha256":weights_hash,"reload_equal":True,
            "original_model_overwritten":False,"frozen_predictions_sha256":frozen_hash,
            "demihead_matches":len(packet["matches"]),"demihead_packet_sha256":packet["packet_sha256"],
            "memory_context_sha256":context_hash,"aifc_terminal_boundary_replayed":True,
            "independent_aifc_admission":False,"exact_roundtrips":len(train)+len(test),"source_delete_operations":0,
            "mae":mae,"baseline_mae":base,"prediction_improves_over_mean":mae<base,
            "semantic_utility_proven":False,"cross_attention_trained":False,"old_skill_retention_proven":False,
            "production_promotion":False,"gs_delta":0,"status":"HOLD_SEMANTIC_AND_INDEPENDENT_EXAM"}
    write("settlement.json",rows);write("result.json",report)
    print("ASCENDED_R1B",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()

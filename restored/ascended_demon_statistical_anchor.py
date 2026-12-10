"""R1C statistical anchor: original Tachyon learns residuals, never replaces the anchor blindly."""
from __future__ import annotations
import json,math,os,statistics,subprocess
from pathlib import Path
from restored.ascended_demon_r1b import PIN,SOURCE,features,measure,sha,canon,require
from tools.demiurge_unified_memory_v2_consumer import validate,project
from tachyon_engine import TachyonEngine

ROOT=Path("runtime/ascended-r1c-stat")
MEM=Path("runtime/ascended-r1b")
def put(name,obj):
    b=canon(obj)
    with (ROOT/name).open("xb") as f:f.write(b)
    return sha(b)
def files():
    require(subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()==PIN,"SOURCE_PIN")
    names=subprocess.check_output(["git","-C",str(SOURCE),"ls-files","-z","--","data/beetle-inbox","data/beetle-runtime"]).split(b"\0")
    rows=[];seen=set()
    for raw in sorted(names):
        if not raw:continue
        p=SOURCE/os.fsdecode(raw)
        if p.is_symlink() or not p.is_file() or p.suffix not in {".json",".jsonl",".txt",".md"}:continue
        if not 0<p.stat().st_size<=1024*1024:continue
        h=sha(p.read_bytes())
        if h not in seen:seen.add(h);rows.append(p)
    return rows
def clip(v):return min(1.,max(0.,v))
def mae(y,p):return statistics.mean(abs(a-b) for a,b in zip(y,p))
def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    verify=json.loads((MEM/"memory-verify.json").read_bytes())
    packet=json.loads((MEM/"demihead-packet.json").read_bytes())
    require(verify["sha256_integrity"]=="PASS" and verify["sqlite_integrity"]=="PASS","MEMORY_VERIFICATION")
    validate(packet,source_commit=verify["source_commit"],manifest_sha256=verify["source_manifest_sha256"])
    context=project(packet,source_commit=verify["source_commit"],manifest_sha256=verify["source_manifest_sha256"])
    require(packet["matches"],"NO_MEMORY")
    gate=(MEM/"aifc-terminal.txt").read_text()
    require("AIFC_INTERNAL_TERMINAL_HANDOFF_V1 = PASS" in gate and "EXTERNAL_BOOTSTRAP_RATIFICATION = NOT_PERFORMED" in gate,"AIFC_BOUNDARY")
    allfiles=files()
    require(len(allfiles)>=120,"PARENT_CORPUS")
    previous=[allfiles[i*(len(allfiles)-1)//119] for i in range(120)]
    # The 34 previously inspected R1B test files are never used for training,
    # validation, or the new test. R1A may have overlapping corpus ancestry.
    oldtrain=previous[:86]
    train=oldtrain[:64];val=oldtrain[64:]
    new=[p for p in allfiles if p not in set(previous)]
    if len(new)<20:
        report={"status":"HOLD_INSUFFICIENT_NEW_FILES","available":len(new),"gs_delta":0}
        put("result.json",report);print("ASCENDED_R1C_STAT",json.dumps(report));return
    n=min(64,len(new))
    test=[new[i*(len(new)-1)//(n-1)] for i in range(n)]
    require(not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test)),"SPLIT")
    plan=put("plan.json",{"source_pin":PIN,"train":[str(x) for x in train],"validation":[str(x) for x in val],"test":[str(x) for x in test],"excluded_r1b_test":[str(x) for x in previous[86:]],"objective":"MAE of compression fraction","alphas":[0,.125,.25,.5,1],"min_validation_relative_gain":.01,"historical_not_prospective":True,"memory_context_sha256":sha(canon(context))})
    outcomes=[measure(p) for p in train]
    y=[o["score"] for o in outcomes]
    mean=statistics.mean(y);median=statistics.median(y)
    anchor=put("statistical-anchor.json",{"schema":"janus.ascended.statistical_anchor.v1","mean":mean,"median":median,"fit_count":len(y),"plan_sha256":plan,"fallback":"mean","prediction_target":"compression_fraction"})
    model=ROOT/"tachyon-residual.joblib"
    engine=TachyonEngine(model_path=str(model))
    require(engine.predict_outcome(features(train[0])) is None,"FRESH_MODEL")
    for p,o in zip(train,outcomes):
        engine.add_sample(features(p),{**o,"score":o["score"]-mean})
    require(engine.train() and model.is_file(),"TACHYON_TRAIN")
    weight=sha(model.read_bytes())
    reload=TachyonEngine(model_path=str(model))
    def residual(p):
        f=features(p);a=engine.predict_outcome(f);b=reload.predict_outcome(f)
        require(a is not None and a==b and math.isfinite(a["score"]),"RELOAD")
        return a["score"]
    vr=[residual(p) for p in val];vy=[measure(p)["score"] for p in val]
    valmean=mae(vy,[mean]*len(vy));valmedian=mae(vy,[median]*len(vy))
    candidates={str(a):mae(vy,[clip(mean+a*r) for r in vr]) for a in (0,.125,.25,.5,1)}
    best=min((0,.125,.25,.5,1),key=lambda a:(candidates[str(a)],a))
    # Baseline is mandatory; validate neural correction against both mean and median.
    alpha=best if best and candidates[str(best)]<min(valmean,valmedian)*.99 else 0
    chosen_base=median if alpha==0 and valmedian<valmean else mean
    rule=put("frozen-policy.json",{"plan_sha256":plan,"anchor_sha256":anchor,"weights_sha256":weight,"alpha":alpha,"base":chosen_base,"base_kind":"median" if alpha==0 and valmedian<valmean else "mean","validation_mean_mae":valmean,"validation_median_mae":valmedian,"validation_candidates":candidates,"fallback_if_unavailable":True,"policy":"clip(base + alpha * residual)"})
    tr=[residual(p) for p in test]
    preds=[clip(chosen_base+alpha*r) for r in tr]
    raw=[clip(mean+r) for r in tr]
    freeze=put("frozen-predictions.json",{"policy_sha256":rule,"rows":[{"path":str(p),"selected":v,"mean":mean,"median":median,"unshrunk_residual":u} for p,v,u in zip(test,preds,raw)]})
    actual=[measure(p) for p in test];ty=[o["score"] for o in actual]
    mm=mae(ty,[mean]*len(ty));md=mae(ty,[median]*len(ty));selected=mae(ty,preds)
    report={"schema":"janus.ascended.r1c.statistical_anchor_result.v1","run_id":os.getenv("GITHUB_RUN_ID"),"train":len(train),"validation":len(val),"new_test":len(test),"r1b_test_excluded":34,"mean_mae":mm,"median_mae":md,"selected_mae":selected,"unshrunk_residual_mae":mae(ty,raw),"alpha":alpha,"statistical_anchor_selected":alpha==0,"anchor_value":chosen_base,"neural_gain_on_test":alpha>0 and selected<min(mm,md),"weights_sha256":weight,"weights_reloaded":True,"frozen_predictions_sha256":freeze,"memory_matches":len(packet["matches"]),"aifc_terminal_boundary_replayed":True,"independent_aifc":False,"exact_roundtrips":len(train)+len(val)+len(test),"source_delete_operations":0,"original_model_overwritten":False,"production_promotion":False,"semantic_utility_proven":False,"gs_delta":0,"status":"HOLD_NATIVE_SEMANTIC_AND_INDEPENDENT_EXAM"}
    require(sha(model.read_bytes())==weight,"WEIGHTS_CHANGED")
    put("settlement.json",actual);put("result.json",report)
    print("ASCENDED_R1C_STAT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()

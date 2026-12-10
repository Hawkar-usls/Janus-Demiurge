"""Resource forecasting adapter for the original TachyonEngine, shadow only.
Each route has separate models. No arbitrary external input or transport execution.
"""
import math,statistics
from pathlib import Path

MIN_TRAIN=50
MIN_VALIDATION=10
MIN_TEST=10

def features(row):
    # Only values known before dispatch. Use the engine's native feature slots.
    return {"importance":row["priority"],"prompt_len":row["prompt_chars"],
            "steps":row["session_cap"],"seed_mod":0,"cpu":0,"ram":0,"gpu":0,
            "event_type":"DEFAULT","style":"default"}

def fit_shadow(engine_factory, rows, model_path):
    # Caller must verify signed/hashed provenance and settlement independently.
    # No proxy costs, synthetic examples or post-outcome features accepted.
    if len({r["id"] for r in rows})!=len(rows): raise ValueError("REPLAY")
    if len({(r["route"],r["model"],r["task_family"]) for r in rows})>1: raise ValueError("DOMAIN_MIX")
    ordered=sorted(rows,key=lambda r:r["precommit_order"])
    if len({r["precommit_order"] for r in ordered})!=len(ordered): raise ValueError("ORDER")
    usable=[]
    for r in ordered:
        if not (r.get("billing_attested") is True and r.get("model_attested") is True and r.get("real") is True and r.get("prospective_precommit_verified") is True):
            continue
        if any(type(r[k]) not in (int,float) or not math.isfinite(r[k]) or r[k]<0 for k in ("credits","seconds","priority","prompt_chars","session_cap")): raise ValueError("METRIC")
        if r["seconds"]<=0 or not 0<=r["priority"]<=1 or type(r["success"]) is not bool: raise ValueError("METRIC")
        usable.append(r)
    engine=engine_factory(model_path=str(model_path))
    if engine.trained: raise ValueError("PARENT_OVERWRITE")
    if len(usable)<MIN_TRAIN+MIN_VALIDATION+MIN_TEST:
        assert engine.predict_outcome(features({"priority":.5,"prompt_chars":100,"session_cap":30})) is None
        return {"status":"HOLD_INSUFFICIENT_ATTESTED_HISTORY","eligible":len(usable),"trained":False,"prediction":None,"minimum":70}
    train=usable[:-20]; val=usable[-20:-10]; test=usable[-10:]
    # Each earlier settlement must exist before subsequent prediction.
    if max(r["settled_order"] for r in train)>=min(r["precommit_order"] for r in val) or max(r["settled_order"] for r in val)>=min(r["precommit_order"] for r in test): raise ValueError("TEMPORAL_OVERLAP")
    for r in train:
        engine.add_sample(features(r),{"quality":float(r["success"]),"time":r["seconds"],"size":0,"score":r["credits"]})
    if not engine.train(): raise RuntimeError("TRAIN")
    reload=engine_factory(model_path=str(model_path))
    anchor={"credits":statistics.median(r["credits"] for r in train),"seconds":statistics.median(r["seconds"] for r in train),"success":statistics.mean(r["success"] for r in train)}
    def predict(r):
        a=engine.predict_outcome(features(r)); b=reload.predict_outcome(features(r))
        if a is None or a!=b or not all(math.isfinite(a[k]) for k in ("quality","time","score")): raise ValueError("RELOAD")
        return {"credits":max(0,a["score"]),"seconds":max(0.001,a["time"]),"success":max(0,min(1,a["quality"]))}
    def err(rs,ps,k): return statistics.mean(abs(float(r[k])-p[k]) for r,p in zip(rs,ps))
    vp=[predict(r) for r in val]
    # Select per target on validation only; never trade safety for speed.
    chosen={k:err(val,vp,k)<err(val,[anchor]*len(val),k) for k in anchor}
    raw=[predict(r) for r in test]
    frozen=[{k:p[k] if chosen[k] else anchor[k] for k in anchor} for p in raw]
    # Historical replay only. External prospective commitment/settlement is separate.
    return {"status":"HOLD_PROSPECTIVE_EXAM","eligible":len(usable),"trained":True,"prediction":None,"validation_neural_selected":chosen,"test_mae":{k:err(test,frozen,k) for k in anchor},"anchor_test_mae":{k:err(test,[anchor]*len(test),k) for k in anchor},"execution_authority":False}

"""Checkpointable Beacon-inspired TACHYON sensory lab; not production/native inference."""
import hashlib,json,math,statistics,sys,urllib.request
from pathlib import Path
from tachyon_beacon_transfer import features,forecast,clip,HORIZONS,DIM
from tachyon_key_prequential import SOURCE,NoRedirect,digest

DAY=1796515200
STEP=3600
IDENTITY={"venue":"Binance Spot","instrument":"BTTCUSDT","cadence_seconds":STEP}
def empty():
    return {"schema":"janus.tachyon.sensory_state.v1","identity":IDENTITY,"last_slot":None,"last_receipt":None,"history":[],"pending":[],"weights":{str(k):[0.]*DIM for k in HORIZONS},"errors":[],"witness":[],"settlements":[],"unknown_count":0,"missed_targets":0}
def accept(s,ev):
    if ev["identity"]!=s["identity"]: raise ValueError("identity mismatch")
    t=ev["slot"]; receipt=ev["receipt"]
    if type(t) is not int or t%STEP or not isinstance(receipt,str) or len(receipt)!=64 or any(c not in "0123456789abcdef" for c in receipt): raise ValueError("invalid observation")
    if s["last_slot"]==t and s["last_receipt"]==receipt: return "DUPLICATE"
    if s["last_slot"] is not None and t!=s["last_slot"]+STEP: raise ValueError("nonconsecutive observation; explicit UNKNOWN required")
    y=ev["value"]
    if ev["status"]=="UNKNOWN":
        if y is not None: raise ValueError("unknown must not carry a value")
    elif ev["status"]!="OBSERVED" or type(y) not in (int,float) or not math.isfinite(y) or not 0<=y<=25: raise ValueError("invalid value")
    for p in list(s["pending"]):
        if p["target"]!=t: continue
        s["pending"].remove(p)
        if y is None:
            s["missed_targets"]+=1
            continue
        k=p["horizon"];w=s["weights"][k];x=p["features"];err=y-p["prediction"]
        recent=statistics.mean(s["errors"][-8:]) if s["errors"] else 0.
        lr=min(.15,.04*(1+recent))
        norm=1+sum(v*v for v in x)
        s["weights"][k]=[clip(a+lr*clip(err)*b/norm) for a,b in zip(w,x)]
        if k=="1": s["errors"]=(s["errors"]+[abs(err)])[-8:]
        s["settlements"].append({"target":t,"forecast_sha256":p["forecast_sha256"],"horizon":k,"actual":y,"loss":abs(err),"baseline_loss":abs(y-p["baseline"])})
    s["last_slot"]=t;s["last_receipt"]=receipt
    if y is None:
        s["unknown_count"]+=1
        s["history"]=[]
        return "UNKNOWN"
    s["history"]=(s["history"]+[y])[-12:]
    if len(s["history"])<4:return "WARMUP"
    h=s["history"];x=features(h);med=statistics.median(h[:-1]);mad=statistics.median(abs(v-med) for v in h[:-1]);z=abs(y-med)/max(.1,1.4826*mad)
    score=max(s["errors"][-1] if s["errors"] else 0.,z/3)
    predictions={str(k):forecast(s["weights"][str(k)],x,y) for k in HORIZONS}
    w={"issued":t,"observation_receipt":receipt,"history_sha256":digest(h),"weights_sha256":digest(s["weights"]),"forecasts":predictions,"robust_z":z,"m2r_recommended_interval_hours":1 if score>=1 else 2 if score>=.35 else 4}
    hsh=digest(w);s["witness"].append({"state":w,"sha256":hsh})
    for k in HORIZONS: s["pending"].append({"target":t+k*STEP,"horizon":str(k),"features":x[:],"prediction":predictions[str(k)],"baseline":y,"forecast_sha256":hsh})
    return "PREDICTED"
def events():
    with urllib.request.build_opener(NoRedirect()).open(SOURCE,timeout=20) as r:raw=r.read(1048577)
    if len(raw)>1048576:raise ValueError("size cap")
    doc=json.loads(raw);rows=doc["report"]["hourly"]
    assert doc["status"]=="FULL_ARCHIVE_PASS" and doc["report"]["symbol"]=="BTTCUSDT" and [r["utc_hour"] for r in rows]==list(range(24))
    source=hashlib.sha256(raw).hexdigest()
    return [{"identity":IDENTITY,"slot":DAY+i*STEP,"status":"OBSERVED","value":math.log1p(float(row["quote_volume"])),"receipt":digest({"source":source,"row":row})} for i,row in enumerate(rows)]
def pack(s):
    return {"schema":"janus.tachyon.checkpoint.v1","state":s,"sha256":digest(s)}
def restore(p):
    if p.get("schema")!="janus.tachyon.checkpoint.v1" or p.get("sha256")!=digest(p.get("state")):raise ValueError("checkpoint integrity")
    s=json.loads(json.dumps(p["state"],allow_nan=False))
    if s["identity"]!=IDENTITY or s["schema"]!="janus.tachyon.sensory_state.v1":raise ValueError("checkpoint identity")
    return s
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def controls(ev):
    s=empty()
    for e in ev[:8]:accept(s,e)
    before=digest(s)
    assert accept(s,ev[7])=="DUPLICATE" and digest(s)==before
    def rejects(event):
        try:accept(s,event)
        except ValueError:return digest(s)==before
        return False
    wrong=dict(ev[8],identity={"venue":"wrong","instrument":"BTTCUSDT","cadence_seconds":STEP})
    wrong2=dict(ev[8],slot=ev[9]["slot"])
    wrong3=dict(ev[8],status="UNKNOWN",value=0)
    assert rejects(wrong) and rejects(wrong2) and rejects(wrong3)
    cp=pack(s);cp["sha256"]="0"*64
    try:restore(cp)
    except ValueError:tamper=True
    else:tamper=False
    assert tamper
    old=digest(s["weights"]);unknown=dict(ev[8],status="UNKNOWN",value=None,receipt=digest({"unknown":ev[8]["slot"]}))
    assert accept(s,unknown)=="UNKNOWN" and digest(s["weights"])==old and s["history"]==[] and s["missed_targets"]>0
    return {"duplicate_idempotent":True,"cross_market_rejected":True,"gap_requires_unknown":True,"unknown_not_zero":True,"checkpoint_tamper_rejected":True,"unknown_no_training":True}
def main():
    ev=events()
    if sys.argv[1]=="produce":
        s=empty()
        for e in ev[:12]:accept(s,e)
        write("tachyon-state.json",pack(s))
        return
    s=restore(json.loads(Path("tachyon-state.json").read_text()))
    assert s["last_slot"]==ev[11]["slot"]
    control=empty()
    for e in ev:accept(control,e)
    for e in ev[12:]:accept(s,e)
    assert digest(s)==digest(control)
    metrics={}
    for k in HORIZONS:
        rows=[x for x in s["settlements"] if x["horizon"]==str(k)]
        metrics[str(k)]={"n":len(rows),"mae":statistics.mean(x["loss"] for x in rows),"persistence_mae":statistics.mean(x["baseline_loss"] for x in rows)}
    result={"schema":"janus.tachyon.sensory_resume.exam.v1","mode":"historical_shadow_cross_runner","source":SOURCE,"checkpoint_equivalence":True,"state_sha256":digest(s),"metrics":metrics,"controls":controls(ev),"status":"RESUME_PASS_ADMISSION_HOLD","native_neural_training":False,"live_mcp":False,"actual_adaptive_sampling":False,"gs_changed":False}
    write("tachyon-final-state.json",pack(s));write("tachyon-sensory-exam.json",result)
if __name__=="__main__":main()

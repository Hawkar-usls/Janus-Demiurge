"""KEY R5.1: causal multi-day neural source selection for new BTT/BTTC.
Public Binance/Gate spot data only. No 0xArchive credits or trading.
2026-12-06 exploratory day excluded from all splits."""
import json,hashlib,math,statistics,urllib.error,urllib.parse
from datetime import date,datetime,timezone
from pathlib import Path
import numpy as np
import key_bttc_crossvenue as src
DAYS=["2026-12-01","2026-12-02","2026-12-03","2026-12-04","2026-12-05"]
TASKS=[f"{task}/F{h}" for task in ("return_bps","log_quote_volume") for h in (1,2,3)]
SPLITS={"train":DAYS[:2],"validation":DAYS[2:3],"test":DAYS[3:]}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def write(p,x):Path(p).write_text(canonical(x)+"\n")
def load(day):
    start=int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())
    src.DAY=start;src.END=start+86400
    filename=f"BTTCUSDT-1m-{day}.zip"
    src.BIN="https://data.binance.vision/data/spot/daily/klines/BTTCUSDT/1m/"+filename
    archive_error=None
    try:
        fields=src.fetch(src.BIN+".CHECKSUM",4096).decode("ascii").strip().split()
        if len(fields)!=2 or fields[1].lstrip("*")!=filename or len(fields[0])!=64 or any(c not in "0123456789abcdef" for c in fields[0]):raise ValueError("invalid archive checksum")
        src.PIN=fields[0];a=src.binance()
        bin_proof={"method":"ZIP_CHECKSUM","sha256":src.PIN}
    except urllib.error.HTTPError as e:
        archive_error={"http":e.code}
        a={};hs=[]
        for t0 in (start,start+43200):
            q=urllib.parse.urlencode({"symbol":"BTTCUSDT","interval":"1m","startTime":t0*1000,"endTime":(t0+43200)*1000-1,"limit":1000})
            try:rows,h=src.jget("https://data-api.binance.vision/api/v3/klines?"+q)
            except urllib.error.HTTPError as err:raise ValueError(f"{day}: Binance archive HTTP {e.code}; public API HTTP {err.code}") from None
            hs.append(h)
            if not isinstance(rows,list):raise ValueError(f"{day}: Binance public API schema")
            for r in rows:
                t=int(r[0])//1000
                if t in a:raise ValueError("duplicate Binance API")
                a[t]={"close":float(r[4]),"base":float(r[5]),"quote":float(r[7]),"trades":int(r[8])}
        if set(a)!=set(range(start,start+86400,60)):raise ValueError(f"{day}: Binance API coverage")
        bin_proof={"method":"PUBLIC_REST","response_sha256":hs,"archive_error":archive_error}
    try:b,info=src.gate()
    except urllib.error.HTTPError as e:
        label="UNKNOWN";reason="UNKNOWN"
        try:
            body=json.loads(e.read(32768));x=body.get("label");msg=str(body.get("message","")).lower()
            if x in ("INVALID_PARAM_VALUE","INVALID_ARGUMENT","INVALID_CURRENCY","TOO_MANY_REQUESTS"):label=x
            if "too long ago" in msg or "too old" in msg:reason="HISTORY_TOO_OLD"
            elif "maximum" in msg and "points" in msg:reason="POINT_LIMIT"
            elif "time" in msg and ("range" in msg or "invalid" in msg):reason="TIME_RANGE"
        except Exception:pass
        raise ValueError(f"{day}: Gate HTTP {e.code} {label} {reason}") from None
    common=[t for t in sorted(a.keys()&b.keys()) if src.valid(a[t]) and src.valid(b[t])]
    if len(common)<1300:raise ValueError("inadequate aligned coverage")
    ratio=statistics.median(b[t]["close"]/a[t]["close"] for t in common)
    if not .8<ratio<1.2:raise ValueError("asset unit mismatch")
    receipt={"day":day,"binance":bin_proof,"gate":info,"aligned":len(common),"price_ratio_median":ratio,"binance_quote":sum(a[t]["quote"] for t in common),"gate_quote":sum(b[t]["quote"] for t in common)}
    rows=[]
    for t in common:
        past=[t-i*60 for i in range(4)]
        future=[t+i*60 for i in (1,2,3)]
        if min(past)<start or max(future)>=start+86400:continue
        if any(x not in a or x not in b or not src.valid(a[x]) or not src.valid(b[x]) for x in past):continue
        if any(x not in a or not src.valid(a[x]) for x in future):continue
        def feat(v):
            return [10000*math.log(v[x]["close"]/v[x-60]["close"]) for x in past[:3]]+[math.log1p(v[x]["quote"]) for x in past[:3]]
        x=feat(a)+feat(b)+[10000*math.log(b[t]["close"]/a[t]["close"])]
        y=[10000*math.log(a[q]["close"]/a[t]["close"]) for q in future]+[math.log1p(a[q]["quote"]) for q in future]
        base=[0.,0.,0.]+[math.log1p(a[t]["quote"])]*3
        rows.append({"day":day,"issued_close_utc":t+60,"target_close_utc":[q+60 for q in future],"x":x,"y":y,"base":base})
    if len(rows)<1200:raise ValueError("inadequate causal rows")
    return rows,receipt
def array(rows,k):return np.array([r[k] for r in rows],dtype=np.float64)
def predict(model,X):
    mask=np.asarray(model["mask"]);mu=np.asarray(model["xmean"]);sd=np.asarray(model["xscale"])
    xx=np.clip((X-mu)/sd,-8,8)*mask
    z=np.tanh(xx@np.asarray(model["w1"])+np.asarray(model["b1"]))
    return (z@np.asarray(model["w2"])+np.asarray(model["b2"]))*np.asarray(model["yscale"])+np.asarray(model["ymean"])
def fit(rows,dual):
    X=array(rows,"x");Y=array(rows,"y")
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
    ym=Y.mean(0);ys=Y.std(0);ys[ys<1e-8]=1
    mask=np.ones(13);mask[6:]=1 if dual else 0
    X=np.clip((X-mu)/sd,-8,8)*mask;Y=(Y-ym)/ys
    rng=np.random.default_rng(1488)
    W=rng.normal(0,.15,(13,12));B=np.zeros(12);V=rng.normal(0,.1,(12,6));C=np.zeros(6)
    initial=digest([W.tolist(),B.tolist(),V.tolist(),C.tolist()])
    steps=0
    for epoch in range(40):
        for idx in np.array_split(rng.permutation(len(X)),math.ceil(len(X)/64)):
            x=X[idx];y=Y[idx];z=np.tanh(x@W+B);p=z@V+C
            g=np.clip(p-y,-1,1)/len(idx)/6 # Huber derivative
            dz=(g@V.T)*(1-z*z)
            lr=.025/(1+epoch/40)
            dV=z.T@g+.0001*V;dC=g.sum(0);dW=x.T@dz+.0001*W*mask[:,None];dB=dz.sum(0)
            W-=lr*dW;B-=lr*dB;V-=lr*dV;C-=lr*dC;steps+=1
    model={"schema":"janus.key.r5.1.mlp.v1","source":"dual" if dual else "single","mask":mask.tolist(),"xmean":mu.tolist(),"xscale":sd.tolist(),"ymean":ym.tolist(),"yscale":ys.tolist(),"w1":W.tolist(),"b1":B.tolist(),"w2":V.tolist(),"b2":C.tolist(),"steps":steps,"initial_weights_sha256":initial,"final_weights_sha256":digest([W.tolist(),B.tolist(),V.tolist(),C.tolist()])}
    assert model["initial_weights_sha256"]!=model["final_weights_sha256"]
    return model
def evaluate(rows,models):
    X=array(rows,"x");Y=array(rows,"y");pred={"persistence":array(rows,"base"),**{k:predict(v,X) for k,v in models.items()}}
    return {k:{"mae":np.mean(abs(p-Y),axis=0).tolist(),"rmse":np.sqrt(np.mean((p-Y)**2,axis=0)).tolist(),"n":len(rows)} for k,p in pred.items()}
def select(v):
    out=[]
    for i in range(6):
        # Dual must beat both controls by 0.5% on validation, never select on test.
        base=min(("persistence","single"),key=lambda k:v[k]["mae"][i])
        out.append("dual" if v["dual"]["mae"][i]<.995*v[base]["mae"][i] else base)
    return out
def exam():
    # Structural guard: masked single-source prediction independent of all second-venue features.
    rows=[{"x":[float(i+j) for j in range(13)],"y":[float(i+j) for j in range(6)],"base":[0.]*6} for i in range(64)]
    a=fit(rows,False);x=array(rows,"x");z=x.copy();z[:,6:]+=1000
    assert np.array_equal(predict(a,x),predict(a,z))
    assert np.array_equal(predict(a,x),predict(json.loads(canonical(a)),x))
    return {"single_source_ablation":True,"serialization_equivalence":True}
def main():
    report={"schema":"janus.key.r5.1.crossvenue.neural.v1","status":"HOLD","admission":"HOLD","sources":["Binance BTTCUSDT","Gate BTT_USDT"],"splits":SPLITS,"excluded_exploratory_day":"2026-12-06","tasks":TASKS,"architecture":"13 inputs (7 masked for single), 12 tanh hidden, 6 outputs; equal parameter count","paid_operations":0,"trading_operations":0,"oxarchive_bttc":"UNCONFIRMED","gs_changed":False,"receipts":[]}
    try:
        report["controls"]=exam();data={};report["unavailable_days"]=[]
        for day in DAYS:
            report["current_day"]=day
            try:rows,receipt=load(day)
            except ValueError as err:
                if day=="2026-12-01" and "Gate HTTP 400" in str(err):
                    report["unavailable_days"].append({"day":day,"reason":str(err)})
                    print("R51_UNAVAILABLE "+canonical(report["unavailable_days"][-1]),flush=True)
                    continue
                raise
            data[day]=rows;report["receipts"].append(receipt)
            print("R51_DAY "+canonical(receipt),flush=True)
        actual={k:[d for d in days if d in data] for k,days in SPLITS.items()}
        if not actual["train"] or actual["validation"]!=SPLITS["validation"] or actual["test"]!=SPLITS["test"]:raise ValueError("required split unavailable")
        report["actual_splits"]=actual
        train=sum((data[d] for d in actual["train"]),[]);val=sum((data[d] for d in SPLITS["validation"]),[]);test=sum((data[d] for d in SPLITS["test"]),[])
        assert max(max(r["target_close_utc"]) for r in train)<=min(r["issued_close_utc"] for r in val)
        assert max(max(r["target_close_utc"]) for r in val)<=min(r["issued_close_utc"] for r in test)
        report["controls"]["chronological_split"]=True
        models={k:fit(train,k=="dual") for k in ("single","dual")}
        vm=evaluate(val,models);chosen=select(vm)
        # Publish source choices and immutable model hash before opening test evaluation.
        selection={"choices":dict(zip(TASKS,chosen)),"model_sha256":digest(models),"validation":vm}
        print("R51_SELECTION "+canonical(selection),flush=True)
        tm=evaluate(test,models);daily={d:evaluate(data[d],models) for d in SPLITS["test"]}
        candidates=[]
        for i,k in enumerate(TASKS):
            if chosen[i]=="dual" and all(v["dual"]["mae"][i]<min(v["single"]["mae"][i],v["persistence"]["mae"][i]) for v in daily.values()) and tm["dual"]["mae"][i]<min(tm["single"]["mae"][i],tm["persistence"]["mae"][i]):
                candidates.append(k)
        cp={"schema":"janus.key.r5.1.checkpoint.v1","models":models,"selection":selection,"identity":"new BTT/BTTC spot USDT, Binance+Gate","splits":actual}
        cp["sha256"]=digest(cp);write("r51-checkpoint.json",cp);write("r51-rows.json",data)
        report.update({"status":"NEURAL_HOLDOUT_COMPLETE","rows":{"train":len(train),"validation":len(val),"test":len(test)},"training_steps":{k:v["steps"] for k,v in models.items()},"weights":{k:{"initial":v["initial_weights_sha256"],"final":v["final_weights_sha256"]} for k,v in models.items()},"checkpoint_sha256":cp["sha256"],"selection":selection,"test":tm,"test_by_day":daily,"dual_candidates":candidates,"dual_candidates_count":len(candidates),"neural_training":True,"native_janus_core_changed":False})
        for k,m in models.items():print("R51_MODEL "+canonical({"name":k,"model":m}),flush=True)
    except Exception as e:report["error_type"]=type(e).__name__;report["error_reason"]=str(e)[:120] if type(e) is ValueError else None
    finally:
        write("r51-report.json",report);print("R51_REPORT "+canonical(report),flush=True)
    if report["status"]!="NEURAL_HOLDOUT_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()

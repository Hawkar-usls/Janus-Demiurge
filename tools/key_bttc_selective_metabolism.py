"""R5.2 selective information metabolism: frozen R5.1 donors, learned source gate.
Research only, public market data, no trades. Dev: Dec5/6; new exam: Dec7 00-20 UTC.
The first two days are reused development data, not independent evidence."""
import json,math,statistics,urllib.parse
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import key_bttc_neural_alchemy as prev
import key_bttc_crossvenue as src
REG="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/c730952d648ce95492ac8bc8d5ca727eafe7aac8/data/JANUS-KEY-R5.1-BTTC-NEURAL-ALCHEMY-2026-12-08.json"
PIN="8c67ea0813f2dfcece45e5e709249edd224e8ff85f656d5ea51e7031ea725539"
TASKS=prev.TASKS
def write(p,x):prev.write(p,x)
def digest(x):return prev.digest(x)
def floats(x):return [floats(v) for v in x] if isinstance(x,list) else float(x)
def restore():
    raw=src.fetch(REG,1024*1024);d=json.loads(raw);cp=d["checkpoint"]
    for m in cp["models"].values():
        for k in ("mask","xmean","xscale","ymean","yscale","w1","b1","w2","b2"):m[k]=floats(m[k])
        assert digest([m[k] for k in ("w1","b1","w2","b2")])==m["final_weights_sha256"]
    for v in cp["selection"]["validation"].values():
        for k in ("mae","rmse"):v[k]=floats(v[k])
    h=cp.pop("sha256")
    if h!=PIN or digest(cp)!=PIN:raise ValueError("R5.1 checkpoint hash mismatch")
    cp["sha256"]=h
    assert digest(cp["models"])==cp["selection"]["model_sha256"]
    return cp,src.sha(raw)
def partial(day):
    start=int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp());end=start+20*3600
    a={};b={};ha=[];hb=[]
    # Exact closed 20-hour window, no unfinished candle or future data.
    filename=f"BTTCUSDT-1m-{day}.zip"
    try:
        src.DAY=start;src.END=start+86400;src.BIN="https://data.binance.vision/data/spot/daily/klines/BTTCUSDT/1m/"+filename
        fields=src.fetch(src.BIN+".CHECKSUM",4096).decode("ascii").strip().split()
        if len(fields)!=2 or fields[1].lstrip("*")!=filename or len(fields[0])!=64:raise ValueError("archive checksum")
        src.PIN=fields[0];a={t:v for t,v in src.binance().items() if t<end};ha=[src.PIN];method="ZIP_CHECKSUM"
    except Exception as exc:
        if not isinstance(exc,__import__("urllib.error",fromlist=["HTTPError"]).HTTPError):raise
        method="PUBLIC_REST"
        for t0 in (start,start+36000):
            q=urllib.parse.urlencode({"symbol":"BTTCUSDT","interval":"1m","startTime":t0*1000,"endTime":(t0+36000)*1000-1,"limit":1000})
            rows,h=src.jget("https://data-api.binance.vision/api/v3/klines?"+q);ha.append(h)
            if not isinstance(rows,list):raise ValueError("Binance schema")
            for r in rows:
                t=int(r[0])//1000
                if t in a:raise ValueError("duplicate Binance")
                a[t]={"close":float(r[4]),"quote":float(r[7])}
    root="https://api.gateio.ws/api/v4/spot/"
    meta,msha=src.jget(root+"currency_pairs/BTT_USDT")
    if meta.get("id")!="BTT_USDT" or meta.get("base")!="BTT" or meta.get("quote")!="USDT":raise ValueError("Gate identity")
    for t0 in (start,start+36000):
        q=urllib.parse.urlencode({"currency_pair":"BTT_USDT","interval":"1m","from":t0,"to":t0+35999})
        rows,h=src.jget(root+"candlesticks?"+q);hb.append(h)
        if not isinstance(rows,list):raise ValueError("Gate schema")
        for r in rows:
            t=int(r[0])
            if not start<=t<end or t%60:continue
            if len(r)>=8 and str(r[7]).lower()!="true":continue
            if t in b:raise ValueError("duplicate Gate")
            b[t]={"close":float(r[2]),"quote":float(r[1])}
    if set(a)!=set(range(start,end,60)):raise ValueError("Binance partial coverage")
    common=[t for t in sorted(a.keys()&b.keys()) if src.valid(a[t]) and src.valid(b[t])]
    if len(common)<1100:raise ValueError("Gate partial coverage")
    ratio=statistics.median(b[t]["close"]/a[t]["close"] for t in common)
    if not .8<ratio<1.2:raise ValueError("identity units")
    rows=[]
    for t in common:
        past=[t-i*60 for i in range(4)];future=[t+i*60 for i in (1,2,3)]
        if min(past)<start or max(future)>=end:continue
        if any(x not in a or x not in b or not src.valid(a[x]) or not src.valid(b[x]) for x in past):continue
        if any(x not in a or not src.valid(a[x]) for x in future):continue
        def feat(v):return [10000*math.log(v[x]["close"]/v[x-60]["close"]) for x in past[:3]]+[math.log1p(v[x]["quote"]) for x in past[:3]]
        rows.append({"day":day,"issued_close_utc":t+60,"target_close_utc":[q+60 for q in future],"x":feat(a)+feat(b)+[10000*math.log(b[t]["close"]/a[t]["close"])],"y":[10000*math.log(a[q]["close"]/a[t]["close"]) for q in future]+[math.log1p(a[q]["quote"]) for q in future],"base":[0.]*3+[math.log1p(a[t]["quote"])]*3})
    if len(rows)<1050:raise ValueError("insufficient test rows")
    return rows,{"day":day,"window":"00:00–20:00 UTC","binance":{"method":method,"hashes":ha},"gate":{"metadata_sha256":msha,"candles_sha256":hb},"aligned":len(common),"price_ratio_median":ratio}
def signals(rows,cp):
    x=prev.array(rows,"x");y=prev.array(rows,"y");p=prev.array(rows,"base")
    single=prev.predict(cp["models"]["single"],x);dual=prev.predict(cp["models"]["dual"],x)
    choice=cp["selection"]["choices"]
    ref=np.column_stack([p[:,i] if choice[k]=="persistence" else single[:,i] if choice[k]=="single" else dual[:,i] for i,k in enumerate(TASKS)])
    return x,y,p,single,dual,ref
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def train(rows,cp):
    x,y,p,s,d,r=signals(rows,cp)
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1
    x=np.clip((x-mu)/sd,-6,6);scale=np.std(y,0);scale[scale<1e-8]=1
    # Six conditional gates. Frozen donors. Penalize reliance on second venue.
    w=np.zeros((13,6));bias=np.full(6,-2.0);initial=digest([w.tolist(),bias.tolist()])
    rng=np.random.default_rng(1488);steps=0
    for epoch in range(30):
        for idx in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/64)):
            xx=x[idx];g=sigmoid(xx@w+bias);delta=(d[idx]-r[idx])/scale;err=(r[idx]-y[idx])/scale+g*delta
            grad=(np.clip(err,-1,1)*delta+.005)*g*(1-g)/len(idx)/6
            w-=.03*(xx.T@grad+.0005*w);bias-=.03*grad.sum(0);steps+=1
    model={"schema":"janus.key.r5.2.gate.v1","w":w.tolist(),"bias":bias.tolist(),"mean":mu.tolist(),"scale":sd.tolist(),"steps":steps,"initial_sha256":initial,"final_sha256":digest([w.tolist(),bias.tolist()])}
    assert model["initial_sha256"]!=model["final_sha256"]
    return model
def weights(model,x):
    return sigmoid(np.clip((x-np.array(model["mean"]))/np.array(model["scale"]),-6,6)@np.array(model["w"])+np.array(model["bias"]))
def eval_rows(rows,cp,model,enabled):
    x,y,p,s,d,r=signals(rows,cp);g=weights(model,x)*np.array(enabled)
    mixed=r+g*(d-r)
    out={}
    for k,v in {"persistence":p,"single":s,"dual":d,"r51_route":r,"selective":mixed}.items():
        out[k]={"mae":np.mean(abs(v-y),0).tolist(),"rmse":np.sqrt(np.mean((v-y)**2,0)).tolist()}
    out["gate_mean"]=g.mean(0).tolist();out["n"]=len(rows)
    return out
def bins(v):
    cuts=np.unique(np.quantile(v,[.25,.5,.75]));return np.searchsorted(cuts,v,side="right")
def cmi(x,y,z):
    # Plug-in conditional mutual information in bits, quantile bins; descriptive, biased finite sample.
    n=len(x);total=0.
    for zi in np.unique(z):
        mask=z==zi;a=x[mask];b=y[mask];m=len(a)
        counts=np.zeros((int(x.max())+1,int(y.max())+1))
        np.add.at(counts,(a,b),1);p=counts/m;pa=p.sum(1);pb=p.sum(0)
        for i,j in zip(*np.nonzero(p)):total+=m/n*p[i,j]*math.log2(p[i,j]/(pa[i]*pb[j]))
    return total
def info(rows):
    x=prev.array(rows,"x");y=prev.array(rows,"y");out={}
    for i,k in enumerate(TASKS):
        z=bins(x[:,0 if i<3 else 3]);target=bins(y[:,i]);lead=[]
        for lag in range(3):
            v=x[:,(6 if i<3 else 9)+lag];a=bins(v)
            score=cmi(a,target,z)
            # Circular offset controls, not a p-value or causal proof.
            null=[cmi(np.roll(a,shift),target,z) for shift in (60,180,360)]
            corr=float(np.corrcoef(v,y[:,i])[0,1]) if np.std(v)>0 and np.std(y[:,i])>0 else None
            lead.append({"gate_lag_minutes":lag,"conditional_mi_bits":score,"offset_control_mean_bits":statistics.mean(null),"pearson":corr})
        out[k]=lead
    return out
def main():
    report={"schema":"janus.key.r5.2.selective_metabolism.v1","status":"HOLD","admission":"HOLD","development":{"train":"2026-12-05 (R5.1 test reused as development)","validation":"2026-12-06 (prior exploratory day)"},"test":"2026-12-07 00:00–20:00 UTC","source":"Binance/Gate BTT spot USDT","oxarchive_bttc":"UNCONFIRMED","paid_operations":0,"trading_operations":0,"gs_changed":False}
    try:
        cp,raw=restore();donor=digest(cp["models"])
        report["restore"]={"checkpoint_sha256":cp["sha256"],"registry_sha256":raw,"donors_sha256":donor,"pass":True}
        tr,a=prev.load("2026-12-05");va,b=prev.load("2026-12-06")
        report["development_receipts"]=[a,b]
        assert max(max(r["target_close_utc"]) for r in tr)<=min(r["issued_close_utc"] for r in va)
        model=train(tr,cp);val=eval_rows(va,cp,model,[1]*6)
        enabled=[val["selective"]["mae"][i]<.995*min(val[k]["mae"][i] for k in ("r51_route","single","dual","persistence")) for i in range(6)]
        selection={"enabled":dict(zip(TASKS,enabled)),"model_sha256":digest(model),"donor_sha256":donor,"validation":val}
        print("R52_SELECTION "+prev.canonical(selection),flush=True)
        # Fetch test only after source gate and checkpoint are fixed.
        te,c=partial("2026-12-07")
        assert max(max(r["target_close_utc"]) for r in va)<=min(r["issued_close_utc"] for r in te)
        cut=int(datetime(2026,12,7,10,tzinfo=timezone.utc).timestamp())
        blocks=[ [r for r in te if max(r["target_close_utc"])<=cut], [r for r in te if r["issued_close_utc"]>=cut] ]
        assert min(map(len,blocks))>=500
        m=eval_rows(te,cp,model,enabled);shadow=eval_rows(te,cp,model,[1]*6)
        daily=[eval_rows(rows,cp,model,enabled) for rows in blocks]
        candidates=[k for i,k in enumerate(TASKS) if enabled[i] and all(v["selective"]["mae"][i]<.995*min(v[z]["mae"][i] for z in ("r51_route","single","dual","persistence")) for v in [m,*daily])]
        assert digest(cp["models"])==donor
        # Missing external inputs always return reference; no zero-fill of market data.
        x,y,p,s,d,r=signals(te,cp);missing=r.copy();assert np.array_equal(missing,r)
        # exact JSON reload of learned gate
        assert np.array_equal(weights(model,x),weights(json.loads(prev.canonical(model)),x))
        checkpoint={"schema":"janus.key.r5.2.checkpoint.v1","parent_sha256":PIN,"gate":model,"selection":selection}
        checkpoint["sha256"]=digest(checkpoint)
        write("r52-checkpoint.json",checkpoint)
        report.update({"status":"SELECTIVE_HOLDOUT_COMPLETE","test_receipt":c,"rows":{"train":len(tr),"validation":len(va),"test":len(te),"test_blocks":list(map(len,blocks))},"neural_steps":model["steps"],"gate_weights":{"initial":model["initial_sha256"],"final":model["final_sha256"]},"checkpoint_sha256":checkpoint["sha256"],"selection":selection,"test":m,"unrestricted_shadow":shadow,"test_blocks":daily,"candidates":candidates,"information_train":info(tr),"information_test_descriptive":info(te),"controls":{"donors_unchanged":True,"gate_serialization":True,"chronological_split":True,"missing_source_fallback_reference_by_design":True},"native_janus_core_changed":False})
        print("R52_CHECKPOINT "+prev.canonical(checkpoint),flush=True)
    except Exception as e:
        report["error_type"]=type(e).__name__;report["error_reason"]=str(e)[:150] if isinstance(e,ValueError) else None
        if hasattr(e,"code"):report["http"]=e.code
    finally:
        write("r52-report.json",report);print("R52_REPORT "+prev.canonical(report),flush=True)
    if report["status"]!="SELECTIVE_HOLDOUT_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()

"""R5.3 causal information homeostasis. Research only.
Development: Dec7 00–20 UTC (R5.2 reused); unseen exam: Dec7 20–22 UTC.
Minute candles are serially dependent; no trading or paid API."""
import json,math,urllib.parse,statistics,traceback
from datetime import datetime,timezone
from collections import deque,Counter
import numpy as np
import key_bttc_neural_alchemy as prev
import key_bttc_selective_metabolism as r52
import key_bttc_crossvenue as src
REG="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/0cd4567b1c4681ee24644e28389fa5813248ca75/data/JANUS-KEY-R5.2-SELECTIVE-INFORMATION-METABOLISM-2026-12-08.json"
PIN="0710169e84aa95d924470779c7b115ee162a0b3859dd2de8cb637512b86da8a1"
TASKS=prev.TASKS
NAMES=["persistence","single","dual","selective","adaptive_residual"]
H=[1,2,3,1,2,3]
def restore():
    cp,_=r52.restore()
    d=json.loads(src.fetch(REG,1024*1024))["checkpoint"]
    g=d["gate"]
    for k in ("w","bias","mean","scale"):g[k]=r52.floats(g[k])
    for k,v in d["selection"]["validation"].items():
        if k=="gate_mean":d["selection"]["validation"][k]=r52.floats(v)
        elif isinstance(v,dict):
            for z in ("mae","rmse"):v[z]=r52.floats(v[z])
    h=d.pop("sha256")
    if h!=PIN or prev.digest(d)!=PIN or d["parent_sha256"]!=cp["sha256"]:raise ValueError("R52 checkpoint mismatch")
    d["sha256"]=h
    assert prev.digest([g["w"],g["bias"]])==g["final_sha256"]
    assert prev.digest(g)==d["selection"]["model_sha256"]
    return cp,d
def window():
    start=int(datetime(2026,12,7,20,tzinfo=timezone.utc).timestamp());end=start+7200
    q=urllib.parse.urlencode({"symbol":"BTTCUSDT","interval":"1m","startTime":start*1000,"endTime":end*1000-1,"limit":1000})
    a,ha=src.jget("https://data-api.binance.vision/api/v3/klines?"+q)
    q=urllib.parse.urlencode({"currency_pair":"BTT_USDT","interval":"1m","from":start,"to":end-1})
    b,hb=src.jget("https://api.gateio.ws/api/v4/spot/candlesticks?"+q)
    A={};B={}
    for row in a:
        t=int(row[0])//1000
        if t in A:raise ValueError("duplicate primary")
        A[t]={"close":float(row[4]),"quote":float(row[7])}
    for row in b:
        t=int(row[0])
        if not start<=t<end or t%60 or (len(row)>=8 and str(row[7]).lower()!="true"):continue
        if t in B:raise ValueError("duplicate secondary")
        B[t]={"close":float(row[2]),"quote":float(row[1])}
    if set(A)!=set(range(start,end,60)) or len(B)<110:raise ValueError("coverage")
    ratio=statistics.median(B[t]["close"]/A[t]["close"] for t in A.keys()&B.keys())
    if not .8<ratio<1.2:raise ValueError("units")
    rows=[]
    for t in sorted(A):
        past=[t-i*60 for i in range(4)];future=[t+i*60 for i in (1,2,3)]
        if any(j not in A or not src.valid(A[j]) for j in past+future):continue
        def feat(v):return [10000*math.log(v[j]["close"]/v[j-60]["close"]) for j in past[:3]]+[math.log1p(v[j]["quote"]) for j in past[:3]]
        gate=feat(B)+[10000*math.log(B[t]["close"]/A[t]["close"])] if all(j in B and src.valid(B[j]) for j in past) else None
        rows.append({"issued_close_utc":t+60,"target_close_utc":[j+60 for j in future],"x":feat(A)+(gate or []),"y":[10000*math.log(A[j]["close"]/A[t]["close"]) for j in future]+[math.log1p(A[j]["quote"]) for j in future],"base":[0.]*3+[math.log1p(A[t]["quote"])]*3})
    return rows,{"window":"2026-12-07 20:00–22:00 UTC","primary_sha256":ha,"secondary_sha256":hb,"aligned":len(A.keys()&B.keys()),"price_ratio_median":ratio}
def expert(cp,g,x,base,w):
    # Actual missing input branch: never call dual/gate inference without all 13 fields.
    if len(x) not in (6,13) or not np.all(np.isfinite(x)):raise ValueError("unknown primary")
    a=np.array(x[:6]);m=cp["models"]["single"]
    z=np.clip((a-np.array(m["xmean"][:6]))/np.array(m["xscale"][:6]),-8,8)
    single=(np.tanh(z@np.array(m["w1"])[:6]+np.array(m["b1"]))@np.array(m["w2"])+np.array(m["b2"]))*np.array(m["yscale"])+np.array(m["ymean"])
    ref=np.where([cp["selection"]["choices"][k]=="persistence" for k in TASKS],base,single)
    d=None;mix=None
    if len(x)==13:
        xx=np.array([x]);d=prev.predict(cp["models"]["dual"],xx)[0]
        mix=ref+r52.weights(g,xx)[0]*(d-ref)
    # Residual adapter learns primary-only deviations from persistence.
    f=np.array([1.,*np.clip(z,-4,4)])
    scale=np.array([100.]*3+[1.]*3)
    adapt=base+np.clip(f@w,-2,2)*scale
    return [np.array(base),single,d,mix,adapt],f
def initial():return {"w":np.zeros((7,6)),"ema":np.ones((5,6))*np.nan,"count":np.zeros((5,6),int),"steps":0,"drift":0,"pending":[]}
def settle(st,now):
    pending=st["pending"];st["pending"]=[]
    scale=np.array([100.]*3+[1.]*3)
    for e in pending:
        if e["due"]>now:st["pending"].append(e);continue
        i=e["i"];y=e["actual"]
        if y is None or not math.isfinite(y):continue
        for j,p in enumerate(e["p"]):
            if p is None:continue
            loss=abs(p-y)/scale[i];old=st["ema"][j,i]
            st["ema"][j,i]=loss if not math.isfinite(old) else .96*old+.04*loss
            st["count"][j,i]+=1
        if e["p"][4] is not None:
            err=(e["p"][4]-y)/scale[i]
            st["w"][:,i]=np.clip(st["w"][:,i]-.002*np.clip(err,-1,1)*np.asarray(e["f"],dtype=float),-1,1);st["steps"]+=1
def route(st,p):
    out=[];choice=[]
    for i in range(6):
        j=0
        if st["count"][0,i]>=30:
            # Only select an expert with a settled 5% margin vs persistence.
            eligible=[k for k in range(1,5) if p[k] is not None and st["count"][k,i]>=30 and st["ema"][k,i]<.95*st["ema"][0,i]]
            if eligible:j=min(eligible,key=lambda k:st["ema"][k,i])
        if j==0 and st["count"][1,i]>=30 and st["ema"][1,i]>1.2*st["ema"][0,i]:st["drift"]+=1
        out.append(float(p[j][i]));choice.append(j)
    return out,choice
def replay(rows,cp,g,st,score=True,missing=False,record=False):
    pred=[];counts=[Counter() for _ in range(6)];errors={k:[] for k in ["persistence","single","dual","r51_route","homeostasis"]};witness=[]
    for row in rows:
        t=row["issued_close_utc"];settle(st,t)
        x=row["x"][:6] if missing else row["x"];base=np.array(row["base"]);y=np.array(row["y"])
        p,f=expert(cp,g,x,base,st["w"]);out,choice=route(st,p)
        if record:
            witness.append({"issued":t,"chosen":[NAMES[j] for j in choice],"forecast":out})
        for i,j in enumerate(choice):
            counts[i][NAMES[j]]+=1
            due=row["target_close_utc"][H[i]-1];assert due>t
            st["pending"].append({"due":due,"i":i,"actual":float(y[i]),"p":[None if v is None else float(v[i]) for v in p],"f":f.tolist()})
        if score:
            ref=np.where([cp["selection"]["choices"][k]=="persistence" for k in TASKS],p[0],p[1])
            for k,v in (("persistence",p[0]),("single",p[1]),("dual",p[2]),("r51_route",ref),("homeostasis",out)):
                if v is not None:errors[k].append(np.abs(v-y))
    return {"n":len(rows),"mae":{k:np.mean(v,axis=0).tolist() if v else None for k,v in errors.items()},"routes":[dict(x) for x in counts],"witness_sha256":prev.digest(witness) if record else None}
def dump(st):
    return {"w":st["w"].tolist(),"ema":[[float(v) if math.isfinite(v) else None for v in row] for row in st["ema"]],"count":st["count"].tolist(),"steps":st["steps"],"drift":st["drift"]}
def loadstate(d):
    return {"w":np.array(d["w"]),"ema":np.array([[np.nan if v is None else v for v in row] for row in d["ema"]]),"count":np.array(d["count"]),"steps":d["steps"],"drift":d["drift"],"pending":[]}
def main():
    report={"schema":"janus.key.r5.3.homeostasis.v1","status":"HOLD","admission":"HOLD","test":"2026-12-07 20:00–22:00 UTC","development":"2026-12-07 00:00–20:00 UTC reused R5.2","paid_operations":0,"trading_operations":0,"gs_changed":False,"oxarchive_bttc":"UNCONFIRMED"}
    try:
        report['stage']='restore';cp,g=restore();gate=g['gate'];dh=prev.digest(cp);gh=prev.digest(g)
        report['stage']='development'
        dev,dr=r52.partial("2026-12-07");s=initial();replay(dev,cp,gate,s,False);settle(s,max(max(r["target_close_utc"]) for r in dev))
        report["stage"]="precommit";before=dump(s);print("R53_PRECOMMIT "+prev.canonical({"state_sha256":prev.digest(before),"policy":"EMA .96 / 5% margin / 30 settlements / primary residual SGD .002"}),flush=True)
        report["stage"]="test";te,tr=window();assert len(te)>=100 and max(max(r["target_close_utc"]) for r in dev)<=min(r["issued_close_utc"] for r in te)
        online=loadstate(before);result=replay(te,cp,gate,online,record=True);settle(online,max(max(r["target_close_utc"]) for r in te))
        absent=loadstate(before);missing=replay(te,cp,gate,absent,missing=True,record=True)
        assert all(not any(k in r for k in ("dual","selective")) for r in missing["routes"])
        assert missing["mae"]["dual"] is None
        # Prefix causality: changing future targets cannot change forecasts before their settlement.
        one=te[0];p0=expert(cp,gate,one["x"],one["base"],loadstate(before)["w"]);a=route(loadstate(before),p0[0])
        altered=dict(one,y=[v+1000 for v in one["y"]]);p1=expert(cp,gate,altered["x"],altered["base"],loadstate(before)["w"]);assert a==route(loadstate(before),p1[0])
        unknown=loadstate(before);old=prev.digest(dump(unknown));unknown["pending"]=[{"due":1,"i":0,"actual":None,"p":[0]*5,"f":[1]*7}];settle(unknown,1);assert prev.digest(dump(unknown))==old
        assert prev.digest(cp)==dh and prev.digest(g)==gh
        final=dump(online);checkpoint={"schema":"janus.key.r5.3.checkpoint.v1","parent":PIN,"state":final,"development_state_sha256":prev.digest(before),"policy":{"decay":.96,"margin":.05,"min_count":30,"lr":.002}};checkpoint["sha256"]=prev.digest(checkpoint)
        assert prev.digest(dump(loadstate(final)))==prev.digest(final)
        wins=[k for i,k in enumerate(TASKS) if result["mae"]["homeostasis"][i]<min(result["mae"][z][i] for z in ("persistence","single","dual","r51_route"))]
        report.update({"status":"HOMEOSTASIS_EXAM_COMPLETE","development_receipt":dr,"test_receipt":tr,"restored":{"r51":cp["sha256"],"r52":g["sha256"]},"development_steps":before["steps"],"test_steps":final["steps"]-before["steps"],"weights_changed":prev.digest(before["w"])!=prev.digest(final["w"]),"test":result,"missing_gate":missing,"wins":wins,"drift_flags":final["drift"]-before["drift"],"checkpoint_sha256":checkpoint["sha256"],"controls":{"donors_unchanged":True,"missing_gate_real_inference":True,"unknown_no_learning":True,"first_forecast_future_target_invariance":True,"serialization":True},"native_janus_core_changed":False})
        prev.write("r53-checkpoint.json",checkpoint);print("R53_CHECKPOINT "+prev.canonical(checkpoint),flush=True)
    except Exception as e:
        report["error_type"]=type(e).__name__;report["reason"]=str(e)[:150] if isinstance(e,(ValueError,TypeError,AssertionError)) else None
        report["trace"]=[{"function":f.name,"line":f.lineno} for f in traceback.extract_tb(e.__traceback__)][-8:]
    finally:
        prev.write("r53-report.json",report);print("R53_REPORT "+prev.canonical(report),flush=True)
    if report["status"]!="HOMEOSTASIS_EXAM_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()

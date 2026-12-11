"""BEACON R3: real market message observations, causal neural forecast and portable checkpoint.
BTC/Hyperliquid is a positive-control stream, never a substitute for BTTC.
Horizons are 1/2/3 accepted message observations, not seconds. No trading."""
import hashlib,json,math,os,statistics,sys,time,random
from pathlib import Path
from datetime import datetime,timezone
from key_0xarchive_cloud_sensor import quota,free
IDENTITY={"provider":"0xArchive","venue":"hyperliquid","instrument":"BTC","channel":"trades","cadence":"accepted message observation"}
H=(1,2,3)
DIM=12
WIDTH=8
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def clip(x,a=-10.,b=10.):return min(b,max(a,x))
def utc():return datetime.now(timezone.utc).isoformat()
def initial():
    rng=random.Random(1488)
    return {"schema":"janus.beacon.r3.neural.v1","identity":IDENTITY,"w":[[rng.uniform(-.08,.08) for _ in range(DIM+1)] for _ in range(WIDTH)],"out":[[0. for _ in range(WIDTH+1)] for _ in H],"steps":0,"seen":[],"history":[],"pending":[],"settlements":[],"forecasts":[],"gaps":0}
def pack(s):return {"schema":"janus.beacon.r3.checkpoint.v1","state":s,"sha256":digest(s)}
def restore(p):
    if p.get("schema")!="janus.beacon.r3.checkpoint.v1" or p.get("sha256")!=digest(p.get("state")):raise ValueError("checkpoint integrity")
    s=json.loads(json.dumps(p["state"],allow_nan=False))
    if s["identity"]!=IDENTITY or s["schema"]!="janus.beacon.r3.neural.v1":raise ValueError("identity")
    return s
def weights(s):return digest({"w":s["w"],"out":s["out"]})
def feature(h):
    a=[10000*math.log(h[i]["price"]/h[i-1]["price"]) for i in range(1,len(h))]
    b=[clip(x/10) for x in a[-4:]]
    q=[math.log1p(x["size"]) for x in h[-4:]]
    return b+[clip(statistics.mean(b)),clip(statistics.pstdev(b)),clip(q[-1]/5),clip(statistics.mean(q)/5),clip(q[-1]-q[-2]),clip(math.log1p(h[-1]["count"])/5),clip(math.log1p(h[-1]["gap_ms"])/10),clip(abs(b[-1]))]
def forward(s,x,k):
    z=[math.tanh(sum(a*b for a,b in zip(w,x))+w[-1]) for w in s["w"]]
    o=s["out"][k-1]
    y=sum(a*b for a,b in zip(o,z))+o[-1]
    return clip(y,-10,10),z
def update(s,x,k,target,lr):
    y,z=forward(s,x,k);o=s["out"][k-1][:]
    e=clip(target-y,-2,2)
    for i in range(WIDTH):s["out"][k-1][i]=clip(o[i]+lr*e*z[i],-3,3)
    s["out"][k-1][-1]=clip(o[-1]+lr*e,-3,3)
    for i in range(WIDTH):
        g=e*o[i]*(1-z[i]**2)
        for j in range(DIM):s["w"][i][j]=clip(s["w"][i][j]+lr*g*x[j],-3,3)
        s["w"][i][-1]=clip(s["w"][i][-1]+lr*g,-3,3)
    s["steps"]+=1
def boundary(s):
    s["gaps"]+=len(s["pending"]);s["pending"]=[];s["history"]=[]
def accept(s,e):
    if e.get("identity")!=IDENTITY:raise ValueError("market mismatch")
    if e.get("receipt") in s["seen"]:return "DUPLICATE"
    if not isinstance(e.get("receipt"),str) or len(e["receipt"])!=64 or any(c not in "0123456789abcdef" for c in e["receipt"]):raise ValueError("receipt")
    if e.get("status")=="UNKNOWN":
        if e.get("price") is not None:raise ValueError("unknown value")
        boundary(s);s["seen"].append(e["receipt"]);return "UNKNOWN"
    if e.get("status")!="OBSERVED" or not all(type(e.get(k)) in (int,float) and math.isfinite(e[k]) for k in ("price","size","count","gap_ms")) or e["price"]<=0 or e["size"]<=0 or e["count"]<=0 or e["gap_ms"]<0:raise ValueError("observation")
    t=len(s["seen"]);s["seen"].append(e["receipt"])
    for p in list(s["pending"]):
        if p["target"]!=t:continue
        s["pending"].remove(p)
        target=10000*math.log(e["price"]/p["base"])/10
        err=abs(target-p["prediction"])*10;baseline=abs(target)*10
        s["settlements"].append({"h":p["h"],"issued":p["issued"],"target":t,"prediction_sha256":p["sha256"],"actual_receipt":e["receipt"],"mae_bps":err,"baseline_mae_bps":baseline})
        recent=[v["mae_bps"] for v in s["settlements"][-8:]]
        lr=min(.05,.005*(1+statistics.mean(recent)/10))
        update(s,p["x"],p["h"],target,lr)
    s["history"]=(s["history"]+[e])[-12:]
    if len(s["history"])<5:return "WARMUP"
    x=feature(s["history"]);assert len(x)==DIM
    predictions={str(k):forward(s,x,k)[0] for k in H}
    f={"issued":t,"receipt":e["receipt"],"weights_sha256":weights(s),"horizons_bps":{k:v*10 for k,v in predictions.items()},"base_price":e["price"],"issued_utc":e["received_utc"]}
    sha=digest(f);s["forecasts"].append({"state":f,"sha256":sha})
    # Forecast is emitted to durable workflow logs BEFORE the next external message is read.
    for k in H:s["pending"].append({"issued":t,"target":t+k,"h":k,"x":x,"base":e["price"],"prediction":predictions[str(k)],"sha256":sha})
    return "PREDICTED"
def metrics(rows):
    out={}
    for h in H:
        a=[x for x in rows if x["h"]==h]
        out[str(h)]={"n":len(a),"mae_bps":statistics.mean(x["mae_bps"] for x in a) if a else None,"persistence_mae_bps":statistics.mean(x["baseline_mae_bps"] for x in a) if a else None}
    return out
def normalized(msg,raw,gap):
    if not isinstance(msg,dict) or msg.get("type")!="data" or msg.get("channel","trades")!="trades":return None
    for k in ("symbol","coin","instrument"):
        if k in msg and msg[k]!="BTC":return None
    payload=msg.get("data",msg.get("trades"))
    rows=payload if isinstance(payload,list) else [payload] if isinstance(payload,dict) else []
    prices=[];sizes=[]
    for r in rows:
        if not isinstance(r,dict):continue
        if any(k in r and r[k]!="BTC" for k in ("symbol","coin","instrument")):raise ValueError("cross market")
        try:p=float(r.get("price",r.get("px")));q=float(r.get("size",r.get("sz",r.get("quantity",r.get("qty")))))
        except (TypeError,ValueError):continue
        if math.isfinite(p) and math.isfinite(q) and p>0 and q>0:prices.append(p);sizes.append(q)
    if not prices:return None
    return {"identity":IDENTITY,"status":"OBSERVED","receipt":hashlib.sha256(raw.encode() if isinstance(raw,str) else raw).hexdigest(),"received_utc":utc(),"price":sum(p*q for p,q in zip(prices,sizes))/sum(sizes),"size":sum(sizes),"count":len(prices),"gap_ms":gap}
def collect(s,key,budget,target=40):
    import websocket
    ws=None;seen=0;accepted=[];last=time.monotonic();start=last;status="HOLD"
    try:
        ws=websocket.create_connection("wss://api.0xarchive.io/ws?version=2026-10-01",timeout=8,header={"Authorization":"Bearer "+key},redirect_limit=0)
        ws.send(json.dumps({"op":"subscribe","channel":"trades","symbol":"BTC"}))
        while time.monotonic()-start<60 and seen<budget and len(accepted)<target:
            ws.settimeout(max(.1,min(3,60-(time.monotonic()-start))))
            try:raw=ws.recv()
            except websocket.WebSocketTimeoutException:continue
            if not raw:break
            seen+=1
            if len(raw)>2*1024*1024:status="RESPONSE_HOLD";break
            msg=json.loads(raw)
            if not isinstance(msg,dict):continue
            if msg.get("type")=="error" or msg.get("error"):status="PROVIDER_HOLD";break
            t=time.monotonic();e=normalized(msg,raw,round((t-last)*1000,3))
            if not e:continue
            result=accept(s,e)
            if result=="DUPLICATE":continue
            last=t;accepted.append(e)
            if result=="PREDICTED":print("TACHYON_PRECOMMIT "+json.dumps(s["forecasts"][-1],separators=(",",":")),flush=True)
        if status=="HOLD":status="LIVE_BATCH_PASS" if len(accepted)>=12 else "INSUFFICIENT_OBSERVATIONS"
    finally:
        if ws:
            try:ws.close(timeout=1)
            except Exception:pass
    return {"status":status,"messages":seen,"observations":accepted}
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def test():
    s=initial()
    def e(i):return {"identity":IDENTITY,"status":"OBSERVED","receipt":digest(i),"received_utc":str(i),"price":100+i*.01,"size":1+i%3,"count":1,"gap_ms":100}
    for i in range(12):accept(s,e(i))
    assert s["steps"]>0 and weights(s)!=weights(initial())
    a=restore(pack(s));b=restore(pack(s))
    for i in range(12,24):accept(a,e(i));accept(b,e(i))
    assert digest(a)==digest(b)
    old=digest(a);assert accept(a,e(23))=="DUPLICATE" and digest(a)==old
    future=restore(pack(s));accept(future,dict(e(12),price=500));assert future["forecasts"][:len(s["forecasts"])]==s["forecasts"]
    bad=pack(s);bad["sha256"]="0"*64
    try:restore(bad);raise AssertionError("tamper accepted")
    except ValueError:pass
    before=weights(a);accept(a,dict(e(24),status="UNKNOWN",price=None));assert weights(a)==before and not a["pending"]
    try:accept(a,dict(e(25),identity={"instrument":"BTTC"}));raise AssertionError("identity accepted")
    except ValueError:pass
    print("R3 causal restore, duplicate, unknown, identity, tamper, future-prefix PASS")
def main():
    mode=sys.argv[1]
    if mode=="test":return test()
    s=restore(json.loads(Path("r3-input.json").read_text())) if mode=="resume" else initial()
    prior=weights(s);steps=s["steps"];startsettle=len(s["settlements"]);startseen=len(s["seen"])
    if mode=="resume":boundary(s) # do not settle forecasts across an unobserved runner gap
    report={"schema":"janus.beacon.r3.live_neural_exam.v1","phase":mode,"identity":IDENTITY,"status":"HOLD","start_utc":utc(),"restored_weights_sha256":prior,"steps_before":steps,"prior_receipts":startseen,"native_janus_core_changed":False,"gs_changed":False,"btcc_rows":0}
    obs=[]
    try:
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key:report["status"]="SECRET_UNAVAILABLE";return
        q,sha=quota(key);report["quota_before"]=q;report["quota_receipt"]=sha
        if not free(q):report["status"]="FREE_PLAN_NOT_CONFIRMED";return
        # Bounded exam batch, no fixed operating daily cap.
        budget=min(120,max(0,q["x-credits-remaining"]-2))
        if budget<12:report["status"]="FREE_QUOTA_HOLD";return
        batch=collect(s,key,budget);obs=batch["observations"];report.update({"status":batch["status"],"messages":batch["messages"],"accepted":len(obs)})
        if batch["status"]!="PROVIDER_HOLD":report["quota_after"],_=quota(key)
    except Exception as err:report["error_type"]=type(err).__name__
    finally:
        rows=s["settlements"][startsettle:];m=metrics(rows)
        report.update({"steps_after":s["steps"],"new_steps":s["steps"]-steps,"weights_sha256":weights(s),"weights_changed":weights(s)!=prior,"checkpoint_sha256":digest(s),"metrics":m,"forecast_count":len(s["forecasts"]),"missed_pending_on_gaps":s["gaps"],"last_forecast":s["forecasts"][-1] if s["forecasts"] else None,"last_observation":obs[-1] if obs else None,"admission":"HOLD","end_utc":utc()})
        write("r3-state.json",pack(s));write("r3-observations.json",obs);write("r3-report.json",report)
        print("R3_REPORT "+json.dumps(report,separators=(",",":")),flush=True)
if __name__=="__main__":main()

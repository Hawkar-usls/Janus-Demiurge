"""Beacon-inspired TACHYON shadow: online linear multi-horizon models and adaptive observation policy."""
import hashlib,json,math,statistics,urllib.request
from pathlib import Path
from tachyon_key_prequential import SOURCE,NoRedirect,digest

HORIZONS=(1,2,3)
DIM=12
def clip(x,lo=-4,hi=4): return max(lo,min(hi,x))
def features(h):
    x=h[-1]; med=statistics.median(h); mad=statistics.median(abs(v-med) for v in h)
    d=h[-1]-h[-2]; scale=max(.1,1.4826*mad)
    return [1,clip(x/12),clip(h[-2]/12),clip(h[-3]/12),clip(d),clip(h[-2]-h[-3]),clip((x-med)/scale),clip(scale),clip(statistics.mean(h[-4:])/12),clip((x-h[-4])/3),clip(abs(d)),clip(statistics.pstdev(h[-4:]))]
def dot(w,x): return sum(a*b for a,b in zip(w,x))
def forecast(w,x,last): return clip(last+dot(w,x),0,25)
def run(values,adaptive=True):
    h=[]; pending={}; weights={k:[0.]*DIM for k in HORIZONS}; records=[]; settled=[]; errors=[]; previous=None
    # One chronological observation per archived hour; M2R emits a recommendation only.
    for t,y in enumerate(values):
        for k,issued,x,p,base in pending.pop(t,[]):
            err=y-p; old=weights[k][:]
            recent=statistics.mean(errors[-8:]) if errors else 0.
            lr=min(.15,.04*(1+recent)) if adaptive else .04
            norm=1+sum(v*v for v in x)
            new=[clip(a+lr*clip(err)*b/norm) for a,b in zip(old,x)]
            if all(math.isfinite(v) for v in new): weights[k]=new
            if k==1: errors.append(abs(err))
            settled.append({"issued":issued,"settled":t,"horizon":k,"prediction":p,"actual":y,"baseline":base,"loss":abs(err),"baseline_loss":abs(y-base),"lr":lr})
        h.append(y)
        if len(h)<4: continue
        recent=h[-12:]; x=features(recent)
        surprise=errors[-1] if errors else 0.
        uncertainty=statistics.mean(errors[-8:]) if errors else None
        med=statistics.median(recent[:-1]); mad=statistics.median(abs(v-med) for v in recent[:-1])
        z=abs(y-med)/max(.1,1.4826*mad)
        score=max(surprise,z/3)
        interval=1 if adaptive and score>=1 else (2 if adaptive and score>=.35 else (4 if adaptive else 1))
        predictions={str(k):forecast(weights[k],x,y) for k in HORIZONS}
        state={"issued":t,"history_sha256":digest(h),"forecasts":predictions,"weights_sha256":digest(weights),"prediction_error_h1":errors[-1] if errors else None,"uncertainty_proxy_mae":uncertainty,"robust_z":z,"m2r_recommended_interval_hours":interval,"f1":y,"f2":y-h[-2],"pf1":predictions["1"],"pf2":predictions["1"]-y}
        records.append({"state":state,"sha256":digest(state)})
        for k in HORIZONS: pending.setdefault(t+k,[]).append((k,t,x[:],predictions[str(k)],y))
    metrics={}
    for k in HORIZONS:
        rows=[r for r in settled if r["horizon"]==k]
        metrics[str(k)]={"n":len(rows),"mae":statistics.mean(r["loss"] for r in rows),"persistence_mae":statistics.mean(r["baseline_loss"] for r in rows)}
    return {"metrics":metrics,"witness":records,"settlements":settled,"final_weights":weights,"weights_sha256":digest(weights),"history":h[-12:]}
def main():
    with urllib.request.build_opener(NoRedirect()).open(SOURCE,timeout=20) as r: raw=r.read(1048577)
    if len(raw)>1048576: raise ValueError("size cap")
    doc=json.loads(raw); report=doc["report"]; rows=report["hourly"]
    assert doc["status"]=="FULL_ARCHIVE_PASS" and report["symbol"]=="BTTCUSDT" and [r["utc_hour"] for r in rows]==list(range(24))
    out={"schema":"janus.tachyon.beacon_transfer.shadow.v1","source":SOURCE,"source_sha256":hashlib.sha256(raw).hexdigest(),"venue":"Binance Spot","mode":"historical_shadow_only","native_neural_training":False,"physical_firmware_changed":False,"provider_connected":False,"channels":{}}
    for name,series in [("quote_volume",[math.log1p(float(r["quote_volume"])) for r in rows]),("trade_count",[math.log1p(int(r["trade_count"])) for r in rows])]:
        assert all(math.isfinite(v) and v>=0 for v in series)
        a=run(series); b=run(series,False); p=series[:];p[-1]+=1; c=run(p)
        future_guard=all(u["sha256"]==v["sha256"] for u,v in zip(a["witness"][:-1],c["witness"][:-1]))
        assert future_guard
        out["channels"][name]={"adaptive":a,"fixed_lr":b,"future_perturbation_pass":future_guard}
    out["interface"]={"inputs":["market.price","market.volume","market.trade_count","provider.latency","provider.error","resource.credits"],"identity_required":["venue","instrument","observation_time","source_receipt"],"unknown_is_not_zero":True,"live_provider_status":"OAUTH_CONSENT_PENDING","adaptive_sampling":"recommendation_only; no actual variable sampling evaluated","brainwave":"telemetry mapping only; audio not implemented","checkpoint":"JSON weights in artifact; resume and rollback not yet tested","memory":"NIMB/HRAiN bridge pending","prediction_horizons_hours":[1,2,3],"prediction_hash":"local historical simulation, not external precommit"}
    out["admission"]="HOLD"
    Path("tachyon-beacon-transfer.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()

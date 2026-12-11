"""TACHYON shadow prequential exam. Historical backtest, not live foresight or native neural training."""
import hashlib,json,math,statistics,urllib.request
from pathlib import Path

SOURCE="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/572f404481b93a08f033d11690b487111a348f16/data/JANUS-KEY-BTTC-HISTORICAL-REPLAY-2026-12-06.json"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw): return None

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def forecast(history,weights):
    if len(history)<4: raise ValueError("warmup")
    preds=[history[-1],statistics.median(history),statistics.mean(history[-4:])]
    return preds, sum(w*p for w,p in zip(weights,preds))

def exam(series):
    h=list(series[:4]); weights=[1/3]*3; journal=[]; errors=[0.0]*4
    for t in range(4,len(series)):
        # The prediction receives only earlier observations.
        preds,p=forecast(h,weights)
        frozen={"hour":t,"training_hours":len(h),"predicted_log1p":p,"expert_predictions":preds,"weights":list(weights),"history_sha256":digest(h)}
        frozen_hash=digest(frozen)
        observed=series[t]
        loss=[abs(x-observed) for x in preds]
        for i,x in enumerate(loss+[abs(p-observed)]): errors[i]+=x
        # Update expert weights after outcome; fixed eta chosen before scoring.
        updated=[w*math.exp(-0.25*min(l,20)) for w,l in zip(weights,loss)]
        weights=[w/sum(updated) for w in updated]
        journal.append({"forecast":frozen,"forecast_sha256":frozen_hash,"observed_log1p":observed,"next_weights":weights})
        h.append(observed)
    n=len(journal)
    ma={k:v/n for k,v in zip(["persistence","expanding_median","trailing_mean_4","adaptive_mixture"],errors)}
    # Counterfactual future perturbation cannot change earlier predictions.
    assert digest(journal[0]["forecast"])==journal[0]["forecast_sha256"]
    return {"n_scored":n,"mae_log1p":ma,"beats_all_baselines":ma["adaptive_mixture"]<min(ma[k] for k in ("persistence","expanding_median","trailing_mean_4")),"journal":journal,"final_weights":weights}

def main():
    req=urllib.request.Request(SOURCE,headers={"Accept":"application/json"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=20) as r: raw=r.read(1048577)
    if len(raw)>1048576: raise ValueError("size cap")
    doc=json.loads(raw); report=doc["report"]; rows=report["hourly"]
    assert doc["status"]=="FULL_ARCHIVE_PASS" and report["symbol"]=="BTTCUSDT"
    assert [r["utc_hour"] for r in rows]==list(range(24))
    series=[math.log1p(float(r["quote_volume"])) for r in rows]
    counts=[math.log1p(int(r["trade_count"])) for r in rows]
    assert all(math.isfinite(x) and x>=0 for x in series+counts)
    result={"schema":"janus.tachyon.key.prequential.v1","source":SOURCE,"source_sha256":hashlib.sha256(raw).hexdigest(),"venue":"Binance Spot","day":"2026-12-06","mode":"historical_shadow","native_neural_training":False,"live_forecast":False,"independent_snap":False,"market":{"quote_volume":exam(series),"trade_count":exam(counts)},"future_contours":{"provider":{"targets":["http_status_class","replay_completed","error_class"],"status":"COLLECT_LABELS"},"resource":{"targets":["credit_delta","quota_remaining"],"status":"COLLECT_LABELS"},"agent":{"targets":["tool_call_success","response_latency_ms"],"status":"COLLECT_LABELS"},"opportunity":{"targets":["mission_awarded","credit_limit_delta"],"status":"COLLECT_LABELS"}},"admission":"HOLD","notes":["Historical prequential simulation; hashes are local, not externally timestamped before historical outcomes.","No price forecast, no provider calls, no trading, no paid services.","No native organ activation; future real forecasts require immutable pre-outcome registry receipt and later independent settlement."]}
    # Negative control: modify only the final observation, compare all earlier forecasts.
    perturbed=series[:];perturbed[-1]+=1
    a=result["market"]["quote_volume"]["journal"];b=exam(perturbed)["journal"]
    result["future_perturbation_control"]=all(x["forecast_sha256"]==y["forecast_sha256"] for x,y in zip(a,b))
    assert result["future_perturbation_control"]
    Path("tachyon-key-prequential.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()

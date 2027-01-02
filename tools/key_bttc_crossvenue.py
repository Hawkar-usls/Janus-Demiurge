"""KEY R5 BTTC same-asset cross-venue experiment, public market data only."""
import os,json,hashlib,urllib.request,urllib.parse,urllib.error,zipfile,io,csv,math,statistics
from datetime import datetime,timezone
from pathlib import Path
from key_0xarchive_cloud_sensor import query,quota,free,opener
DAY=int(datetime(2026,12,6,tzinfo=timezone.utc).timestamp())
END=DAY+86400
BIN="https://data.binance.vision/data/spot/daily/klines/BTTCUSDT/1m/BTTCUSDT-1m-2026-12-06.zip"
PIN="193c07129d27658afa1f27dfd0cb726845e1b6c89f9e3e40567b993778bf8b6f"
def sha(raw):return hashlib.sha256(raw).hexdigest()
def fetch(url,limit=8*1024*1024):
    with opener.open(urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"JANUS-KEY-Research/1.0"}),timeout=30) as r:
        raw=r.read(limit+1)
        if len(raw)>limit:raise ValueError("response cap")
        return raw
def jget(url):
    raw=fetch(url);return json.loads(raw),sha(raw)
def coverage(key):
    result={"status":"HOLD","queries":[]}
    if not key:return result
    try:
        q,_=quota(key);result["quota_before"]=q
        if not free(q):result["status"]="FREE_PLAN_NOT_CONFIRMED";return result
        for sym in ("BTT-USDC","BTTC-USDC"):
            path="/v1/data-quality/coverage/spot/"+sym+"?"+urllib.parse.urlencode({"from":DAY*1000,"to":END*1000-1})
            item={"symbol":sym,"venue":"spot","path":path}
            try:
                payload,headers,h=query(path,key)
                item.update({"http":200,"sha256":h,"shape":sorted(payload.keys())[:40] if isinstance(payload,dict) else type(payload).__name__})
                # A structured success is not evidence of coverage. Keep explicit coverage fields, never echo raw error text.
                d=payload.get("data",payload) if isinstance(payload,dict) else {}
                if isinstance(d,dict):
                    for k in ("success","exchange","symbol","coverage_from","coverage_to","coverageFrom","coverageTo","total_hours","covered_hours","total_records","trade_count"):
                        v=d.get(k)
                        if type(v) in (bool,int,float) or isinstance(v,str) and len(v)<=100 and all(c.isalnum() or c in "-_:./+ Z" for c in v):item[k]=v
                    for k in ("coverage","data_types","datasets","coverage_by_type","gaps"):
                        if k in d:item[k+"_shape"]=type(d[k]).__name__
                    types=d.get("data_types")
                    if isinstance(types,dict):
                        item["data_types"]={}
                        for kind,v in types.items():
                            if kind not in ("trades","fills","orderbook","candles","funding","open_interest","liquidations","l2","l3","l4") or not isinstance(v,dict):continue
                            item["data_types"][kind]={}
                            for field in ("total_records","historical_coverage","earliest","latest","first_record","last_record","records","count","coverage_pct"):
                                if field not in v:continue
                                val=v[field]
                                if val is None or type(val) in (int,float,bool) or isinstance(val,str) and len(val)<=64 and all(c.isdigit() or c in "-:TZ+. " for c in val):item["data_types"][kind][field]=val
                        item["data_type_count"]=len(types)
                    item["response_symbol_present"]=isinstance(d.get("symbol"),str)
                    item["response_symbol_exact"]=d.get("symbol")==sym
                item["status"]="STRUCTURED_RESPONSE_NOT_MARKET_DATA"
            except urllib.error.HTTPError as e:
                raw=e.read(32768);item.update({"http":e.code,"sha256":sha(raw),"status":"HTTP_"+str(e.code)})
                try:
                    d=json.loads(raw);c=d.get("code",d.get("error_code"))
                    if isinstance(c,str) and c in {"invalid_symbol","not_found","unsupported_for_venue","insufficient_credits","forbidden","rate_limited","no_data","invalid_request"}:item["provider_code"]=c
                except (ValueError,AttributeError):pass
            except Exception as e:item.update({"status":"HOLD","error_type":type(e).__name__})
            result["queries"].append(item)
            if item.get("http") in (401,402,403,429):break
        result["status"]="NO_BTTC_TRADES_OBTAINED"
    except Exception as e:result["error_type"]=type(e).__name__
    return result
def binance():
    raw=fetch(BIN)
    if sha(raw)!=PIN:raise ValueError("Binance archive hash mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files=z.namelist()
        if len(files)!=1:raise ValueError("archive shape")
        rows=list(csv.reader(io.StringIO(z.read(files[0]).decode())))
    out={}
    for r in rows:
        if not r[0].isdigit():continue
        ts=int(r[0]);t=ts//1000000 if ts>10**14 else ts//1000
        if t in out:raise ValueError("duplicate Binance")
        out[t]={"close":float(r[4]),"base":float(r[5]),"quote":float(r[7]),"trades":int(r[8])}
    if set(out)!=set(range(DAY,END,60)):raise ValueError("Binance coverage")
    return out
def gate():
    root="https://api.gateio.ws/api/v4/spot/"
    meta,msha=jget(root+"currency_pairs/BTT_USDT")
    if meta.get("id")!="BTT_USDT" or meta.get("base")!="BTT" or meta.get("quote")!="USDT":raise ValueError("Gate identity")
    out={};hashes=[]
    for start in (DAY,DAY+43200):
        q=urllib.parse.urlencode({"currency_pair":"BTT_USDT","interval":"1m","from":start,"to":start+43199})
        rows,h=jget(root+"candlesticks?"+q);hashes.append(h)
        if not isinstance(rows,list):raise ValueError("Gate schema")
        for r in rows:
            if len(r)<6:raise ValueError("Gate candle")
            t=int(r[0])
            if not DAY<=t<END or t%60:continue
            if t in out:raise ValueError("duplicate Gate")
            if len(r)>=8 and str(r[7]).lower()!="true":continue
            out[t]={"close":float(r[2]),"quote":float(r[1]),"base":float(r[6]) if len(r)>=8 else None,"trades":None}
    return out,{"venue":"Gate Spot","pair":"BTT_USDT","metadata_sha256":msha,"candles_sha256":hashes}
def bybit():
    root="https://api.bybit.com/v5/market/"
    meta,msha=jget(root+"instruments-info?category=spot&symbol=BTTUSDT")
    rows=meta.get("result",{}).get("list",[])
    if meta.get("retCode")!=0 or len(rows)!=1 or rows[0].get("baseCoin")!="BTT" or rows[0].get("quoteCoin")!="USDT":raise ValueError("Bybit identity")
    out={};hashes=[]
    for start in (DAY,DAY+43200):
        q=urllib.parse.urlencode({"category":"spot","symbol":"BTTUSDT","interval":"1","start":start*1000,"end":(start+43200)*1000-1,"limit":1000})
        d,h=jget(root+"kline?"+q);hashes.append(h)
        if d.get("retCode")!=0 or d.get("result",{}).get("symbol")!="BTTUSDT":raise ValueError("Bybit response")
        for r in d["result"]["list"]:
            t=int(r[0])//1000
            if not DAY<=t<END or t%60:continue
            if t in out:raise ValueError("duplicate Bybit")
            out[t]={"close":float(r[4]),"base":float(r[5]),"quote":float(r[6]),"trades":None}
    return out,{"venue":"Bybit Spot","pair":"BTTUSDT","metadata_sha256":msha,"candles_sha256":hashes}
def valid(x):
    return all(math.isfinite(x[k]) for k in ("close","quote")) and x["close"]>0 and x["quote"]>=0
def fit(train,test):
    # Fixed ridge strength; fit normalization on train only; identical target timestamps.
    import numpy as np
    X=np.array([x for x,y in train],float);Y=np.array([y for x,y in train],float)
    T=np.array([x for x,y in test],float);A=np.array([y for x,y in test],float)
    mu=X.mean(axis=0);sd=X.std(axis=0);sd[sd<1e-10]=1
    X=np.column_stack((np.ones(len(X)),(X-mu)/sd));T=np.column_stack((np.ones(len(T)),(T-mu)/sd))
    reg=np.eye(X.shape[1])*10;reg[0,0]=0
    W=np.linalg.solve(X.T@X+reg,X.T@Y);P=T@W
    return {"mae":float(np.mean(np.abs(P-A))),"rmse":float(np.sqrt(np.mean((P-A)**2))),"weights":W.tolist(),"mean":mu.tolist(),"scale":sd.tolist(),"n":len(test)}
def experiment(a,b):
    common=[t for t in sorted(a.keys()&b.keys()) if valid(a[t]) and valid(b[t])]
    if len(common)<1000:raise ValueError("insufficient aligned candles")
    if not .1<statistics.median(b[t]["close"]/a[t]["close"] for t in common)<10:raise ValueError("unit mismatch")
    cutoff=DAY+16*3600
    result={}
    for h in (1,2,3):
        for task in ("return_bps","log_quote_volume"):
            tr=[[],[]];te=[[],[]];baseline=[]
            for t in common:
                required=[t-i*60 for i in range(4)]
                target=t+h*60
                if any(x not in a or x not in b or not valid(a[x]) or not valid(b[x]) for x in required) or target not in a or not valid(a[target]):continue
                def feat(v):
                    return [10000*math.log(v[x]["close"]/v[x-60]["close"]) for x in required[:3]]+[math.log1p(v[x]["quote"]) for x in required[:3]]
                x=feat(a);z=feat(b)+[10000*math.log(b[t]["close"]/a[t]["close"])]
                y=10000*math.log(a[target]["close"]/a[t]["close"]) if task=="return_bps" else math.log1p(a[target]["quote"])
                if target<cutoff:bucket=tr
                elif t>=cutoff:
                    bucket=te;baseline.append(abs(y-(0 if task=="return_bps" else math.log1p(a[t]["quote"]))))
                else:continue
                bucket[0].append((x,y));bucket[1].append((x+z,y))
            if len(tr[0])<500 or len(te[0])<200:raise ValueError("insufficient split")
            one=fit(tr[0],te[0]);two=fit(tr[1],te[1]);base=statistics.mean(baseline)
            result[task+"/F"+str(h)]={"train_n":len(tr[0]),"test_n":len(te[0]),"persistence_mae":base,"single":one,"dual":two,"delta_mae":one["mae"]-two["mae"],"dual_beats_both":two["mae"]<min(one["mae"],base)}
    return common,result
def main():
    report={"schema":"janus.key.alchemy.bttc.crossvenue.v1","day":"2026-12-06","status":"HOLD","admission":"HOLD","native_neural_training":False,"paid_operations":0,"trading_operations":0,"source_identity":{"asset":"new BitTorrent BTT/BTTC","binance_migration":"https://www.binance.com/en-ZA/support/announcement/detail/1fe6400982cd41fcaefe8a88172af0f8","gate_migration":"https://www.gate.com/pt/announcements/article/24361/gate.io-completed-btt-token-swap-and-open-new-btt-markets"}}
    try:
        report["oxarchive"]=coverage(os.environ.get("OXARCHIVE_API_KEY","").strip())
        if os.environ.get("BTTC_COVERAGE_ONLY")=="1":report["status"]="COVERAGE_ONLY_COMPLETE";return
        a=binance();report["binance"]={"rows":len(a),"archive_sha256":PIN,"trades":sum(x["trades"] for x in a.values()),"quote":sum(x["quote"] for x in a.values())}
        report["attempts"]=[]
        for load in (gate,bybit):
            try:
                b,info=load();common,m=experiment(a,b);break
            except Exception as e:report["attempts"].append({"source":load.__name__,"error":type(e).__name__,"reason":str(e)[:100] if type(e) is ValueError else None})
        else:report["status"]="SECOND_VENUE_HOLD";return
        report["second"]={**info,"rows":len(b),"quote":sum(x["quote"] for x in b.values()),"trades":None,"aligned":len(common)}
        report["metrics"]=m;report["dual_wins"]=sum(x["dual_beats_both"] for x in m.values());report["status"]="CROSSVENUE_SHADOW_COMPLETE"
        Path("bttc-aligned.json").write_text(json.dumps({"binance":a,"second":b,"source":info},allow_nan=False))
    except Exception as e:report["error_type"]=type(e).__name__;report["reason"]=str(e)[:100] if type(e) is ValueError else None
    finally:
        Path("bttc-alchemy.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        # compact verified report; full fitted coefficients stay in artifact.
        compact={**report}
        if "metrics" in report:compact["metrics"]={k:{**v,"single":{x:y for x,y in v["single"].items() if x in ("mae","rmse","n")},"dual":{x:y for x,y in v["dual"].items() if x in ("mae","rmse","n")}} for k,v in report["metrics"].items()}
        print("BTTC_ALCHEMY "+json.dumps(compact,separators=(",",":"),allow_nan=False),flush=True)
if __name__=="__main__":main()

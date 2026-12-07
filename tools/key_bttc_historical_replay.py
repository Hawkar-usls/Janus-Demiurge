"""Replay all archived BTTC spot trades for one completed UTC day. No account or API key."""
import csv, hashlib, io, json, re, urllib.error, urllib.request, zipfile
from decimal import Decimal, localcontext
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

DAY=date(2026,12,6)
SYMBOL="BTTCUSDT"
ROOT="https://data.binance.vision/data/spot/daily"
def fetch(url,limit):
    with urllib.request.urlopen(url,timeout=18) as resp: b=resp.read(limit+1)
    assert 0<len(b)<=limit, "payload size outside bounds"
    return b
def archive(stem,folder):
    u=f"{ROOT}/{folder}/{stem}.zip"
    sha=fetch(u+".CHECKSUM",1024).split()[0].decode().lower()
    assert re.fullmatch(r"[0-9a-f]{64}",sha)
    b=fetch(u,16*1024*1024)
    assert hashlib.sha256(b).hexdigest()==sha, "archive checksum mismatch"
    z=zipfile.ZipFile(io.BytesIO(b))
    i=z.getinfo(stem+".csv")
    assert i.file_size < 120*1024*1024
    return z, i, {"url":u,"sha256":sha}
def ox_catalog():
    url="https://api.0xarchive.io/v1/symbols"
    try:
        d=json.loads(fetch(url,64_000_000));rows=d if isinstance(d,list) else next((d[x] for x in ("symbols","data","items") if isinstance(d.get(x),list)),None)
        if not isinstance(rows,list) or not all(isinstance(x,dict) for x in rows): return {"url":url,"status":"SCHEMA_UNRECOGNIZED"}
        matched=[]
        for r in rows:
            v={k:r.get(k) for k in ("symbol","base_asset","baseAsset","coin","name","exchange","venue") if isinstance(r.get(k),str)}
            if any(re.search(r"(^|[^A-Z0-9])(?:1000)?BTTC?(?:USDT|USDC)?($|[^A-Z0-9])|BITTORRENT",s.upper()) for s in v.values()): matched.append(v)
        return {"url":url,"status":"SCANNED","rows":len(rows),"possible_matches":matched[:20]}
    except urllib.error.HTTPError as e: return {"url":url,"status":"HTTP_ERROR","code":e.code}
    except Exception as e: return {"url":url,"status":type(e).__name__}
def main():
    assert DAY<datetime.now(timezone.utc).date()
    start=datetime.combine(DAY,datetime.min.time(),tzinfo=timezone.utc)
    epoch=int(start.timestamp())*1_000_000
    report={"schema":"janus.key.bttc.historical.spot.v1","symbol":SYMBOL,"venue":"Binance Spot public archive","utc_day":str(DAY),"oxarchive_public_catalog":ox_catalog(),"authenticated_requests":0,"trading_operations":0}
    z,f,receipt=archive(f"{SYMBOL}-trades-{DAY}",f"trades/{SYMBOL}")
    n=0;first_id=last_id=first_t=last_t=None
    gaps=0;prices=[];vol=Decimal(0);quote=Decimal(0);taker_buy=0
    hourly=[{"count":0,"quote":Decimal(0)} for _ in range(24)]; lo=hi=op=cl=None
    with z,z.open(f) as h,localcontext() as ctx:
        ctx.prec=42
        for r in csv.reader(io.TextIOWrapper(h,encoding="utf-8")):
            if n==0 and r[0].lower() in {"id","trade_id"}: continue
            assert len(r)==7
            ident,t=int(r[0]),int(r[4]);px,qty,q=map(Decimal,r[1:4])
            assert epoch<=t<epoch+86400000000 and px.is_finite() and qty.is_finite() and q.is_finite() and px>0 and qty>0 and q>=0
            assert r[5].lower() in {"true","false"}
            if last_id is None: first_id,first_t,lo,hi,op=ident,t,px,px,px
            else:
                assert ident>last_id and t>=last_t
                gaps+=ident-last_id-1
                lo=min(lo,px);hi=max(hi,px)
            cl=px;last_id,last_t=ident,t;n+=1;vol+=qty;quote+=q;taker_buy+=r[5].lower()=="false"
            bucket=hourly[(t-epoch)//3_600_000_000];bucket["count"]+=1;bucket["quote"]+=q
        assert n>0
        report.update(trade_archive=receipt,count=n,first_trade_id=first_id,last_trade_id=last_id,id_gaps=gaps,
                      first_time_utc=(start+timedelta(microseconds=first_t-epoch)).isoformat(),last_time_utc=(start+timedelta(microseconds=last_t-epoch)).isoformat(),
                      open=str(op),high=str(hi),low=str(lo),close=str(cl),base_volume=str(vol),quote_volume=str(quote),vwap=str(quote/vol),taker_buy_count=taker_buy,
                      hourly=[{"utc_hour":i,"trade_count":v["count"],"quote_volume":str(v["quote"])} for i,v in enumerate(hourly)])
    try:
        zk,fk,rk=archive(f"{SYMBOL}-1m-{DAY}",f"klines/{SYMBOL}/1m")
        with zk,zk.open(fk) as hk,localcontext() as ctx:
            ctx.prec=42
            ks=[r for r in csv.reader(io.TextIOWrapper(hk,encoding="utf-8")) if r[0].isdigit()]
            assert [int(r[0]) for r in ks]==list(range(epoch,epoch+86400000000,60000000))
            report["kline_crosscheck"]={"archive":rk,"minute_bars":len(ks),"trade_count":sum(int(r[8]) for r in ks),"base_volume":str(sum(Decimal(r[5]) for r in ks)),"quote_volume":str(sum(Decimal(r[7]) for r in ks))}
            report["kline_crosscheck"]["count_matches"]=report["kline_crosscheck"]["trade_count"]==n
            report["kline_crosscheck"]["volumes_match"]=Decimal(report["kline_crosscheck"]["base_volume"])==vol and Decimal(report["kline_crosscheck"]["quote_volume"])==quote
    except (urllib.error.URLError,AssertionError,KeyError,ValueError,zipfile.BadZipFile) as e:
        report["kline_crosscheck"]={"status":type(e).__name__}
    report["status"]="FULL_ARCHIVE_PASS" if not gaps and report["kline_crosscheck"].get("count_matches") else "ARCHIVE_PROCESSED_COMPLETENESS_HOLD"
    Path("bttc-replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print("JANUS_BTTC_REPLAY",json.dumps({k:v for k,v in report.items() if k!="hourly"}))
if __name__=="__main__": main()

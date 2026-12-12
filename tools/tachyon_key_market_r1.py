"""Bounded historical prediction experiment. No trading, raw-data publication or live claims."""
import os,sys,json,math,hashlib,statistics,unittest,urllib.request,urllib.error,urllib.parse
from datetime import datetime,timezone,timedelta
from pathlib import Path
from tools.key_r29_resource_autonomy import sha,NoRedirect
N=336
WARM=168
DEV=84
METHODS=("zero","momentum","mean24","ridge")
def features(r,t):
    # r[t] is target, only indices strictly below t are inputs.
    return [r[t-1],statistics.mean(r[t-6:t]),statistics.mean(r[t-24:t])]
def ridge_fit(r,t):
    # Fit through t-1 only; fixed ridge and return scaling.
    a=[[0.0]*3 for _ in range(3)];b=[0.0]*3
    for i in range(max(24,t-168),t):
        x=[v*100 for v in features(r,i)];y=r[i]*100
        for j in range(3):
            b[j]+=x[j]*y
            for k in range(3):a[j][k]+=x[j]*x[k]
    for j in range(3):a[j][j]+=1.0
    for j in range(3):
        z=a[j][j]
        for k in range(j,3):a[j][k]/=z
        b[j]/=z
        for i in range(3):
            if i==j:continue
            z=a[i][j]
            for k in range(j,3):a[i][k]-=z*a[j][k]
            b[i]-=z*b[j]
    return sum(x*y for x,y in zip(b,features(r,t)))
def predict(r,t):
    return {"zero":0.0,"momentum":r[t-1],"mean24":statistics.mean(r[t-24:t]),"ridge":ridge_fit(r,t)}
def mse(rows):return statistics.mean((a-b)**2 for a,b in rows)
def evaluate(r):
    assert len(r)==N-1
    dev={m:[] for m in METHODS};test={m:[] for m in METHODS}
    for t in range(WARM,len(r)):
        # Separate prequential development and chronological test. Freeze selector before test.
        if t==WARM+DEV:
            selected=min(METHODS,key=lambda m:(mse(dev[m]),METHODS.index(m)))
        p=predict(r[:t],t)
        target=r[t]
        group=dev if t<WARM+DEV else test
        for m in METHODS:group[m].append((p[m],target))
    def stats(rows):
        return {"n":len(rows),"mse":mse(rows),"mae":statistics.mean(abs(a-b) for a,b in rows),
                "direction_correct":sum((a>0)==(b>0) for a,b in rows if a!=0 and b!=0),
                "direction_nonzero_predictions":sum(a!=0 and b!=0 for a,b in rows)}
    dm={k:stats(v) for k,v in dev.items()};tm={k:stats(v) for k,v in test.items()}
    # Public aggregate only; do not publish row-level predictions or prices.
    return {"development":dm,"test":tm,"selected_before_test":selected,"selected_test":tm[selected],
            "beats_zero_test":tm[selected]["mse"]<tm["zero"]["mse"],"selection_frozen":True,"walk_forward":True}
def validate(rows,start,end):
    if not isinstance(rows,list) or len(rows)!=N:raise ValueError("incomplete_window")
    by={}
    for x in rows:
        t=datetime.fromisoformat(x["timestamp"].replace("Z","+00:00"))
        v=[x[k] for k in ("open","high","low","close","volume")]
        if not all(type(y) in (int,float) and math.isfinite(y) for y in v):raise ValueError("numeric")
        o,hi,lo,cl,vol=v
        if not (0<lo<=min(o,cl)<=max(o,cl)<=hi and vol>=0):raise ValueError("ohlcv")
        if t in by:raise ValueError("duplicate")
        by[t]=cl
    times=[start+timedelta(hours=i) for i in range(N)]
    if set(by)!=set(times) or times[-1]+timedelta(hours=1)!=end:raise ValueError("grid")
    return [math.log(by[b]/by[a]) for a,b in zip(times,times[1:])]
def execute():
    key=os.environ.get("OXARCHIVE_API_KEY","")
    assert key and all(32<ord(c)<127 for c in key)
    # Source-bound previous successful quota receipt; no current billing assertion.
    source=json.loads(Path("registry/data/JANUS-KEY-OXARCHIVE-READONLY-EXAM-RESULT.json").read_text())
    q=source["actual"]["authenticated"]["quota"]
    assert source["actual"]["free_limit_match"] and q["x-credits-limit"]==50000 and q["x-credits-remaining"]>=1000
    assert os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    # Owner confirmed dashboard Free plan, 150000 displayed credits.
    # Public standard allowance remains 50000; do not expand local spending authority.
    prior=json.loads(Path("registry/data/JANUS-TACHYON-KEY-MARKET-TEMPORAL-R1-RESULT.json").read_text())
    assert prior["actual"]["status"]=="HOLD" and prior["actual"]["quota"]["x-credits-limit"]==150000
    assert prior["actual"]["quota"]["x-credits-remaining"]>=1000
    end=datetime.now(timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)
    start=end-timedelta(hours=N)
    url="https://api.0xarchive.io/v1/hyperliquid/candles/BTC?"+urllib.parse.urlencode({"interval":"1h","start":int(start.timestamp()*1000),"end":int(end.timestamp()*1000)-1,"limit":N})
    report={"schema":"janus.tachyon.market.r1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"start":start.isoformat(),"end_exclusive":end.isoformat(),"request_limit":N,"authenticated_requests":1,"trade_requests":0,"purchase_requests":0,"wallet_requests":0,"raw_persisted":False,"native_tachyon":False,"native_nimb":False,"native_autodidact":False,"independent_snap":False,"prospective_live":False,"production_changed":False}
    try:
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        with op.open(urllib.request.Request(url,headers={"X-API-Key":key,"Accept":"application/json","User-Agent":"JANUS-KEY bounded research R1"}),timeout=30) as resp:
            raw=resp.read(1000001)
            report["http"]=resp.status
            quota={k:int(resp.headers[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit") if resp.headers.get(k,"").isdecimal()}
        report["quota"]=quota
        report["quota_policy"]="ACCOUNT_FREE_DASHBOARD_CONFIRMED_150000__ONE_REQUEST_ONLY__NO_PAID_FALLBACK"
        report["expected_request_credit_cost"]=1
        if quota.get("x-credits-limit") not in (50000,150000) or quota.get("x-ratelimit-limit")!=15 or quota.get("x-credits-remaining",-1)<1000:raise ValueError("quota_hold")
        if len(raw)>1000000:raise ValueError("response_bound")
        report["response_sha256"]=hashlib.sha256(raw).hexdigest()
        d=json.loads(raw)
        if d.get("success") is not True:raise ValueError("api_schema")
        rows=d.get("data");report["rows"]=len(rows) if isinstance(rows,list) else None
        r=validate(rows,start,end)
        report["metrics"]=evaluate(r);report["status"]="HISTORICAL_EXAM_COMPLETE"
    except urllib.error.HTTPError as e:report.update(status="HOLD",http=e.code)
    except (ValueError,KeyError,TypeError,OSError) as e:report.update(status="HOLD",reason=str(e) if str(e) in ("quota_hold","response_bound","api_schema","incomplete_window","numeric","ohlcv","duplicate","grid") else type(e).__name__)
    report["receipt_sha256"]=sha(report)
    Path("market-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("MARKET_R1_REPORT "+json.dumps(report),flush=True)
    if report["status"]!="HISTORICAL_EXAM_COMPLETE":raise SystemExit(1)
class Tests(unittest.TestCase):
    def test_past_only(self):
        r=[math.sin(i)*.01 for i in range(200)]
        self.assertEqual(predict(r[:180],180),predict(r[:180]+[999],180))
    def test_zero(self):self.assertEqual(predict([0.0]*180,180),dict.fromkeys(METHODS,0.0))
    def test_split(self):
        p=evaluate([math.sin(i)*.01 for i in range(N-1)])
        self.assertEqual(p["development"]["zero"]["n"],84)
        self.assertEqual(p["test"]["zero"]["n"],83)
    def test_reject_short(self):
        with self.assertRaises(ValueError):validate([],datetime.now(timezone.utc),datetime.now(timezone.utc))
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:execute()

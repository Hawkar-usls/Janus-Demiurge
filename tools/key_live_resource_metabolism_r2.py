"""Read-only resource heartbeat, conservative review routing and storage integrity.
Provider data access and spend authority remain disabled."""
import hashlib,json,os,sys,unittest,urllib.request,urllib.error
from pathlib import Path
from datetime import datetime,timezone
from tools.key_universal_resource_symbiosis import receipt,blob,plan,digest
MODEL_REF="890a69e7b9abd8fd0886515490b4f237ada05dcf"
PINS={"adapter_config.json":"aa4d5e5ab4447a6b7ced6347b4012a692464e941","adapter_model.safetensors":"6d663af420bde64fd5ccb40b2be784ff5cb3ab97","lineage.json":"22c630538d07b6711d6a10e22df9014084cbbfe0"}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def get_identity(provider,env):
    keys=("HF_TOKEN",) if provider=="huggingface" else ("IA_S3_ACCESS_KEY","IA_S3_SECRET_KEY")
    v=[env.get(k,"") for k in keys]
    if not all(s and all(32<ord(c)<127 and c!=":" for c in s) for s in v):return {"provider":provider,"status":"MISSING"}
    url,auth=("https://huggingface.co/api/whoami-v2","Bearer "+v[0]) if provider=="huggingface" else ("https://archive.org/services/user.php?op=whoami","LOW "+":".join(v))
    def ia_identity(d):
        return isinstance(d,dict) and not d.get("error") and d.get("success") is not False and (any(isinstance(d.get(k),str) and bool(d[k].strip()) for k in ("screenname","itemname","email","username")) or any(ia_identity(d.get(k)) for k in ("value","user","result","data")))
    def check(token):
        h={"Accept":"application/json","User-Agent":"JANUS KEY read-only heartbeat"}
        if token:h["Authorization"]=token
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(urllib.request.Request(url,headers=h),timeout=20) as r:
                raw=r.read(131073)
                if len(raw)>131072:return (r.status,False)
                d=json.loads(raw)
                valid=bool(d.get("name")) and d.get("auth",{}).get("accessToken",{}).get("role")=="fineGrained" if provider=="huggingface" else ia_identity(d)
                return (r.status,bool(valid))
        except urllib.error.HTTPError as e:return (e.code,False)
        except Exception:return (None,False)
    a=check(None);b=check(auth)
    return {"provider":provider,"status":"AUTH_PASS" if a==(401,False) and b==(200,True) else "HOLD","anonymous_http":a[0],"authenticated_http":b[0]}
def heartbeat():
    assert os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
    assert os.environ.get("GITHUB_REF")=="refs/heads/feature/key-live-resource-metabolism-r2" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
    # Original GOLEM metering is executed as a separate pinned step.
    meters=json.loads(Path("golem-meter.json").read_text())
    out={"utc":datetime.now(timezone.utc).isoformat(),"meters":meters,"identity":[get_identity(p,os.environ) for p in ("huggingface","internet_archive")],"provider_paid_operations_requested":0}
    Path("heartbeat.json").write_text(json.dumps(out,indent=2))
def quota_state(meters):
    out={}
    for m in meters:
        p=m["provider"];n=m.get("remaining")
        valid=m.get("status")=="READ_ONLY_PASS" and type(n) is int and n>=0
        if p=="tavily":valid=valid and m.get("paygo_used")==0 and m.get("plan_limit")==1000
        elif p=="firecrawl":valid=valid and m.get("plan_credits")==1000 and n<=1000
        else:valid=False
        out[p]={"observed_remaining":n if valid else None,"reservation_authority":False,"reason":"NO_GLOBAL_CAS_OR_HARD_CAP" if valid else "METER_HOLD"}
    return out
def gate(d):
    return d["research_gate"] is True and d["candidate_offline_reloaded"]["correct"]>d["baseline_offline"]["correct"] and d["candidate_offline_reloaded"]["robust"]>d["baseline_offline"]["robust"] and not d["lost"] and d["original_weights_unchanged"] and d["rollback_exact"] and d["provider_calls"]==0 and d["independent_snap"] is True
def review(rows,needs,unavailable):
    p=plan(rows,needs,"public",unavailable)
    for r in p["routes"].values():
        # Prefer providers without observed failure; candidates only, never dispatch.
        r["candidates"].sort(key=lambda x:(x["reason"] in ("PROVIDER_UNAVAILABLE","DATA_POLICY_HOLD"),x["historical_evidence"] in ("HTTP_403","ZERO_BALANCE","PRESENCE_ONLY"),x["provider"]))
    return p
def package():
    r=receipt(json.loads(Path("key-universal-report.json").read_text()))
    h=json.loads(Path("heartbeat.json").read_text())
    d=receipt(json.loads(Path("sovereignty/data/JANUS-KEY-R2-INTELLECTUAL-SOVEREIGNTY-RESULT-RAW.json").read_text()))
    assert d["lost"]==["old-sem-2-0","old-sem-8-0","old-sem-15-0"] and not gate(d)
    root=Path("transfer");root.mkdir(exist_ok=False)
    contents={}
    for f,pin in PINS.items():
        raw=(Path("original-model/models/gen0002")/f).read_bytes()
        assert blob(raw)==pin
        (root/f).write_bytes(raw);contents[f]=hashlib.sha256(raw).hexdigest()
    for src,target in [("key-universal-report.json","resource-memory.json"),("sovereignty/data/JANUS-KEY-R2-INTELLECTUAL-SOVEREIGNTY-RESULT-RAW.json","learning-memory.json")]:
        raw=Path(src).read_bytes();(root/target).write_bytes(raw);contents[target]=hashlib.sha256(raw).hexdigest()
    rows=r["providers"];status={p:"NOT_PROBED_THIS_RUN" for p in rows}
    for x in h["meters"]+h["identity"]:status[x["provider"]]=x["status"]
    status["github"]="PINNED_GIT_READ_PASS"
    down=[p for p,s in status.items() if s in ("MISSING","HOLD","HTTP_HOLD")]
    report={"schema":"janus.key.live.resource.metabolism.r2.v1","run_id":os.environ["GITHUB_RUN_ID"],"heartbeat":h,"coverage":status,"quota":quota_state(h["meters"]),
      "paid_budget_microusd":0,"reservations":0,"dispatches":0,"provider_model_calls":0,"paid_operations_requested":0,"plans":review(rows,["web_search","web_extract","model_storage","public_archive","market_timeseries","scientific_discovery","training","embedding"],down),
      "failure_control":review(rows,["web_search","embedding"],["tavily","nvidia"]),
      "metrology":{"baseline":d["baseline_offline"],"candidate":d["candidate_offline_reloaded"],"retention_lost":d["lost"],"candidate_admitted":gate(d),"gs_delta":None,"external_teacher":d["actual_external_teacher"]},
      "storage":{"source":MODEL_REF,"files":contents,"scope":"Existing public repository adapter and two memory receipts; GitHub artifact transfer only, not external storage or model execution"},
      "production_changed":False,"native_training":False}
    report["receipt_sha256"]=digest(report)
    Path("live-report.json").write_text(json.dumps(report,indent=2));print("KEY_LIVE_R2 "+json.dumps({k:v for k,v in report.items() if k not in ("plans","failure_control")}),flush=True)
def restore():
    r=receipt(json.loads(Path("restored/report/live-report.json").read_text()))
    root=Path("restored/payload")
    assert {p.name for p in root.iterdir()}==set(r["storage"]["files"])
    for p,h in r["storage"]["files"].items():
        raw=(root/p).read_bytes();assert hashlib.sha256(raw).hexdigest()==h
        if p in PINS:assert blob(raw)==PINS[p]
    assert receipt(json.loads((root/"resource-memory.json").read_text())) and receipt(json.loads((root/"learning-memory.json").read_text()))
    print("KEY_STORAGE_RESTORE "+json.dumps({"verified_files":len(r["storage"]["files"]),"model_files":3,"memory_files":2,"receipt_sha256":r["receipt_sha256"],"independent_runner_job":True,"model_inference_tested":False}),flush=True)
class Tests(unittest.TestCase):
    def test_quota(self):
        m=[{"provider":"tavily","status":"READ_ONLY_PASS","remaining":3,"plan_limit":1000,"paygo_used":0}]
        self.assertEqual(quota_state(m)["tavily"]["observed_remaining"],3)
        self.assertFalse(quota_state(m)["tavily"]["reservation_authority"])
        m[0]["paygo_used"]=1;self.assertIsNone(quota_state(m)["tavily"]["observed_remaining"])
    def test_missing(self):self.assertIsNone(quota_state([{"provider":"firecrawl","status":"MISSING"}])["firecrawl"]["observed_remaining"])
    def test_no_credit(self):
        d={"research_gate":True,"candidate_offline_reloaded":{"correct":2,"robust":1},"baseline_offline":{"correct":1,"robust":0},"lost":["a"]}
        self.assertFalse(gate(d))
    def test_fallback(self):
        p=review({"a":{"capabilities":["web_search"],"blocker":"quota","evidence":"AUTH"},"b":{"capabilities":["web_search"],"blocker":"quota","evidence":"AUTH"}},["web_search"],["a"])
        self.assertEqual(p["routes"]["web_search"]["candidates"][0]["provider"],"b")
        self.assertFalse(p["execution_authority"])
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:{"heartbeat":heartbeat,"package":package,"restore":restore}[sys.argv[1]]()

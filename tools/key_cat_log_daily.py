"""KEY CAT-LOG R2: one bounded BEETLE discovery pilot, no paid fallback.
Fixed task, account-level preflight, create-only durable reservation before POST.
A reservation is never refunded after an uncertain outcome.
Not a general quota ledger, independent SNAP, or autonomous execution grant.
"""
import argparse, hashlib, json, os, re, time, unittest
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError

REPO="Hawkar-usls/Janus-Demiurge"
BRANCH="janus/key-observation-history"
DAY=datetime.now(timezone.utc).date().isoformat()
TASK_ID="key-cat-log-daily-"+DAY
TOPICS=("WISE infrared excess background galaxy contamination technosignatures","WISE AllWISE Atlas empirical point spread function extended source false positive","astronomical infrared excess dust cirrus galaxy source identification","Gaia WISE crossmatch proper motion infrared excess catalog completeness","astronomical gravitational lensing infrared image morphology identification","infrared technosignature searches multiwavelength followup WISE","WISE single exposure variability background source confusion")
QUERY={"query":TOPICS[datetime.now(timezone.utc).weekday()],"search_depth":"basic","max_results":3,"include_domains":["arxiv.org"],"include_domains_mode":"restrict","auto_parameters":False,"include_answer":False,"include_raw_content":False,"include_images":False,"include_usage":True}
TAVILY_KEY="JANUS_GOLEM_TAVILY_TOKEN"
class Hold(Exception):pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def sha(x):return hashlib.sha256(canon(x)).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def valid_int(v):return type(v) is int and v>=0
def safe_call(url,method,token,body=None):
    allowed={"https://api.tavily.com/usage","https://api.tavily.com/search"}
    prefix="https://api.github.com/repos/"+REPO+"/contents/key-history/"
    if url not in allowed and not (url.startswith(prefix) and re.fullmatch(r"(?:reservations|metabolism)/[a-zA-Z0-9_-]+\.json",url[len(prefix):])):
        raise Hold("endpoint_denied")
    if not token or "\r" in token or "\n" in token:raise Hold("credential_unavailable")
    headers={"Authorization":"Bearer "+token,"Accept":"application/json","Content-Type":"application/json"}
    if url.startswith(prefix):
        headers.update({"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    try:
        req=Request(url,method=method,headers=headers,data=None if body is None else canon(body))
        with build_opener(NoRedirect()).open(req,timeout=20) as r:
            raw=r.read(262145)
            if len(raw)>262144:raise Hold("response_bound")
            d=json.loads(raw)
            if not isinstance(d,dict):raise Hold("response_schema")
            return d
    except HTTPError as e:raise Hold("HTTP_"+str(e.code)) from None
    except (OSError,ValueError,TypeError):raise Hold("transport_or_schema") from None
def account_gate(d):
    a=d.get("account",{});k=d.get("key",{})
    if not isinstance(a,dict) or not isinstance(k,dict):raise Hold("usage_schema")
    fields=("plan_usage","plan_limit","paygo_usage")
    if any(not valid_int(a.get(f)) for f in fields):raise Hold("billing_fields_missing")
    if a.get("current_plan") not in ("Researcher","Free") or a["plan_limit"]!=1000:
        raise Hold("free_plan_unconfirmed")
    if "paygo_limit" not in a or a["paygo_usage"]!=0:raise Hold("paid_overage_not_zero")
    cap=a["paygo_limit"]
    # Owner confirmed no payment card or funded paid account on 2026-12-05.
    # NULL is not a verified hard cap: allow only one bounded public basic search.
    if cap is not None and (type(cap) is not int or cap!=0):raise Hold("paid_overage_not_zero")
    if cap is None and a["plan_limit"]-a["plan_usage"]<100:raise Hold("free_headroom_too_low")
    if not 0<=a["plan_usage"]<=a["plan_limit"]-1:raise Hold("free_quota_exhausted")
    if not valid_int(k.get("usage")):raise Hold("key_usage_unknown")
    limit=k.get("limit")
    if limit is not None and (not valid_int(limit) or k["usage"]>=limit):raise Hold("key_quota_exhausted")
    return {"plan":a["current_plan"],"plan_used":a["plan_usage"],"plan_limit":a["plan_limit"],"paygo_used":a["paygo_usage"],"paygo_limit":a["paygo_limit"],"billing_basis":"OWNER_NO_PAYMENT_METHOD_PLUS_FREE_PLAN_HEADROOM" if cap is None else "EXPLICIT_ZERO_CAP","provider_hard_cap_verified":cap is not None,"key_usage":k["usage"],"key_limit":limit}
def write_once(kind,name,d,token,call=safe_call):
    import base64
    url="https://api.github.com/repos/"+REPO+"/contents/key-history/"+kind+"/"+name+".json"
    b={"message":"KEY CAT-LOG R2 "+kind+" "+name,"branch":BRANCH,"content":base64.b64encode(canon(d)+b"\n").decode()}
    # Only immutable observation receipts may retry a rejected branch write.
    # A reservation is a one-shot resource gate: never retry it here.
    for attempt in range(4 if kind=="metabolism" else 1):
        try:
            reply=call(url,"PUT",token,b)
            break
        except Hold as exc:
            if kind!="metabolism" or str(exc)!="HTTP_409" or attempt==3:raise
            time.sleep(0.25*(2**attempt))
    commit=reply.get("commit",{}).get("sha","")
    if not isinstance(commit,str) or not re.fullmatch(r"[a-f0-9]{40}",commit):raise Hold("no_commit_receipt")
    return commit
def results(d):
    rows=d.get("results")
    if not isinstance(rows,list) or len(rows)>3:raise Hold("results_schema")
    out=[];seen=set()
    for r in rows:
        if not isinstance(r,dict):raise Hold("result_schema")
        url=r.get("url");title=r.get("title")
        if not isinstance(url,str) or len(url)>512 or not isinstance(title,str):continue
        p=urlsplit(url)
        if p.scheme!="https" or p.netloc not in ("arxiv.org") or p.query or p.fragment:continue
        if url in seen:continue
        seen.add(url)
        out.append({"url":url,"title":" ".join(title.split())[:240],"source_status":"UNVERIFIED_DISCOVERY","content_sha256":sha(r.get("content",""))})
    return out
def execute(env,call=safe_call):
    rid=env.get("GITHUB_RUN_ID","")
    if not rid.isdecimal():raise Hold("invalid_run_id")
    if env.get("GITHUB_REPOSITORY")!=REPO or env.get("GITHUB_REF") not in ("refs/heads/feature/key-cat-log-recurring","refs/heads/main") or env.get("GITHUB_RUN_ATTEMPT")!="1":raise Hold("runtime_scope")
    t=env.get(TAVILY_KEY,"");g=env.get("KEY_HISTORY_WRITE_TOKEN","")
    receipt={"schema":"janus.key.r22.pilot.v1","task":TASK_ID,"observed_utc":now(),"query_sha256":sha(QUERY),"run_id":rid,"provider":"tavily","organ":"CAT_LOG","reservation":None,"search_attempts":0,"sources":[],"before":None,"after":None,"paid_fallback":False,"training_admitted":False,"independent_snap":False,"gs_delta":None,"status":"HOLD"}
    try:
        usage=call("https://api.tavily.com/usage","GET",t)
        acct=usage.get("account")
        receipt["billing_shape"]={k:("MISSING" if not isinstance(acct,dict) or k not in acct else "NULL" if acct[k] is None else "INTEGER" if valid_int(acct[k]) else "STRING" if isinstance(acct[k],str) else "OTHER") for k in ("current_plan","plan_usage","plan_limit","paygo_usage","paygo_limit")}
        receipt["before"]=account_gate(usage)
        reservation={"schema":"janus.key.r22.reservation.v1","task":TASK_ID,"provider":"tavily","max_credits":1,"run_id":rid,"query_sha256":sha(QUERY),"created_utc":now(),"no_retry":True,"paid_fallback":False,"account_gate_sha256":sha(receipt["before"])}
        receipt["reservation"]=write_once("reservations",TASK_ID,reservation,g,call)
        receipt["search_attempts"]=1
        try:
            response=call("https://api.tavily.com/search","POST",t,QUERY)
            receipt["sources"]=results(response)
            usage=response.get("usage")
            receipt["reported_credits"]=usage.get("credits") if isinstance(usage,dict) and valid_int(usage.get("credits")) else None
            receipt["status"]="DISCOVERY_OBSERVED" if receipt["sources"] else "EMPTY_OR_FILTERED"
        finally:
            try:
                receipt["after"]=account_gate(call("https://api.tavily.com/usage","GET",t))
                if receipt["after"]["plan_used"]<receipt["before"]["plan_used"] or receipt["after"]["key_usage"]<receipt["before"]["key_usage"]:raise Hold("meter_reset")
            except Hold:
                receipt["status"]="HOLD_AFTER_METER"
                raise
        if receipt["reported_credits"]!=1:raise Hold("credit_drift_or_unknown")
        receipt["meter_attribution"]="EXACT_ONE" if receipt["after"]["plan_used"]-receipt["before"]["plan_used"]==1 and receipt["after"]["key_usage"]-receipt["before"]["key_usage"]==1 else "UNCERTAIN_SHARED_METER"
        receipt["next_day_policy"]="NEW_DAILY_RESERVATION_ONLY; NO_SAME_DAY_RETRY"
    except Hold as e:
        receipt["status"]="HOLD"
        receipt["reason"]=str(e)
    receipt["receipt_sha256"]=sha(receipt)
    # Persist the exact observation, even a denial, independently of expiring CI artifacts.
    try:
        receipt_commit=write_once("metabolism",rid,receipt,g,call)
    except Hold:receipt_commit=None
    return receipt,receipt_commit

class Tests(unittest.TestCase):
    def setUp(self):
        self.good={"account":{"current_plan":"Researcher","plan_usage":0,"plan_limit":1000,"paygo_usage":0,"paygo_limit":0},"key":{"usage":0,"limit":100}}
    def test_gate(self):self.assertEqual(account_gate(self.good)["paygo_limit"],0)
    def test_paygo(self):
        for v in (True,1,-1):
            d=json.loads(json.dumps(self.good));d["account"]["paygo_limit"]=v
            with self.assertRaises(Hold):account_gate(d)
    def test_nullable_owner_bounded(self):
        self.good["account"]["paygo_limit"]=None
        self.assertFalse(account_gate(self.good)["provider_hard_cap_verified"])
        self.good["account"]["plan_usage"]=901
        with self.assertRaises(Hold):account_gate(self.good)
    def test_missing_cap(self):
        del self.good["account"]["paygo_limit"]
        with self.assertRaises(Hold):account_gate(self.good)
    def test_quota(self):
        self.good["account"]["plan_usage"]=1000
        with self.assertRaises(Hold):account_gate(self.good)
    def test_wrong_plan(self):
        self.good["account"]["current_plan"]="Pro"
        with self.assertRaises(Hold):account_gate(self.good)
    def test_sources(self):
        d={"results":[{"url":"https://arxiv.org/abs/1234.5678","title":"Study","content":"sample"},{"url":"https://evil.test/a","title":"bad"}]}
        self.assertEqual(len(results(d)),1)
    def test_reservation_conflict_no_search(self):
        env={"GITHUB_RUN_ID":"1","GITHUB_REPOSITORY":REPO,"GITHUB_REF":"refs/heads/feature/key-cat-log-recurring","GITHUB_RUN_ATTEMPT":"1",TAVILY_KEY:"fake","KEY_HISTORY_WRITE_TOKEN":"fake"}
        seen=[]
        def mock(url,method,token,body=None):
            seen.append(url)
            if url.endswith("/usage"):return self.good
            if "/reservations/" in url:raise Hold("HTTP_422")
            return {"commit":{"sha":"a"*40}}
        d,_=execute(env,mock)
        self.assertEqual(d["search_attempts"],0)
        self.assertFalse(any(x.endswith("/search") for x in seen))
    def test_gate_before_reservation(self):
        self.good["account"]["paygo_limit"]=1
        env={"GITHUB_RUN_ID":"1","GITHUB_REPOSITORY":REPO,"GITHUB_REF":"refs/heads/feature/key-cat-log-recurring","GITHUB_RUN_ATTEMPT":"1",TAVILY_KEY:"fake","KEY_HISTORY_WRITE_TOKEN":"fake"}
        seen=[]
        def mock(url,method,token,body=None):
            seen.append(url)
            if url.endswith("/usage"):return self.good
            return {"commit":{"sha":"a"*40}}
        d,_=execute(env,mock)
        self.assertEqual(d["search_attempts"],0)
        self.assertFalse(any("/reservations/" in x for x in seen))
    def test_live_shape(self):
        env={"GITHUB_RUN_ID":"1","GITHUB_REPOSITORY":REPO,"GITHUB_REF":"refs/heads/feature/key-cat-log-recurring","GITHUB_RUN_ATTEMPT":"1",TAVILY_KEY:"fake","KEY_HISTORY_WRITE_TOKEN":"fake"}
        seen=[]
        def mock(url,method,token,body=None):
            seen.append(url)
            if url.endswith("/usage"):return self.good
            if url.endswith("/search"):
                self.good["account"]["plan_usage"]+=1;self.good["key"]["usage"]+=1
                return {"results":[{"url":"https://arxiv.org/abs/1234.5678","title":"Study","content":"test"}],"usage":{"credits":1}}
            return {"commit":{"sha":"a"*40}}
        d,c=execute(env,mock);self.assertEqual(d["status"],"DISCOVERY_OBSERVED")
        self.assertEqual(d["search_attempts"],1);self.assertTrue("/reservations/" in seen[1]);self.assertEqual(c,"a"*40)
if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["test","pilot"]);a=p.parse_args()
    if a.mode=="test":unittest.main(argv=[sys.argv[0]])
    else:
        try:
            r,c=execute(os.environ)
            Path("key-cat-log-daily-receipt.json").write_text(json.dumps(r,indent=2)+"\n")
            print(json.dumps({"receipt":r,"history_commit":c},indent=2))
            if not c:raise SystemExit(2)
            if r["reservation"] is not None:
                write_once("metabolism",TASK_ID,r,os.environ["KEY_HISTORY_WRITE_TOKEN"])
        except Hold as e:print(json.dumps({"status":"HOLD","reason":str(e)}));raise SystemExit(2)

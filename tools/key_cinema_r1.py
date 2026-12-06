"""CINEMA R1 central KEY broker: one pinned request, strict free-only gate."""
import json, os, re, unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, build_opener
from tools.key_cat_log_daily import Hold, NoRedirect, account_gate, canon, sha, safe_call, write_once
REPO="Hawkar-usls/Janus-Demiurge"
REQUEST_ID="cinema-r1-film-2008"
PIN="eb569ba0d81c62f9e9f4203e0b3230e7dd232294d020f9ac402c54592889ed18"
REQ_URL="https://raw.githubusercontent.com/Hawkar-usls/Janus_Cinema/"+PIN+"/requests/KEY_R1.json"
CAT_URL="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/8efcc95efb4dad390cc20d1095d3192620ee999a/data/JANUS_FILMS_LIBRARY.json"
QUERY={"query":"Ghost Dog The Way of the Samurai Jim Jarmusch director interview philosophy Criterion Janus Films","search_depth":"basic","max_results":3,"include_domains":["janusfilms.com","criterion.com"],"auto_parameters":False,"include_answer":False,"include_raw_content":False,"include_images":False,"include_usage":True}
def read_public(url):
    if url not in (REQ_URL,CAT_URL):raise Hold("source_scope")
    try:
        with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"JANUS-CINEMA-R1"}),timeout=20) as response:
            raw=response.read(600001)
        if len(raw)>600000:raise Hold("response_bound")
        return json.loads(raw)
    except (OSError,ValueError,TypeError):raise Hold("public_read_failed") from None
def validate(req,cat):
    expected={"schema":"janus.key.cinema.request.v1","request_id":REQUEST_ID,"organ":"cinema","film_id":2008,"capability":"web_search","max_credits":1,"paid_budget":0,"source_url":"https://www.janusfilms.com/films/2008","expected_output":"SOURCE_DISCOVERY_ONLY","controller":REPO}
    if not isinstance(req,dict) or any(type(req.get(k)) is not type(v) or req.get(k)!=v for k,v in expected.items()):raise Hold("request_denied")
    films=cat.get("films",[]) if isinstance(cat,dict) else []
    rows=[x for x in films if isinstance(x,dict) and x.get("id")==2008]
    if len(rows)!=1 or rows[0].get("title")!="Ghost Dog: The Way of the Samurai" or rows[0].get("source_url")!=req["source_url"]:raise Hold("catalog_mismatch")
    return rows[0]
def free_gate(d):
    a=account_gate(d)
    if a["paygo_limit"]!=0 or not a["provider_hard_cap_verified"]:raise Hold("explicit_zero_cap_required")
    if a["plan_limit"]-a["plan_used"]<100:raise Hold("free_headroom")
    return a
def pilot(env,read=read_public,call=safe_call,write=write_once):
    rid=env.get("GITHUB_RUN_ID","")
    if env.get("GITHUB_REPOSITORY")!=REPO or env.get("GITHUB_REF")!="refs/heads/main" or env.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal():raise Hold("runtime_scope")
    receipt={"schema":"janus.key.cinema.receipt.v1","request_id":REQUEST_ID,"request_commit":PIN,"organ":"cinema","run_id":rid,"observed_utc":datetime.now(timezone.utc).isoformat(),"status":"HOLD","provider_calls":0,"paid_budget":0,"paid_fallback":False,"native_training":False,"gs_delta":None}
    g=env.get("KEY_HISTORY_WRITE_TOKEN",""); t=env.get("JANUS_GOLEM_TAVILY_TOKEN","")
    try:
        req=read(REQ_URL);film=validate(req,read(CAT_URL))
        receipt.update({"request_sha256":sha(req),"catalog_title":film["title"],"catalog_access":"PASS","official_source":film["source_url"]})
        if not t or not g:raise Hold("central_credentials_unavailable")
        before=free_gate(call("https://api.tavily.com/usage","GET",t))
        receipt["before"]=before
        receipt["reservation"]=write("reservations",REQUEST_ID,{"schema":"janus.key.cinema.reservation.v1","request":REQUEST_ID,"organ":"cinema","max_credits":1,"paid_budget":0,"run_id":rid,"account_gate_sha256":sha(before),"no_retry":True},g,call)
        receipt["provider_calls"]=1
        response=call("https://api.tavily.com/search","POST",t,QUERY)
        after=free_gate(call("https://api.tavily.com/usage","GET",t));receipt["after"]=after
        if response.get("usage",{}).get("credits")!=1 or after["plan_used"]-before["plan_used"]!=1 or after["key_usage"]-before["key_usage"]!=1:raise Hold("meter_reconciliation")
        from urllib.parse import urlsplit
        sources=[]
        for row in response.get("results",[])[:3]:
            url=row.get("url","");p=urlsplit(url)
            if p.scheme=="https" and p.hostname in ("janusfilms.com","www.janusfilms.com","criterion.com","www.criterion.com") and not p.username and not p.password:
                sources.append({"url":url,"title":str(row.get("title",""))[:200],"status":"UNVERIFIED_DISCOVERY"})
        receipt["sources"]=sources
        receipt["status"]="FREE_QUOTA_PILOT_OBSERVED" if sources else "EMPTY_OR_FILTERED"
    except Hold as e:receipt["reason"]=str(e)
    receipt["receipt_sha256"]=sha(receipt)
    return receipt
class Tests(unittest.TestCase):
    def test_free_gate(self):
        d={"account":{"current_plan":"Free","plan_usage":5,"plan_limit":1000,"paygo_usage":0,"paygo_limit":0},"key":{"usage":5,"limit":100}}
        self.assertEqual(free_gate(d)["paygo_limit"],0)
        for cap in (None,1,True):
            d["account"]["paygo_limit"]=cap
            with self.assertRaises(Hold):free_gate(d)
    def test_runtime_scope(self):
        with self.assertRaises(Hold):pilot({})
    def test_denied_request(self):
        with self.assertRaises(Hold):validate({"paid_budget":1},{})
    def test_duplicate_never_dispatches(self):
        env={"GITHUB_REPOSITORY":REPO,"GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"1","KEY_HISTORY_WRITE_TOKEN":"fake","JANUS_GOLEM_TAVILY_TOKEN":"fake"}
        req={"schema":"janus.key.cinema.request.v1","request_id":REQUEST_ID,"organ":"cinema","film_id":2008,"capability":"web_search","max_credits":1,"paid_budget":0,"source_url":"https://www.janusfilms.com/films/2008","expected_output":"SOURCE_DISCOVERY_ONLY","controller":REPO}
        cat={"films":[{"id":2008,"title":"Ghost Dog: The Way of the Samurai","source_url":req["source_url"]}]}
        d={"account":{"current_plan":"Free","plan_usage":5,"plan_limit":1000,"paygo_usage":0,"paygo_limit":0},"key":{"usage":5,"limit":100}}
        def read(url):return req if url==REQ_URL else cat
        def call(url,method,token,body=None):
            if not url.endswith("/usage"):self.fail("unexpected dispatch")
            return d
        def write(*args):raise Hold("reservation_conflict")
        result=pilot(env,read,call,write)
        self.assertEqual(result["provider_calls"],0)
        self.assertEqual(result["reason"],"reservation_conflict")
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:
        receipt=pilot(os.environ)
        Path("cinema-key-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        c=write_once("metabolism",REQUEST_ID+"-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"])
        print(json.dumps({"receipt":receipt,"receipt_commit":c}))

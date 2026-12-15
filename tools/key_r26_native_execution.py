"""R2.6 finite native task pilot. No general-purpose executor or paid fallback.
Live research spine -> checkpoint scores -> abstention or one permitted route.
A dedicated create-once budget ledger is updated with GitHub blob CAS.
The ledger bounds this pilot, not independent consumers of the same account.
"""
import argparse,base64,hashlib,json,math,os,re,sys,unittest
from pathlib import Path
from datetime import datetime,timezone
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
REPO="Hawkar-usls/Janus-Demiurge"
REF="refs/heads/feature/key-r26-native-execution"
HISTORY="janus/key-observation-history"
ROOT="https://api.github.com/repos/"+REPO+"/contents/key-history/"
LEDGER="rowan/R26_LEDGER.json"
METER="https://api.firecrawl.dev/v2/team/credit-usage"
SCRAPE="https://api.firecrawl.dev/v2/scrape"
EMBED="https://integrate.api.nvidia.com/v1/embeddings"
MODEL="nvidia/nemotron-3.5-embed-1b"
IDS=["2611.05612v2","2611.07695v1","2611.07245v1"]
QUERY="Check that two programs satisfy a relational contract using machine-verifiable evidence."
ROUTES={"NO_ACTION":None,"RETINA_FIRECRAWL":"firecrawl","GOLEM_NVIDIA":"nvidia"}
COSTS={"RETINA_FIRECRAWL":{"firecrawl":1},"GOLEM_NVIDIA":{"nvidia":2}}
class Hold(Exception):pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def canon(d):return json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def sha(d):return hashlib.sha256(canon(d)).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def call(url,method,key,body=None):
    if not key or "\n" in key or "\r" in key:raise Hold("credential_missing")
    if url not in (METER,SCRAPE,EMBED) and not re.fullmatch(re.escape(ROOT)+r"(?:rowan/R26_LEDGER\.json(?:\?ref=janus/key-observation-history)?|metabolism/[0-9]+-r26\.json)",url):raise Hold("endpoint_denied")
    headers={"Authorization":"Bearer "+key,"Accept":"application/json","Content-Type":"application/json"}
    if url.startswith(ROOT):headers.update({"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    try:
        q=Request(url,method=method,headers=headers,data=None if body is None else canon(body))
        with build_opener(NoRedirect()).open(q,timeout=45) as r:
            raw=r.read(1000001)
            if len(raw)>1000000:raise Hold("response_bound")
            d=json.loads(raw)
            if not isinstance(d,dict):raise Hold("response_schema")
            return d
    except HTTPError as e:raise Hold("HTTP_"+str(e.code)) from None
    except (OSError,ValueError,TypeError):raise Hold("transport_or_schema") from None
def source():
    raw=Path("janus_model/state/JANUS_RESEARCH_SPINE.json").read_bytes()
    d=json.loads(raw)
    beetle=d["research_spine"]["beetle"]
    if beetle["status"]!="TRIAGED_TO_RESEARCH_CONTEXT_NOT_VERIFIED":raise Hold("research_status")
    rows=[]
    for ident in IDS:
        matches=[r for r in beetle["research_routes"] if r["source_url"]=="https://arxiv.org/abs/"+ident]
        if len(matches)!=1:raise Hold("research_source_changed")
        r=matches[0]
        if not isinstance(r["title"],str) or not 1<=len(r["title"])<=200:raise Hold("title")
        rows.append({k:r[k] for k in ("candidate_id","source_url","title","context_id")})
    return {"source_sha256":hashlib.sha256(raw).hexdigest(),"beetle_sequence":beetle["last_processed_sequence"],"rows":rows,"task":"Assess a real BEETLE candidate for certified relational program verification","query":QUERY,"authored_task_envelope":True}
def select(score_fn,context):
    orders=[list(ROUTES),list(reversed(ROUTES))]
    results=[]
    for order in orders:
        prompt="JANUS RESOURCE DECISION|Need: verify programs. Existing BEETLE titles only. Choose abstain, extract Whiel source, or rank three paper titles. Options: "+", ".join(order)+"|NEXT="
        scores={x:float(score_fn(prompt,x)) for x in order}
        if any(not math.isfinite(x) for x in scores.values()):raise Hold("nonfinite_nll")
        best=min(scores,key=scores.get);margin=scores["NO_ACTION"]-scores[best]
        results.append({"order":order,"scores":scores,"best":best,"margin_over_no_action":margin})
    first=results[0]["best"]
    selected=first if first!="NO_ACTION" and all(r["best"]==first and r["margin_over_no_action"]>=0.03 for r in results) else "NO_ACTION"
    return {"selected":selected,"scores":results,"margin_required":0.03,"source":context,"policy":"two_order_agreement_and_margin","choice_is_authority":False}
def decide():
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt")
    model,_=load_checkpoint(cp)
    with torch.no_grad():d=select(lambda p,c:continuation_avg_nll(model,p,c),source())
    d.update(schema="janus.key.r26.native_decision.v1",checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),run_id=os.environ.get("GITHUB_RUN_ID"),source_commit=os.environ.get("GITHUB_SHA"))
    d["decision_sha256"]=sha(d)
    Path("key-r26-decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps(d,indent=2))
def transition(d,task,route,run):
    if set(d)!={"schema","paid_budget_microusd","remaining","max_tasks","reservations"} or d["schema"]!="janus.key.r26.ledger.v1" or type(d["paid_budget_microusd"]) is not int or d["paid_budget_microusd"]!=0 or type(d["max_tasks"]) is not int or d["max_tasks"]!=1:raise Hold("ledger_schema")
    q=d["remaining"];old=d["reservations"]
    if set(q)!={"firecrawl","nvidia"} or any(type(x) is not int or x<0 for x in q.values()) or q["firecrawl"]>1 or q["nvidia"]>2 or not isinstance(old,dict):raise Hold("ledger_quota")
    if old:raise Hold("lifetime_task_budget_exhausted")
    if route not in COSTS:raise Hold("route_not_admitted")
    cost=COSTS[route]
    if any(q[k]<v for k,v in cost.items()):raise Hold("quota_exhausted")
    n=json.loads(json.dumps(d))
    for k,v in cost.items():n["remaining"][k]-=v
    n["reservations"][task]={"route":route,"cost":cost,"run_id":run,"no_retry":True}
    return n
def reserve(task,route,run,key,transport=call):
    data=transport(ROOT+LEDGER+"?ref="+HISTORY,"GET",key)
    blob=data.get("sha")
    if not isinstance(blob,str) or not re.fullmatch(r"[a-f0-9]{40}",blob) or data.get("encoding")!="base64":raise Hold("ledger_blob")
    try:raw=base64.b64decode(data["content"].replace("\n",""),validate=True);d=json.loads(raw)
    except (KeyError,ValueError,TypeError):raise Hold("ledger_decode") from None
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=blob:raise Hold("ledger_hash")
    n=transition(d,task,route,run)
    # GitHub Contents API requires exact prior blob SHA to update; conflict is terminal.
    reply=transport(ROOT+LEDGER,"PUT",key,{"branch":HISTORY,"sha":blob,"message":"KEY R2.6 reserve "+task,"content":base64.b64encode(canon(n)+b"\n").decode()})
    c=reply.get("commit",{}).get("sha")
    if not isinstance(c,str) or not re.fullmatch(r"[a-f0-9]{40}",c):raise Hold("reservation_receipt_missing")
    return {"commit":c,"prior_blob":blob,"remaining":n["remaining"],"cost":COSTS[route]}
def fire_meter(d):
    x=d.get("data",d);p=x.get("planCredits");r=x.get("remainingCredits")
    if type(p) is not int or p!=1000 or type(r) is not int or not 0<=r<=p:raise Hold("free_plan_unconfirmed")
    return r
def vectors(d,n):
    rows=d.get("data")
    if not isinstance(rows,list) or len(rows)!=n or any(not isinstance(r,dict) or type(r.get("index")) is not int for r in rows):raise Hold("vectors")
    rows=sorted(rows,key=lambda r:r["index"])
    if [r["index"] for r in rows]!=list(range(n)):raise Hold("indices")
    out=[]
    for r in rows:
        v=r.get("embedding")
        if not isinstance(v,list) or len(v)!=2048 or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):raise Hold("vector_shape")
        z=math.sqrt(sum(x*x for x in v))
        if not math.isfinite(z) or z<=0:raise Hold("vector_norm")
        out.append([x/z for x in v])
    return out
def evaluate_retrieval(titles,q,docs):
    scores=[sum(a*b for a,b in zip(q,v)) for v in docs]
    words=lambda s:set(re.findall(r"[a-z]+",s.lower()))
    lex=[len(words(QUERY)&words(t)) for t in titles]
    return {"cosine_scores":scores,"lexical_scores":lex,"expected_candidate_index":0,"semantic_unique_top1":scores[0]>max(scores[1:]),"lexical_unique_top1":lex[0]>max(lex[1:]),"evaluation":"AUTHORED_RELEVANCE_CHECK_NOT_INDEPENDENT"}
def execute():
    rid=os.environ.get("GITHUB_RUN_ID","")
    if not rid.isdecimal() or os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!=REF or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise Hold("runtime_scope")
    d=json.loads(Path("key-r26-decision.json").read_text());h=d.pop("decision_sha256")
    if sha(d)!=h or d["run_id"]!=rid or d["source_commit"]!=os.environ.get("GITHUB_SHA") or d["source"]!=source():raise Hold("decision_binding")
    # Re-evaluate stored numerical gate without re-running the model.
    route=d["selected"];scores=d["scores"]
    if route not in ROUTES or len(scores)!=2:raise Hold("route_schema")
    if route!="NO_ACTION" and any(min(s["scores"],key=s["scores"].get)!=route or s["scores"]["NO_ACTION"]-s["scores"][route]<0.03 for s in scores):raise Hold("selection_gate")
    g=os.environ.get("KEY_HISTORY_WRITE_TOKEN","")
    task="key-r26-beetle-relational-verification-v1"
    r={"schema":"janus.key.r26.execution.v1","task":task,"run_id":rid,"observed_utc":utc(),"decision":d,"decision_sha256":h,"selected":route,"status":"NO_ACTION_NATIVE" if route=="NO_ACTION" else "HOLD","attempts":0,"reservation":None,"result":None,"provider_hard_cap_verified":False,"paid_fallback":False,"native_training":False,"independent_snap":False,"gs_delta":None}
    try:
        if route=="RETINA_FIRECRAWL":
            key=os.environ.get("JANUS_GOLEM_FIRECRAWL_TOKEN","")
            before=fire_meter(call(METER,"GET",key))
            if before<100:raise Hold("free_headroom")
            r["before"]=before;r["reservation"]=reserve(task,route,rid,g)
            url=d["source"]["rows"][0]["source_url"]
            r["attempts"]+=1
            try:
                x=call(SCRAPE,"POST",key,{"url":url,"formats":["markdown"],"onlyMainContent":True,"timeout":30000})
                a=x.get("data",{});m=a.get("metadata",{});md=a.get("markdown")
                if x.get("success") is not True or not isinstance(md,str) or not 100<=len(md)<=200000 or m.get("statusCode")!=200 or m.get("sourceURL",m.get("url")) not in (url,url[:-2]):raise Hold("source_identity")
                norm=" ".join(md.lower().split());checks={w:w in norm for w in ("whiel","relational","verification","abstract")}
                r["result"]={"url":url,"content_sha256":hashlib.sha256(md.encode()).hexdigest(),"markdown_chars":len(md),"checks":checks,"utility_pass":all(checks.values()),"evidence_class":"EXTERNAL_UNVERIFIED"}
            finally:
                r["after"]=fire_meter(call(METER,"GET",key))
                if before-r["after"]!=1:raise Hold("meter_reconciliation")
            r["status"]="RESULT_OBSERVED" if r["result"]["utility_pass"] else "UTILITY_FAIL"
        elif route=="GOLEM_NVIDIA":
            key=os.environ.get("NVIDIA_API_KEY","")
            if not key:raise Hold("credential_missing")
            titles=[x["title"] for x in d["source"]["rows"]]
            r["reservation"]=reserve(task,route,rid,g)
            r["attempts"]+=1
            docs=vectors(call(EMBED,"POST",key,{"model":MODEL,"input":titles,"input_type":"passage","encoding_format":"float"}),3)
            r["attempts"]+=1
            q=vectors(call(EMBED,"POST",key,{"model":MODEL,"input":[QUERY],"input_type":"query","encoding_format":"float"}),1)[0]
            r["result"]=evaluate_retrieval(titles,q,docs)
            r["status"]="RESULT_OBSERVED__ACCOUNT_METER_UNAVAILABLE" if r["result"]["semantic_unique_top1"] else "UTILITY_FAIL__ACCOUNT_METER_UNAVAILABLE"
    except Hold as e:r["status"]="HOLD";r["reason"]=str(e)
    r["receipt_sha256"]=sha(r)
    Path("key-r26-execution.json").write_text(json.dumps(r,indent=2)+"\n")
    reply=call(ROOT+"metabolism/"+rid+"-r26.json","PUT",g,{"branch":HISTORY,"message":"KEY R2.6 native decision and outcome "+rid,"content":base64.b64encode(canon(r)+b"\n").decode()})
    commit=reply.get("commit",{}).get("sha")
    if not isinstance(commit,str) or not re.fullmatch(r"[a-f0-9]{40}",commit):raise Hold("receipt_commit_missing")
    print(json.dumps({"receipt":r,"history_commit":commit},indent=2))
class Tests(unittest.TestCase):
    def setUp(self):self.s={"schema":"janus.key.r26.ledger.v1","paid_budget_microusd":0,"remaining":{"firecrawl":1,"nvidia":2},"max_tasks":1,"reservations":{}}
    def test_native_action(self):
        self.assertEqual(select(lambda p,c:1.0 if c=="GOLEM_NVIDIA" else 2.0,{})["selected"],"GOLEM_NVIDIA")
    def test_abstain(self):self.assertEqual(select(lambda p,c:1.0, {})["selected"],"NO_ACTION")
    def test_order_disagreement(self):
        self.assertEqual(select(lambda p,c:1.0 if c==("GOLEM_NVIDIA" if "Options: NO_ACTION" in p else "RETINA_FIRECRAWL") else 2.0,{})["selected"],"NO_ACTION")
    def test_reserve(self):
        n=transition(self.s,"test","GOLEM_NVIDIA","1")
        self.assertEqual(n["remaining"]["nvidia"],0);self.assertEqual(self.s["remaining"]["nvidia"],2)
        with self.assertRaises(Hold):transition(n,"new","RETINA_FIRECRAWL","2")
    def test_paid(self):
        self.s["paid_budget_microusd"]=1
        with self.assertRaises(Hold):transition(self.s,"test","RETINA_FIRECRAWL","1")
    def test_cas_conflict(self):
        raw=canon(self.s);blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        def mock(url,m,k,b=None):
            if m=="GET":return {"sha":blob,"encoding":"base64","content":base64.b64encode(raw).decode()}
            self.assertEqual(b["sha"],blob);raise Hold("HTTP_409")
        with self.assertRaises(Hold):reserve("test","RETINA_FIRECRAWL","1","mock",mock)
    def test_meter(self):self.assertEqual(fire_meter({"data":{"planCredits":1000,"remainingCredits":999}}),999)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    elif sys.argv[1]=="decide":decide()
    elif sys.argv[1]=="execute":execute()
    else:raise SystemExit(2)

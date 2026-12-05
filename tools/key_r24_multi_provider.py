"""KEY R2.4: two bounded, independent provider trials; no retries.
Free plan headroom + owner attestation, not a verified global monetary cap.
One immutable reservation per task; use existing KEY history write_once.
External content is evidence, not instructions or training authority.
"""
import hashlib,json,math,os,re,unittest,sys
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,build_opener
from urllib.error import HTTPError
from tools.key_r22_metabolism import (Hold,NoRedirect,canon,sha,write_once,valid_int,safe_call,now)
REPO="Hawkar-usls/Janus-Demiurge"
REF="refs/heads/feature/key-r24-multi-provider"
FC_USAGE="https://api.firecrawl.dev/v2/team/credit-usage"
FC_SCRAPE="https://api.firecrawl.dev/v2/scrape"
NV_EMBED="https://integrate.api.nvidia.com/v1/embeddings"
PAPER="https://arxiv.org/abs/2308.08747"
MODEL="nvidia/nemotron-3.5-embed-1b"
TASKS={"firecrawl":"key-r24-retina-arxiv-2308-08747-v1","nvidia":"key-r24-golem-semantic-retrieval-v1"}
DOCS=[
    "An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning",
    "Equivariant Deep Learning in Direct-Product Space for Electronic-Structure Hamiltonian Prediction",
    "How Many Real Photos Does It Take? Finite-Sample False-Alarm Control of Real-AI Image Detectors under Paired Camera-Processing Shift"
]
QUERY="Preserve old language skills when learning new tasks in a neural network."
def provider_call(url,method,key,body=None):
    if url not in (FC_USAGE,FC_SCRAPE,NV_EMBED):raise Hold("endpoint_denied")
    if not key or "\r" in key or "\n" in key:raise Hold("credential_missing")
    try:
        req=Request(url,method=method,data=None if body is None else canon(body),headers={"Authorization":"Bearer "+key,"Accept":"application/json","Content-Type":"application/json"})
        with build_opener(NoRedirect()).open(req,timeout=45) as r:
            raw=r.read(1_000_001)
            if len(raw)>1_000_000:raise Hold("response_bound")
            data=json.loads(raw)
            if not isinstance(data,dict):raise Hold("schema")
            return data
    except HTTPError as e:raise Hold("HTTP_"+str(e.code)) from None
    except (OSError,ValueError,TypeError):raise Hold("transport_or_schema") from None
def fire_meter(d):
    a=d.get("data",d)
    if not isinstance(a,dict):raise Hold("meter_schema")
    p=a.get("planCredits");r=a.get("remainingCredits")
    if not valid_int(p) or p!=1000 or not valid_int(r) or r>p:raise Hold("free_plan_unconfirmed")
    return {"plan_credits":p,"remaining":r}
def fire_result(d):
    a=d.get("data",{})
    if d.get("success") is not True or not isinstance(a,dict):raise Hold("scrape_not_successful")
    md=a.get("markdown");meta=a.get("metadata",{})
    if not isinstance(md,str) or not 100<=len(md)<=200000 or not isinstance(meta,dict):raise Hold("scrape_schema")
    url=meta.get("sourceURL",meta.get("url"))
    if url!=PAPER:raise Hold("source_url_mismatch")
    status=meta.get("statusCode")
    if type(status) is not int or status!=200:raise Hold("source_http_not_200")
    norm=" ".join(md.lower().split())
    checks={k:term in norm for k,term in (("paper_title","catastrophic forgetting"),("abstract","abstract"),("continual_finetuning","continual fine-tuning"),("arxiv_id","2308.08747"))}
    if not all(checks[k] for k in ("paper_title","abstract","continual_finetuning")):raise Hold("content_identity_missing")
    return {"source":PAPER,"markdown_chars":len(md),"content_sha256":hashlib.sha256(md.encode()).hexdigest(),"checks":checks,"source_status":"EXTRACTED_EXTERNAL_UNVERIFIED"}
def score_vectors(d):
    rows=d.get("data")
    if not isinstance(rows,list) or len(rows)!=4:raise Hold("embedding_count")
    if any(not isinstance(r,dict) or type(r.get("index")) is not int for r in rows):raise Hold("embedding_index")
    rows=sorted(rows,key=lambda r:r["index"])
    if [r["index"] for r in rows]!=list(range(4)):raise Hold("embedding_index")
    vs=[r.get("embedding") for r in rows]
    if any(not isinstance(v,list) or len(v)!=2048 or any(type(x) not in (float,int) or not math.isfinite(x) for x in v) for v in vs):raise Hold("embedding_shape")
    try:
        norms=[math.sqrt(sum(x*x for x in v)) for v in vs]
        if any(not math.isfinite(n) or n<=0 for n in norms):raise Hold("embedding_norm")
        scores=[sum((x/norms[0])*(y/norms[i+1]) for x,y in zip(vs[0],v)) for i,v in enumerate(vs[1:])]
        if any(not math.isfinite(v) or abs(v)>1.000001 for v in scores):raise Hold("similarity_range")
    except (OverflowError,ValueError):raise Hold("similarity_error") from None
    lex=[len(set(re.findall(r"[a-z]+",QUERY.lower()))&set(re.findall(r"[a-z]+",p.lower()))) for p in DOCS]
    rank=sorted(range(3),key=lambda i:(-scores[i],i))
    return {"model":MODEL,"dimensions":2048,"vectors":4,"candidate_titles":DOCS,"query":QUERY,"cosine_scores":[round(s,6) for s in scores],"rank":rank,"expected_index":0,"semantic_top1_correct":rank[0]==0,"lexical_overlap":lex,"lexical_unique_top1_correct":lex[0]>max(lex[1:]),"embedding_sha256":sha(vs),"evaluation":"SINGLE_AUTHORED_RETRIEVAL_CASE_NOT_INDEPENDENT"}
def execute(provider,env,call=provider_call,gitcall=safe_call):
    rid=env.get("GITHUB_RUN_ID","")
    if not rid.isdecimal() or env.get("GITHUB_REPOSITORY")!=REPO or env.get("GITHUB_REF")!=REF or env.get("GITHUB_RUN_ATTEMPT")!="1":raise Hold("runtime_scope")
    g=env.get("KEY_HISTORY_WRITE_TOKEN","")
    key=env.get("JANUS_GOLEM_FIRECRAWL_TOKEN" if provider=="firecrawl" else "NVIDIA_API_KEY","")
    task=TASKS[provider]
    r={"schema":"janus.key.r24.pilot.v1","provider":provider,"task":task,"run_id":rid,"observed_utc":now(),"owner_attestation":"2026-12-05 no payment card or paid funds","paid_fallback":False,"provider_hard_cap_verified":False,"reservation":None,"attempts":0,"status":"HOLD","before":None,"after":None,"result":None,"training_admitted":False,"independent_snap":False,"gs_delta":None}
    try:
        if not key:raise Hold("credential_missing")
        if provider=="firecrawl":
            r["before"]=fire_meter(call(FC_USAGE,"GET",key))
            if r["before"]["remaining"]<100:raise Hold("free_headroom_too_low")
            body={"url":PAPER,"formats":["markdown"],"onlyMainContent":True,"timeout":30000}
            url=FC_SCRAPE
            budget={"credits":1,"pages":1}
        else:
            # Developer NIM prototyping endpoint only; historical successful embed1 route.
            # No paid service selection, one fixed public batch, no automatic schedule.
            body={"model":MODEL,"input":[QUERY]+DOCS,"input_type":"passage","encoding_format":"float"}
            url=NV_EMBED;budget={"requests":1,"texts":4}
            r["before"]={"entitlement_basis":"NVIDIA Developer Program free prototyping terms + owner attestation","account_balance":None}
        res={"schema":"janus.key.r24.reservation.v1","provider":provider,"task":task,"run_id":rid,"request_sha256":sha(body),"bound":budget,"paid_fallback":False,"no_retry":True}
        r["reservation"]=write_once("reservations",task,res,g,gitcall)
        r["attempts"]=1
        try:
            output=call(url,"POST",key,body)
            r["result"]=fire_result(output) if provider=="firecrawl" else score_vectors(output)
            r["status"]="RESULT_OBSERVED"
        finally:
            if provider=="firecrawl":
                r["after"]=fire_meter(call(FC_USAGE,"GET",key))
                delta=r["before"]["remaining"]-r["after"]["remaining"]
                r["observed_credit_delta"]=delta
                if delta!=1:raise Hold("meter_reconciliation_required")
        if provider=="nvidia":
            r["status"]="RESULT_OBSERVED__ACCOUNT_METER_UNAVAILABLE"
    except Hold as e:
        r["status"]="HOLD";r["reason"]=str(e)
    r["receipt_sha256"]=sha(r)
    try:c=write_once("metabolism",rid+"-"+provider,r,g,gitcall)
    except Hold:c=None
    return r,c
class Tests(unittest.TestCase):
    def test_meter(self):self.assertEqual(fire_meter({"data":{"planCredits":1000,"remainingCredits":999}})["remaining"],999)
    def test_invalid_meter(self):
        for p,r in ((True,1),(5000,1000),(1000,1001),(1000,-1)):
            with self.assertRaises(Hold):fire_meter({"data":{"planCredits":p,"remainingCredits":r}})
    def test_content(self):
        d={"success":True,"data":{"markdown":("Abstract catastrophic forgetting continual fine-tuning 2308.08747 "*4),"metadata":{"sourceURL":PAPER,"statusCode":200}}}
        self.assertTrue(fire_result(d)["checks"]["paper_title"])
        d["data"]["metadata"]["sourceURL"]="https://example.com"
        with self.assertRaises(Hold):fire_result(d)
    def test_rank(self):
        a=[1.0]+[0.0]*2047;b=[0.0,1.0]+[0.0]*2046
        self.assertTrue(score_vectors({"data":[{"index":i,"embedding":v} for i,v in enumerate([a,a,b,b])]})["semantic_top1_correct"])
    def test_invalid_vectors(self):
        with self.assertRaises(Hold):score_vectors({"data":[]})
    def test_reservation_conflict(self):
        env={"GITHUB_RUN_ID":"1","GITHUB_REPOSITORY":REPO,"GITHUB_REF":REF,"GITHUB_RUN_ATTEMPT":"1","KEY_HISTORY_WRITE_TOKEN":"test","NVIDIA_API_KEY":"test"}
        def provider(*a):self.fail("provider must not be called")
        def git(url,*a):
            if "/reservations/" in url:raise Hold("HTTP_422")
            return {"commit":{"sha":"a"*40}}
        r,c=execute("nvidia",env,provider,git)
        self.assertEqual(r["attempts"],0);self.assertEqual(r["status"],"HOLD");self.assertEqual(c,"a"*40)
    def test_fire_headroom(self):
        env={"GITHUB_RUN_ID":"1","GITHUB_REPOSITORY":REPO,"GITHUB_REF":REF,"GITHUB_RUN_ATTEMPT":"1","KEY_HISTORY_WRITE_TOKEN":"test","JANUS_GOLEM_FIRECRAWL_TOKEN":"test"}
        def provider(url,method,*a):
            self.assertEqual(method,"GET")
            return {"data":{"planCredits":1000,"remainingCredits":99}}
        def git(url,*a):
            self.assertNotIn("/reservations/",url)
            return {"commit":{"sha":"a"*40}}
        r,_=execute("firecrawl",env,provider,git)
        self.assertEqual(r["attempts"],0)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:
        provider=sys.argv[1]
        if provider not in TASKS:raise SystemExit(2)
        r,c=execute(provider,os.environ)
        Path("key-r24-"+provider+".json").write_text(json.dumps(r,indent=2)+"\n")
        print(json.dumps({"receipt":r,"history_commit":c},indent=2))
        if not c:raise SystemExit(2)

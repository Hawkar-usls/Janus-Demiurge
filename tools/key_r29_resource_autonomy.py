"""KEY R2.9: bounded recurring research intake, free direct source first.
Public arXiv metadata only. Git CAS monthly ledger; one provider credit per UTC day,
four per month; no retries after reservation, no paid fallback, no weight changes.
"""
import base64,hashlib,json,os,re,sys,unittest,html
from datetime import datetime,timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
REPO="Hawkar-usls/Janus-Demiurge"
HISTORY="janus/key-observation-history"
ROOT="https://api.github.com/repos/"+REPO+"/contents/key-history/"
METER="https://api.firecrawl.dev/v2/team/credit-usage"
SCRAPE="https://api.firecrawl.dev/v2/scrape"
# Explicitly reviewed public targets from the existing BEETLE spine.
TARGETS=("2611.05612v2","2611.08461v1","2611.07695v1","2611.07245v1")
FAILED_PREVIOUS={"2611.05612v2"} # direct recovery only; never charge again
MAX_MONTH=4
class Hold(Exception):pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def canon(d):return json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def sha(d):return hashlib.sha256(canon(d)).hexdigest()
def utc():return datetime.now(timezone.utc)
def target_url(i):return "https://arxiv.org/abs/"+i
def transport(url,method="GET",key=None,body=None):
    git=url.startswith(ROOT) and re.fullmatch(r"(?:rowan/r29-[0-9]{4}-[0-9]{2}\.json|r29/(?:evidence|outcomes|claims)/[0-9.]+v[0-9]+\.json|r29/cycles/[0-9]+\.json)(?:\?ref=janus/key-observation-history)?",url[len(ROOT):])
    direct=url in [target_url(i) for i in TARGETS]
    if not (git or direct or url in (METER,SCRAPE)):raise Hold("endpoint_denied")
    if direct and (key or body is not None or method!="GET"):raise Hold("direct_scope")
    headers={"User-Agent":"JANUS-KEY/2.9 bounded research intake","Accept":"text/html" if direct else "application/json"}
    if not direct:
        if not key or "\n" in key or "\r" in key:raise Hold("credential_missing")
        headers.update({"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    if git:headers.update({"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    try:
        req=Request(url,method=method,data=None if body is None else canon(body),headers=headers)
        with build_opener(NoRedirect()).open(req,timeout=25) as r:
            raw=r.read(1_000_001)
            if len(raw)>1_000_000:raise Hold("response_bound")
            if direct:return raw.decode("utf-8",errors="replace")
            d=json.loads(raw)
            if not isinstance(d,dict):raise Hold("schema")
            return d
    except HTTPError as e:raise Hold("HTTP_"+str(e.code)) from None
    except (OSError,ValueError,TypeError):raise Hold("transport_or_schema") from None
def read_git(path,key,call=transport):
    try:r=call(ROOT+path+"?ref="+HISTORY,"GET",key)
    except Hold as e:
        if str(e)=="HTTP_404":return None,None
        raise
    try:raw=base64.b64decode(r["content"].replace("\n",""),validate=True);d=json.loads(raw)
    except (KeyError,ValueError,TypeError):raise Hold("git_decode") from None
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob!=r.get("sha"):raise Hold("git_blob_hash")
    return d,blob
def write_git(path,d,key,blob=None,call=transport):
    body={"branch":HISTORY,"message":"KEY R2.9 "+path,"content":base64.b64encode(canon(d)+b"\n").decode()}
    if blob:body["sha"]=blob
    r=call(ROOT+path,"PUT",key,body);c=r.get("commit",{}).get("sha")
    if not isinstance(c,str) or not re.fullmatch(r"[a-f0-9]{40}",c):raise Hold("commit_missing")
    return c
def meter(d):
    a=d.get("data",d);p=a.get("planCredits");r=a.get("remainingCredits")
    if type(p) is not int or p!=1000 or type(r) is not int or not 0<=r<=1000:raise Hold("free_plan_unconfirmed")
    return r
def transition(d,month,day,ident,remaining):
    if ident not in TARGETS or ident in FAILED_PREVIOUS:raise Hold("provider_route_denied")
    if type(remaining) is not int or remaining<100 or remaining>1000:raise Hold("free_headroom")
    if d is None:d={"schema":"janus.key.r29.monthly.v1","month":month,"paid_budget":0,"max_credits":MAX_MONTH,"reservations":{}}
    if set(d)!={"schema","month","paid_budget","max_credits","reservations"} or d["schema"]!="janus.key.r29.monthly.v1" or d["month"]!=month or type(d["paid_budget"]) is not int or d["paid_budget"]!=0 or type(d["max_credits"]) is not int or d["max_credits"]!=MAX_MONTH:raise Hold("ledger_schema")
    old=d["reservations"]
    if not isinstance(old,dict) or len(old)>=MAX_MONTH or day in old or any(v.get("target")==ident for v in old.values()):raise Hold("budget_exhausted_or_duplicate")
    n=json.loads(json.dumps(d));n["reservations"][day]={"target":ident,"credits":1,"remaining_before":remaining,"no_retry":True}
    return n
class Meta(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.fields={}
    def handle_starttag(self,tag,attrs):
        if tag!="meta":return
        d=dict(attrs);k=d.get("name",d.get("property","")).lower();v=d.get("content","")
        if k in ("citation_title","citation_arxiv_id","citation_abstract","description","og:description","citation_author","citation_date"):
            if isinstance(v,str) and len(v)<=20000:self.fields.setdefault(k,[]).append(v)
def words(s):return " ".join(s.split())
def title_key(s):return re.sub(r"[^a-z0-9]+","",s.lower())
def parse_text(text,ident,title,mode):
    if not isinstance(text,str) or not 100<=len(text)<=1000000:raise Hold("body_bound")
    abstract=None;method=None
    if mode=="html":
        p=Meta();p.feed(text);f=p.fields
        observed=f.get("citation_arxiv_id",[""])[0]
        names=f.get("citation_title",[])
        if not names or title_key(names[0])!=title_key(title):raise Hold("title_mismatch")
        if observed and observed.split("v")[0]!=ident.split("v")[0]:raise Hold("id_mismatch")
        for k in ("citation_abstract","description","og:description"):
            if f.get(k):
                val=words(f[k][0])
                if len(val)>=100:
                    abstract=re.sub(r"(?i)^abstract\s*:\s*","",val);method="meta_"+k;break
    else:
        if title_key(title) not in title_key(text):raise Hold("title_mismatch")
        m=re.search(r"(?is)(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*{1,2})?abstract(?:\*{1,2})?\s*[:：]?\s*(?:\n\s*)?(.{100,}?)",text)
        if m:
            # Start at heading boundary, stop at known metadata/section heading.
            tail=text[m.start():];tail=re.sub(r"(?is)^\s*(?:#{1,6}\s*)?(?:\*{1,2})?abstract(?:\*{1,2})?\s*[:：]?\s*","",tail,count=1)
            abstract=re.split(r"(?im)\n\s*(?:#{1,6}\s+|(?:comments|subjects|submission history|cite as|doi)\s*:)",tail,maxsplit=1)[0];method="markdown_heading"
    if not abstract or len(words(abstract))<100:raise Hold("abstract_boundary")
    excerpt=" ".join(words(abstract).split()[:20])
    if len(excerpt.split())<8 or len(excerpt)>350:raise Hold("excerpt_bound")
    return {"source":target_url(ident),"title":title,"abstract_excerpt":excerpt,"excerpt_words":len(excerpt.split()),"abstract_sha256":hashlib.sha256(words(abstract).encode()).hexdigest(),"method":method,"evidence_class":"EXTERNAL_UNVERIFIED","training_admitted":False}
def evidence(text,ident,title,mode):
    # Durable capture before parsing: only short source excerpt after parsing,
    # hash and structural metadata before it. Full copyrighted source is not republished.
    return {"schema":"janus.key.r29.capture.v1","target":ident,"source":target_url(ident),"title":title,"mode":mode,"response_sha256":hashlib.sha256(text.encode()).hexdigest(),"characters":len(text),"abstract_marker_present":bool(re.search("abstract",text,re.I)),"raw_persisted":False,"training_admitted":False}
def candidates(spine):
    if spine.get("status")!="READY":raise Hold("spine_not_ready")
    b=spine["research_spine"]["beetle"]
    if b.get("status")!="TRIAGED_TO_RESEARCH_CONTEXT_NOT_VERIFIED":raise Hold("beetle_not_ready")
    rows=b["research_routes"];papers=[p for q in spine["research_spine"]["arxiv"]["queries"] for p in q.get("papers",[])]
    out=[]
    for ident in TARGETS:
        r=[x for x in rows if x.get("source_url")==target_url(ident)]
        if len(r)!=1 or not isinstance(r[0].get("title"),str):continue
        if any(re.search(r"/"+re.escape(ident.split("v")[0])+r"(?:v\d+)?$",str(p.get("id",""))) and len(str(p.get("summary","")))>100 for p in papers):continue
        out.append((ident,r[0]["title"]))
    return out
def execute():
    rid=os.environ["GITHUB_RUN_ID"];ref=os.environ["GITHUB_REF"]
    assert rid.isdecimal() and os.environ["GITHUB_REPOSITORY"]==REPO and ref in ("refs/heads/main","refs/heads/feature/key-r29-resource-autonomy") and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    g=os.environ["KEY_HISTORY_WRITE_TOKEN"];f=os.environ.get("JANUS_GOLEM_FIRECRAWL_TOKEN","")
    now=utc();day=now.strftime("%Y-%m-%d");month=day[:7]
    report={"schema":"janus.key.r29.cycle.v1","run_id":rid,"utc":now.isoformat(),"source_commit":os.environ.get("GITHUB_SHA"),"status":"NO_PENDING_TASK","route":None,"provider_calls":0,"paid_fallback":False,"provider_hard_cap_verified":False,"training_admitted":False,"gs_delta":None}
    try:
        raw=Path("janus_model/state/JANUS_RESEARCH_SPINE.json").read_bytes();report["spine_sha256"]=hashlib.sha256(raw).hexdigest()
        for ident,title in candidates(json.loads(raw)):
            op="r29/outcomes/"+ident+".json";ep="r29/evidence/"+ident+".json"
            old,_=read_git(op,g);cap,_=read_git(ep,g);claim,_=read_git("r29/claims/"+ident+".json",g)
            if old is not None or cap is not None or claim is not None:continue # no retry after uncertain capture
            report["target"]=ident
            try:
                txt=transport(target_url(ident));mode="html";report["route"]="DIRECT_ARXIV"
            except Hold as direct_error:
                report["direct_error"]=str(direct_error)
                if ident in FAILED_PREVIOUS:continue
                # Fresh free plan headroom, owner authorization, finite CAS budget.
                before=meter(transport(METER,"GET",f))
                path="rowan/r29-"+month+".json";old,blob=read_git(path,g)
                n=transition(old,month,day,ident,before)
                report["reservation"]=write_git(path,n,g,blob);report["before"]=before
                # Lifetime claim forbids repeating an uncertain POST across monthly rollover.
                report["claim_commit"]=write_git("r29/claims/"+ident+".json",{"schema":"janus.key.r29.claim.v1","target":ident,"run_id":rid,"reservation":report["reservation"],"no_retry":True},g)
                report["route"]="RETINA_FIRECRAWL";report["provider_calls"]=1
                try:
                    r=transport(SCRAPE,"POST",f,{"url":target_url(ident),"formats":["markdown"],"onlyMainContent":True,"timeout":30000})
                    a=r.get("data",{});m=a.get("metadata",{})
                    if r.get("success") is not True or m.get("statusCode")!=200 or m.get("sourceURL",m.get("url")) not in (target_url(ident),target_url(ident).split("v")[0]):raise Hold("source_identity")
                    txt=a.get("markdown");mode="markdown"
                    if not isinstance(txt,str):raise Hold("body_schema")
                    report["capture_commit"]=write_git(ep,evidence(txt,ident,title,mode),g)
                finally:
                    report["after"]=meter(transport(METER,"GET",f))
                    if before-report["after"]!=1:raise Hold("meter_reconciliation")
            if report["route"]=="DIRECT_ARXIV":report["capture_commit"]=write_git(ep,evidence(txt,ident,title,mode),g)
            try:
                result=parse_text(txt,ident,title,mode);status="KNOWLEDGE_CANDIDATE"
            except Hold as e:
                result={"reason":str(e)};status="PARSE_HOLD"
            outcome={"schema":"janus.key.r29.outcome.v1","target":ident,"route":report["route"],"status":status,"result":result,"capture_commit":report["capture_commit"],"training_admitted":False,"independent_snap":False}
            report["outcome_commit"]=write_git(op,outcome,g);report["status"]=status;report["result"]=result
            break
    except Hold as e:report["status"]="HOLD";report["reason"]=str(e)
    report["receipt_sha256"]=sha(report)
    Path("key-r29-cycle.json").write_text(json.dumps(report,indent=2)+"\n")
    c=write_git("r29/cycles/"+rid+".json",report,g)
    print("KEY_R29_CYCLE "+json.dumps({"receipt":report,"commit":c}))
class Tests(unittest.TestCase):
    def test_month(self):
        d=transition(None,"2026-12","2026-12-05",TARGETS[1],998)
        with self.assertRaises(Hold):transition(d,"2026-12","2026-12-05",TARGETS[2],997)
        with self.assertRaises(Hold):transition(d,"2026-12","2026-12-06",TARGETS[1],997)
    def test_recovery_no_charge(self):
        with self.assertRaises(Hold):transition(None,"2026-12","2026-12-05",TARGETS[0],998)
    def test_headroom(self):
        with self.assertRaises(Hold):transition(None,"2026-12","2026-12-05",TARGETS[1],99)
    def test_html(self):
        title="Example paper";abstract="This work presents a method for evaluating evidence and measuring results using a controlled empirical benchmark and independent validation."
        t='<meta name="citation_title" content="Example paper"><meta name="citation_arxiv_id" content="2611.08461"><meta name="description" content="'+abstract+'">'
        self.assertEqual(parse_text(t,TARGETS[1],title,"html")["method"],"meta_description")
    def test_markdown(self):
        t="# Example paper\n**Abstract:** This work presents a method for evaluating evidence and measuring results using a controlled empirical benchmark and independent validation.\n## Subjects\nTest"
        self.assertEqual(parse_text(t,TARGETS[1],"Example paper","markdown")["method"],"markdown_heading")
    def test_wrong_identity(self):
        with self.assertRaises(Hold):parse_text("x"*200,TARGETS[1],"Example","html")
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:execute()

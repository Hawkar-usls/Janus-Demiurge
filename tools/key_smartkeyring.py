"""KEY SmartKeyring restoration: typed credentials, compatible routing and
the existing Cinema free-billing/reservation transport behind one dispatcher.
No embedded legacy secrets, no arbitrary provider URLs, no paid fallback.
Other provider types are inventory-only until separately attested.
"""
import os,re,heapq
from dataclasses import dataclass,field
from tools.key_cat_log_daily import Hold,sha,write_once
# Historical SmartKeyring / ModelNavigator: rotation, penalties, fast/smart
# selection. Prefix inference is a hint, not credential validation.
PREFIXES=(("sk-or-v1-","openrouter"),("sk-proj-","openai"),("AIza","gemini"),("gsk_","groq"),("xai-","grok"),("nvapi-","nvidia"),("hf_","huggingface"),("tvly-","tavily"),("fc-","firecrawl"),("sk-","AMBIGUOUS"))
PROVIDERS={
 "gemini":("reasoning","vision","embedding"),"openai":("reasoning","vision","embedding","speech"),
 "groq":("reasoning","speech"),"grok":("reasoning","vision"),"cohere":("embedding","rerank","reasoning"),
 "mistral":("reasoning","embedding"),"openrouter":("reasoning","code"),"nvidia":("reasoning","code","vision","embedding"),
 "cloudflare":("reasoning","embedding","speech"),"sambanova":("reasoning",),"vercel":("reasoning",),
 "inference":("reasoning",),"modal":("training","evaluation"),"tavily":("web_search",),"firecrawl":("web_extract",),
 "exa":("web_search",),"agentik":("tool_execution",),"huggingface":("model_storage",),"internet_archive":("public_archive",),
 "oxarchive":("market_timeseries",),"github":("code_execution",),"ai_horde":("reasoning",),
 "steam":("public_statistics",),"arxiv":("scientific_search",),"anthropic":("reasoning",),"deepseek":("reasoning",)}
def identify(raw):
    if not isinstance(raw,str) or not raw or len(raw)>4096 or any(c.isspace() for c in raw):raise Hold("KEY_FORMAT")
    if raw.startswith("sk-ant-"):return "anthropic"
    for prefix,provider in PREFIXES:
        if raw.startswith(prefix):return provider
    return "UNKNOWN" # lengths alone never decide opaque tokens
@dataclass(order=True)
class Entry:
    penalty:int
    last:int
    provider:str
    alias:str
    secret:str=field(compare=False,repr=False)
class SmartKeyring:
    def __init__(self,entries=()):
        self.heap=[];self.counter=0;self.reload(entries)
    def reload(self,entries):
        seen=set();heap=[]
        for alias,provider,secret in entries:
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,79}",alias) or alias in seen or provider not in PROVIDERS:raise Hold("KEY_DECLARATION")
            guess=identify(secret)
            if guess not in ("UNKNOWN","AMBIGUOUS",provider):raise Hold("KEY_PROVIDER_MISMATCH")
            seen.add(alias);heap.append(Entry(0,0,provider,alias,secret))
        self.heap=heap;heapq.heapify(self.heap)
    def get_best_key(self,provider):
        candidates=[x for x in self.heap if x.provider==provider and x.penalty<3]
        if not candidates:raise Hold("KEY_UNAVAILABLE")
        e=min(candidates);self.counter+=1;e.last=self.counter;heapq.heapify(self.heap);return e
    def report_status(self,alias,success):
        if type(success) is not bool:raise Hold("KEY_STATUS")
        for e in self.heap:
            if e.alias==alias:e.penalty=max(0,e.penalty-1) if success else min(3,e.penalty+1)
        heapq.heapify(self.heap)
    def bury(self,alias):
        for e in self.heap:
            if e.alias==alias:e.penalty=3
        heapq.heapify(self.heap)
    def inventory(self):
        return [{"alias":x.alias,"provider":x.provider,"penalty":x.penalty,"ready_for_classification":True,"live_authority":False} for x in sorted(self.heap)]
class ModelNavigator:
    def plan(self,capability):
        return [{"provider":p,"status":"EXISTING_CINEMA_ROUTE_ONLY" if p=="gemini" and capability=="reasoning" else "HOLD_PROVIDER_ATTESTATION","execution_authority":False} for p,c in PROVIDERS.items() if capability in c]
def dispatch_cinema(*,rec,row,sentences,slot,token,key,oauth,billing,generate,reserve=write_once):
    # Existing reviewed KEY transport only; all other request types fail closed.
    rid=os.environ.get("GITHUB_RUN_ID","");day=rec.get("utc_day","")
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal() or rec.get("run_id")!=rid:raise Hold("KEY_RUNTIME_SCOPE")
    if rec.get("paid_budget")!=0 or rec.get("provider_calls")!=0 or rec.get("film_id")!=row.get("id") or type(row.get("id")) is not int or not 1<=row["id"]<=1202:raise Hold("KEY_TASK_SCOPE")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}",day) or not re.fullmatch("cinema-gemini-day-"+re.escape(day)+r"-(?:[1-9]|1[0-2])",slot):raise Hold("KEY_ROWAN_SLOT")
    if not isinstance(sentences,list) or not sentences or len(sentences)>64 or len(str(sentences))>50000:raise Hold("KEY_PUBLIC_CONTEXT_BOUND")
    ring=SmartKeyring([("GEMINI_API_KEY","gemini",key)])
    entry=ring.get_best_key("gemini")
    rec["free_gate"]=billing(entry.secret,oauth)
    if rec["free_gate"].get("billing_enabled") is not False or rec["free_gate"].get("account_linked") is not False:raise Hold("KEY_FREE_PROOF")
    req={"schema":"janus.key.external_request.v1","organ":"CINEMA","operation":"public_source_study","provider":"gemini","run_id":rid,"film_id":row["id"],"payload_sha256":sha(sentences),"paid_budget":0,"max_calls":1}
    rec["key_request_sha256"]=sha(req)
    # Reuse existing daily slot namespace and per-film immutable reservations.
    rec["daily_reservation"]=reserve("reservations",slot,{"schema":"janus.rowan.cinema.daily.v1","utc_day":day,"film_id":row["id"],"run_id":rid,"max_calls":1,"paid_budget":0},token)
    rec["reservation"]=reserve("reservations","cinema-gemini-e1-"+str(row["id"]),{"schema":"janus.rowan.reservation.v1","provider":"gemini","film_id":row["id"],"run_id":rid,"max_calls":1,"paid_budget":0,"no_retry":True,"free_gate":rec["free_gate"],"key_request_sha256":rec["key_request_sha256"]},token)
    if not all(isinstance(rec[k],str) and re.fullmatch(r"[a-f0-9]{40}",rec[k]) for k in ("daily_reservation","reservation")):raise Hold("KEY_RESERVATION_RECEIPT")
    rec["key_broker"]="SMARTKEYRING_R1"
    rec["provider_calls"]=1
    # No retries or credential hopping after a possibly consumed request.
    try:
        result=generate(entry.secret,row,sentences)
        ring.report_status(entry.alias,True);return result
    except Exception:
        ring.bury(entry.alias);raise

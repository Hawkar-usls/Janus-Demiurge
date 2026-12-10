"""KEY SmartKeyring restoration: typed credentials, compatible routing and
compatible routing for the existing central KEY egress broker.
No embedded legacy secrets, no arbitrary provider URLs, no paid fallback.
Other provider types are inventory-only until separately attested.
"""
import re,heapq
from dataclasses import dataclass,field
from tools.key_cat_log_daily import Hold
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
 "oxarchive":("market_timeseries",),"github":("code_execution",),"github_copilot":("code",),"ai_horde":("reasoning",),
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
            # GitHub workflow credentials are scoped at runtime; never infer Copilot entitlement from a token.
            if provider=="github_copilot" and (alias!="GITHUB_TOKEN" or not isinstance(secret,str) or not secret.startswith("ghs_")):raise Hold("KEY_COPILOT_WORKFLOW_TOKEN_ONLY")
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
        return [{"provider":p,"status":"EXISTING_CINEMA_ROUTE_ONLY" if p=="gemini" and capability=="reasoning" else "HOLD_COPILOT_BILLING_ROWAN" if p=="github_copilot" else "HOLD_PROVIDER_ATTESTATION","execution_authority":False} for p,c in PROVIDERS.items() if capability in c]

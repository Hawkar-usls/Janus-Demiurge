"""R3.5 universal KEY request planning, no secret or provider transport.
ARMOR-style default deny, ANARCHY inventory reconciliation and BEACON seal.
Not an operating-system egress firewall or authenticated caller identity.
"""
import json,re,hashlib
from pathlib import Path
from tools.beacon_external_receiver import seal,check
from tools.key_smartkeyring import ModelNavigator
POLICY=Path(__file__).resolve().parents[1]/"protocol/KEY_RESOURCE_IMMUNITY_R35.json"
def policy():return json.loads(POLICY.read_text())
def reconcile(members=None,p=None):
    p=policy() if p is None else p
    known=set(p["members"])|set(p["historical_ids"])
    current=set("member:"+k for k in members) if members is not None else set(p["members"])
    rows={i:{"classification":"CANONICAL_MEMBER" if i in p["members"] and i in current else "HISTORICAL_OR_NEW_UNRESOLVED",
             "request_access":True,"execution_authority":False,"state":"HOLD"} for i in sorted(known|current)}
    return {"inventory_count":len(rows),"canonical_current_count":len(current),"new":sorted(current-known),"missing":sorted(set(p["members"])-current),"rows":rows,"coverage_complete":False}
def request_plan(component,capability,task_id,*,p=None):
    p=policy() if p is None else p
    if not isinstance(component,str) or len(component)>160 or not re.fullmatch(r"[A-Za-z0-9_:/.-]+",component):raise ValueError("KEY_COMPONENT")
    if capability not in p["capabilities"] or not isinstance(task_id,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",task_id):raise ValueError("KEY_REQUEST")
    known=component in p["members"] or component in p["historical_ids"]
    # No payload, credentials, arbitrary URL or authorization accepted.
    return seal({"schema":"janus.key.resource_request.r35","component":component,"task_id":task_id,"capability":capability,"catalog_member":known,
        "status":"PLAN_ONLY" if known else "HOLD_UNKNOWN_COMPONENT","routes":ModelNavigator().plan(capability),
        "central_repository":p["route"],"paid_budget":0,"execution_authority":False,"caller_authenticated":False,"authority_delta":0})
def birth(component,agent_id):
    if not isinstance(agent_id,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",agent_id):raise ValueError("KEY_AGENT_ID")
    q=request_plan(component,"reasoning","agent-"+agent_id)
    return seal({"schema":"janus.key.agent_resource_contract.r35","agent_id":agent_id,"request_plan_sha256":q["sha256"],"parent":component,
       "provider_credentials_inherited":False,"direct_provider_egress":False,"key_request_access":True,"execution_authority":False,"paid_budget":0,"status":"HOLD_PENDING_CENTRAL_ADMISSION"})
def scan_text(path,source):
    # Conservative static indicators, not proof of egress; no raw matches.
    if not isinstance(source,str) or len(source)>500000:return {"path":path,"status":"UNKNOWN_SOURCE_BOUND","indicators":[]}
    checks={"PROVIDER_ENDPOINT":r"generativelanguage\.googleapis\.com|api\.openai\.com|openrouter\.ai/api|api\.groq\.com|integrate\.api\.nvidia\.com|aihorde\.net/api|api\.anthropic\.com|api\.x\.ai",
            "PROVIDER_SDK":r"\b(?:from|import)\s+(?:openai|anthropic|groq|google\.generativeai|google\.genai)\b",
            "LEGACY_BYPASS_FLAG":r"JANUS_LEGACY_AI_DIRECT_EGRESS",
            "SECRET_ENV_REFERENCE":r"(?:GEMINI|OPENAI|OPENROUTER|GROQ|NVIDIA|ANTHROPIC|CLOUDFLARE)_(?:API_KEY|TOKEN)"}
    hits=[k for k,v in checks.items() if re.search(v,source,re.I)]
    return {"path":path,"status":"REVIEW_REQUIRED" if hits else "NO_STATIC_INDICATOR_IN_SCANNED_TEXT","indicators":hits}
def observation(members,manifest_sha):
    return seal({"schema":"janus.key.resource_immunity.observation.r35","manifest_sha":manifest_sha,"inventory":reconcile(members),
      "direct_egress_policy":"DENY_UNLESS_CENTRAL_KEY_ADMISSION","coverage_complete":False,"os_enforced":False,
      "external_calls":0,"paid_budget":0,"authority_delta":0})

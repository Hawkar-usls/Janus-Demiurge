"""JANUS external MCP identity: unauthenticated discovery only; no token, no billing."""
import json, urllib.request, urllib.error, urllib.parse, re, hashlib
from datetime import datetime, timezone
from pathlib import Path
SERVER="https://mcp.0xarchive.io/mcp"
SCOPE="mcp:market.read"
CAP=262144
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
opener=urllib.request.build_opener(NoRedirect())
def trusted(url):
    p=urllib.parse.urlsplit(url)
    return p.scheme=="https" and p.hostname and (p.hostname=="0xarchive.io" or p.hostname.endswith(".0xarchive.io")) and not p.username and not p.password and p.port in (None,443) and not p.fragment
def request(url, body=None):
    if not trusted(url): raise ValueError("untrusted origin")
    headers={"Accept":"application/json, text/event-stream","User-Agent":"JANUS-Research-MCP/1.0"}
    if body is not None: headers["Content-Type"]="application/json"
    req=urllib.request.Request(url,headers=headers,data=None if body is None else json.dumps(body).encode())
    try: response=opener.open(req,timeout=15)
    except urllib.error.HTTPError as e: response=e
    with response as r:
        raw=r.read(CAP+1)
        if len(raw)>CAP: raise ValueError("response cap")
        try: data=json.loads(raw)
        except (ValueError,UnicodeError): data={}
        return r.status,r.headers,data,hashlib.sha256(raw).hexdigest()
def metadata_urls(issuer):
    p=urllib.parse.urlsplit(issuer)
    origin=f"{p.scheme}://{p.netloc}"
    path=p.path.rstrip("/")
    return [origin+"/.well-known/oauth-authorization-server"+path,origin+"/.well-known/openid-configuration"+path,issuer.rstrip("/")+"/.well-known/openid-configuration"]
def main():
    report={"schema":"janus.key.external_agent_discovery.v1","timestamp_utc":datetime.now(timezone.utc).isoformat(),"client_name":"JANUS","endpoint":SERVER,"scope_requested":SCOPE,"mode":"unauthenticated_discovery_only","status":"HOLD","authenticated":False,"credits_used":0,"billing_operations":0,"trading_operations":0,"checks":[]}
    def check(url,body=None):
        try:
            status,headers,data,digest=request(url,body)
            report["checks"].append({"url":url,"http_status":status,"body_sha256":digest})
            return status,headers,data
        except Exception as e:
            report["checks"].append({"url":url,"error_type":type(e).__name__})
            return 0,{},{}
    try:
        status,headers,_=check(SERVER,{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"JANUS","version":"1.0.0"}}})
        challenge=headers.get("WWW-Authenticate","")
        report["initialize_status"]=status
        report["bearer_challenge"]=challenge.lower().startswith("bearer")
        match=re.search(r'resource_metadata="([^"]+)"',challenge,re.I)
        candidates=([match.group(1)] if match and trusted(match.group(1)) else [])+["https://mcp.0xarchive.io/.well-known/oauth-protected-resource/mcp","https://mcp.0xarchive.io/.well-known/oauth-protected-resource"]
        resource={}
        for url in dict.fromkeys(candidates):
            st,_,data=check(url)
            if st==200 and isinstance(data,dict) and data.get("resource")==SERVER and isinstance(data.get("authorization_servers"),list):
                resource=data;break
        if not resource: report["status"]="RESOURCE_METADATA_UNVERIFIED";return
        report["resource_verified"]=True
        report["resource_scope_advertised"]=SCOPE in resource.get("scopes_supported",[])
        auth={}
        for issuer in resource["authorization_servers"]:
            if not isinstance(issuer,str) or not trusted(issuer): continue
            for url in dict.fromkeys(metadata_urls(issuer)):
                st,_,data=check(url)
                if st==200 and isinstance(data,dict) and data.get("issuer")==issuer and trusted(data.get("authorization_endpoint","")) and trusted(data.get("token_endpoint","")):
                    auth=data;break
            if auth: break
        if not auth: report["status"]="AUTH_METADATA_UNVERIFIED";return
        report["issuer"]=auth["issuer"]
        for k in ("authorization_endpoint","token_endpoint","registration_endpoint","device_authorization_endpoint"):
            v=auth.get(k)
            if isinstance(v,str) and trusted(v): report[k]=v
        report["pkce_s256"]="S256" in auth.get("code_challenge_methods_supported",[])
        report["authorization_code"]="authorization_code" in auth.get("grant_types_supported",["authorization_code"])
        report["device_grant"]="urn:ietf:params:oauth:grant-type:device_code" in auth.get("grant_types_supported",[]) and "device_authorization_endpoint" in report
        report["dynamic_registration"]="registration_endpoint" in report
        report["client_metadata_document"]=auth.get("client_id_metadata_document_supported") is True
        report["market_scope_advertised"]=report["resource_scope_advertised"] or SCOPE in auth.get("scopes_supported",[])
        report["status"]="DISCOVERY_PASS_CONSENT_PENDING" if report["pkce_s256"] and report["authorization_code"] and report["market_scope_advertised"] else "OAUTH_CONTRACT_HOLD"
    finally:
        Path("janus-external-agent-discovery.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__": main()

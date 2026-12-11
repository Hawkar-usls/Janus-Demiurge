"""Register one public PKCE client, no account authentication or paid operations."""
import json,urllib.request,urllib.error
from pathlib import Path
from key_0xarchive_mcp_discovery import request
REG="https://auth.0xarchive.io/oauth/register"
REDIRECT="https://janus-0xarchive-oauth.vercel.app/callback"
def main():
    payload={"client_name":"JANUS","redirect_uris":[REDIRECT],"grant_types":["authorization_code"],"response_types":["code"],"token_endpoint_auth_method":"none","scope":"mcp:market.read"}
    status,_,data,sha=request(REG,payload)
    report={"schema":"janus.key.oauth.registration.v1","http_status":status,"response_sha256":sha,"status":"HOLD","redirect_uri":REDIRECT,"scope":"mcp:market.read"}
    if status in (200,201) and isinstance(data,dict) and isinstance(data.get("client_id"),str) and 0<len(data["client_id"])<=256 and data.get("token_endpoint_auth_method")=="none" and REDIRECT in data.get("redirect_uris",[]) and not data.get("client_secret"):
        report["client_id"]=data["client_id"];report["status"]="PUBLIC_CLIENT_REGISTERED_CONSENT_PENDING"
    Path("janus-oauth-registration.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()

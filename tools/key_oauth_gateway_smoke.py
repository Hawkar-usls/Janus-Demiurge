"""Public gateway smoke: never follow authorization redirect or log cookies/state."""
import json,urllib.request,urllib.error,urllib.parse
from pathlib import Path
ORIGIN="https://janus-0xarchive-oauth.vercel.app"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect())
def get(path):
    try:r=opener.open(ORIGIN+path,timeout=15)
    except urllib.error.HTTPError as e:r=e
    with r:return r.status,r.headers,r.read(65536)
def main():
    a,_,body=get("/")
    b,h,_=get("/api/start")
    loc=urllib.parse.urlsplit(h.get("Location",""));q=urllib.parse.parse_qs(loc.query)
    cookie=h.get("Set-Cookie","")
    c,_,_=get("/callback?code=invalid")
    checks={"root":a==200 and b"JANUS" in body,"oauth_redirect":b==303 and loc.scheme=="https" and loc.netloc=="auth.0xarchive.io" and loc.path=="/oauth/authorize","scope":q.get("scope")==["mcp:market.read"],"pkce":q.get("code_challenge_method")==["S256"] and len(q.get("code_challenge",[""])[0])==43,"callback_uri":q.get("redirect_uri")==[ORIGIN+"/callback"],"cookie_flags":all(x in cookie for x in ["__Host-janus_pkce=","Secure","HttpOnly","SameSite=Lax","Max-Age=600"]),"missing_state_rejected":c==400}
    report={"schema":"janus.key.oauth.gateway.smoke.v1","origin":ORIGIN,"statuses":[a,b,c],"checks":checks,"pass":all(checks.values()),"authenticated":False,"provider_calls":0,"credentials_recorded":False}
    Path("janus-oauth-smoke.json").write_text(json.dumps(report,indent=2)+"\n")
    assert report["pass"]
if __name__=="__main__":main()

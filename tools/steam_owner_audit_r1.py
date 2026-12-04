import os,json,datetime,time,urllib.request,urllib.parse,urllib.error,re
from pathlib import Path
from cryptography.hazmat.primitives import serialization,hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import base64
KEY=os.environ["STEAM_KEY"]
PUBLIC=b"""-----BEGIN PUBLIC KEY-----
MIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEAqir5j4DCWeeM6TAMsvO7
bXbuNObKBNA4eu2T1poxhSbaq6H7AFapZkQ5Jid/ZsOVXiAur9CD3zUWyrcRu++K
CkF9w7yWDHPyZ8L9at433v7i9UIvP54nmQlGmkYn6ihj+cKClmQ0VjptQHo7FPDp
Ebrt5qcI59BCdmCE9AKUO+9QKKcXo4Fi/zMhn3N/EZkCZ3joJ3QZX8Ty3TWnqJOZ
V50jH9mocqP35Nl97VILp9ZceHGMsiAf9WsfJYw9Yj2RNBbXgfjRmJymUNP/QP9B
PiO2jmSJYK07xjPpIDiJ6LQkeubQNdIDQjvLdkPTcJ2FTTHNQe6nuEsdcDta4+nD
s4mZXStQfetkSEM0/Rc5z5EvyRbl3FlMtd7CjqHqXcOjKEMj+vgU/UnlPziuVSUR
lmLEq6PwxgSVFeGpJ6qIIMqvT3LeTP+EWUXmQYZZnPEQzO1gBZzlLaReEmBDDWXa
bqIxJ6Q3+aYIAYwev1SL3T7loRNPmOOa1Knj7m7fBkWJAgMBAAE=
-----END PUBLIC KEY-----
"""
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
opener=urllib.request.build_opener(NoRedirect())
calls=0; stop=False
def get(path,**params):
    global calls,stop
    if stop:return {"status":"HOLD_RATE_LIMIT"}
    calls+=1
    try:
        req=urllib.request.Request("https://api.steampowered.com/"+path+"?"+urllib.parse.urlencode({"key":KEY,**params}),headers={"Accept":"application/json"})
        with opener.open(req,timeout=12) as r:
            raw=r.read(8000001)
            if len(raw)>8000000:raise ValueError()
            d=json.loads(raw)
        return {"status":"HTTP_PASS","data":d}
    except urllib.error.HTTPError as e:
        if e.code==429:stop=True
        return {"status":"HTTP_HOLD","http":e.code}
    except Exception as e:return {"status":"HOLD","error_type":type(e).__name__}
def data(x):return x.get("data",{})
def main():
    # Owner URL had a trailing @; canonical public Steam profile verified at /id/hawkarlol/.
    audit={"schema":"janus.steam.owner_audit.v1","observed_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"scope":"owner-requested read-only profile, library and gameplay records","limitations":["Steam API is not a complete lifetime session or purchase history","game visibility and endpoint coverage may restrict data","continuation: per-game queries for sorted played titles positions 301 through 700; overlap and gaps checked after decryption","no friend identities, payment information, inventory or account changes"]}
    resolve=get("ISteamUser/ResolveVanityURL/v1/",vanityurl="hawkarlol",url_type=1)
    audit["resolve_status"]=resolve.get("status")
    rr=data(resolve).get("response",{})
    sid=rr.get("steamid")
    if rr.get("success")!=1 or not isinstance(sid,str) or not re.fullmatch(r"\d{17}",sid):
        audit["status"]="PROFILE_RESOLUTION_HOLD"
        return audit
    audit["steamid"]=sid
    p=get("ISteamUser/GetPlayerSummaries/v2/",steamids=sid)
    rows=data(p).get("response",{}).get("players",[])
    audit["profile"]={"status":p["status"],"data":{k:v for k,v in rows[0].items() if k in {"steamid","personaname","profileurl","communityvisibilitystate","profilestate","timecreated"}} if rows and rows[0].get("steamid")==sid else None}
    audit["library"]=get("IPlayerService/GetOwnedGames/v1/",steamid=sid,include_appinfo=1,include_played_free_games=1,include_free_sub=1)
    audit["recent"]=get("IPlayerService/GetRecentlyPlayedGames/v1/",steamid=sid)
    audit["level"]=get("IPlayerService/GetSteamLevel/v1/",steamid=sid)
    audit["badges"]=get("IPlayerService/GetBadges/v1/",steamid=sid)
    audit["bans"]=get("ISteamUser/GetPlayerBans/v1/",steamids=sid)
    lib=data(audit["library"]).get("response",{})
    games=lib.get("games",[])
    if not isinstance(games,list):games=[]
    played=sorted([g for g in games if type(g.get("appid")) is int and g.get("playtime_forever",0)>0],key=lambda g:-g["playtime_forever"])
    audit["per_game"]=[]
    start=time.monotonic()
    for g in played[300:700]:
        if stop or time.monotonic()-start>540:break
        app=g["appid"]
        ach=get("ISteamUserStats/GetPlayerAchievements/v1/",steamid=sid,appid=app)
        time.sleep(.15)
        stats=get("ISteamUserStats/GetUserStatsForGame/v2/",steamid=sid,appid=app)
        audit["per_game"].append({"appid":app,"achievements":ach,"stats":stats})
        time.sleep(.15)
    audit["coverage"]={"library_games_returned":len(games),"played_games_returned":len(played),"per_game_attempted":len(audit["per_game"]),"all_played_attempted":len(audit["per_game"])==len(played),"library_visible":"games" in lib}
    audit["status"]="OBSERVED"
    return audit
try:
    audit=main();audit["api_requests"]=calls
    raw=json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False).encode()
    secret=os.urandom(32);nonce=os.urandom(12)
    pub=serialization.load_pem_public_key(PUBLIC)
    wrapped=pub.encrypt(secret,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    encrypted=AESGCM(secret).encrypt(nonce,raw,b"JANUS_STEAM_OWNER_AUDIT_R1")
    envelope={"schema":"janus.encrypted.audit.v1","wrapped_key":base64.b64encode(wrapped).decode(),"nonce":base64.b64encode(nonce).decode(),"ciphertext":base64.b64encode(encrypted).decode()}
    Path("steam-owner-audit.encrypted.json").write_text(json.dumps(envelope))
    print("STEAM_OWNER_AUDIT "+json.dumps({"status":audit["status"],"encrypted":True,"plaintext_logged":False,"account_mutations":0}),flush=True)
except Exception as e:
    print("STEAM_OWNER_AUDIT "+json.dumps({"status":"HOLD","error_type":type(e).__name__}),flush=True)
    raise SystemExit(1)

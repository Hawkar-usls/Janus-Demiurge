"""One bounded AION 2 aggregate comparison, no account lookup."""
import datetime as dt,json,urllib.request,urllib.error,hashlib,statistics as st
from pathlib import Path
from tools.steam_observatory_r21 import UTC,NoRedirect,BASE
from tools.steam_observatory_r23_archive import parse
from tools.steam_observatory_r24 import examine
APP=3393110
def get(url):
    req=urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"JANUS-AION2-research/1.0"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=25) as r:
        raw=r.read(4000001)
    if len(raw)>4000000:raise ValueError("size")
    return raw
def event(series,iso):
    t=dt.datetime.fromisoformat(iso)
    h=dt.timedelta(hours=1)
    pairs=[(series.get(t+(i-24)*h),series.get(t+i*h)) for i in range(1,24)]
    pairs=[(a,b) for a,b in pairs if a is not None and b is not None and a>0]
    if len(pairs)<18:return {"status":"HOLD_MATCHED_HOURS","pairs":len(pairs)}
    return {"status":"DESCRIPTIVE_ONLY","pairs":len(pairs),"median_relative_change":round(st.median((b-a)/a for a,b in pairs),5)}
def run():
    out={"appid":APP,"observed_at":dt.datetime.now(UTC).isoformat(),"attribution":"UNDETERMINED","cross_game_transfer_validated":False}
    try:
        d=json.loads(get(BASE+"ISteamUserStats/GetNumberOfCurrentPlayers/v1/?appid="+str(APP)))["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise ValueError("CCU schema")
        out["live"]={"status":"PASS","players":d["player_count"],"observed_at":dt.datetime.now(UTC).isoformat()}
    except Exception as e:out["live"]={"status":"HOLD","error_type":type(e).__name__}
    try:
        raw=get("https://steamcharts.com/app/3393110/chart-data.json")
        s=parse(raw,dt.datetime.now(UTC))
        result=examine(s,APP)
        result.pop("candidate_hours",None)
        out["archive"]={"status":"DESCRIPTIVE_ONLY" if s else "HOLD_NO_QUALIFIED_HOURS","points":len(s),"sha256":hashlib.sha256(raw).hexdigest(),"analysis":result}
        p=json.loads((Path(__file__).resolve().parents[1]/"protocol/STEAM_R27_AION2_TRANSFER.json").read_text())
        out["events"]=[{"date":x["date"],"reported_accounts":x["reported_accounts"],"windows":[{"time":t,**event(s,t)} for t in x["time_utc_candidates"]]} for x in p["sanctions"]]
    except urllib.error.HTTPError as e:out["archive"]={"status":"HTTP_HOLD","http":e.code}
    except Exception as e:out["archive"]={"status":"HOLD","error_type":type(e).__name__}
    return out
if __name__=="__main__":print("AION2_R27 "+json.dumps(run(),sort_keys=True),flush=True)

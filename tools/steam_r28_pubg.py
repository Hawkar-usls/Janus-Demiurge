"""PUBG public aggregate exam, no account or match participant retrieval."""
import datetime as dt,json,hashlib,statistics as st
from tools.steam_r27_aion2 import get
from tools.steam_observatory_r21 import UTC,BASE
from tools.steam_observatory_r23_archive import parse
from tools.steam_observatory_r24 import examine
APP=578080
def run():
    now=dt.datetime.now(UTC)
    out={"appid":APP,"observed_at":now.isoformat(),"attribution":"UNDETERMINED","pubg_telemetry":"HOLD_NO_AUTHORIZED_SAMPLE","account_queries":0}
    try:
        d=json.loads(get(BASE+"ISteamUserStats/GetNumberOfCurrentPlayers/v1/?appid="+str(APP)))["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise ValueError("CCU")
        out["live"]={"status":"PASS","players":d["player_count"]}
    except Exception as e:out["live"]={"status":"HOLD","error_type":type(e).__name__}
    try:
        raw=get("https://steamcharts.com/app/578080/chart-data.json")
        s=parse(raw,now);result=examine(s,APP);result.pop("candidate_hours",None)
        weeks=[]
        for date in ("2026-11-09","2026-11-16","2026-11-23"):
            start=dt.datetime.fromisoformat(date).replace(tzinfo=UTC)
            end=start+dt.timedelta(days=7)
            v=[n for t,n in s.items() if start<=t<end]
            weeks.append({"start":date,"observations":len(v),"expected_hours":168,"mean":round(st.mean(v),2) if v else None,"peak":max(v) if v else None,"sanction_effect_identified":False})
        out["archive"]={"status":"DESCRIPTIVE_ONLY" if s else "HOLD_EMPTY","points":len(s),"sha256":hashlib.sha256(raw).hexdigest(),"analysis":result,"weekly_enforcement_windows":weeks}
    except Exception as e:out["archive"]={"status":"HOLD","error_type":type(e).__name__}
    return out
if __name__=="__main__":print("PUBG_R28 "+json.dumps(run(),sort_keys=True),flush=True)

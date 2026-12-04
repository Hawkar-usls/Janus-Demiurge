"""R16.2 Steam CCU audit. Aggregate observations cannot identify bot share.
No account access, no keys, no writes to Steam. Three bounded public GETs.
"""
import json, math, urllib.request, urllib.error, datetime
from pathlib import Path
from tools.steam_observatory_r1 import NoRedirect,PLAYER_URL
DATA=Path(__file__).resolve().parents[1]/"protocol/STEAM_CCU_AUDIT_R162.json"

def summarize(game):
    series=game["months"]
    vals=[r[1] for r in series]
    if len(vals)<2 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in vals):raise ValueError("invalid series")
    if any(a[0]>=b[0] for a,b in zip(series,series[1:])):raise ValueError("unordered series")
    top=max(vals); i=vals.index(top)
    # No assumption that a concurrent client is a unique human.
    return {"appid":game["appid"],"mean_max_month":series[i][0],"mean_max":top,
            "last_month":series[-1][0],"last_mean":vals[-1],
            "drop_from_window_max_pct":round(100*(1-vals[-1]/top),2),
            "record_peak":game["peak"],"record_peak_date":game["peak_date"],
            "verdict":"INSUFFICIENT_EVIDENCE_CCU_MANIPULATION",
            "follow_up":"INVESTIGATE_BOT_TO_STEAM_SESSION_LINK" if game["bot_reports"] else "NO_DIRECT_BOT_EVIDENCE_IN_CORPUS",
            "bot_fraction_identified":False}

def indistinguishable(total,artificial):
    if type(total) is not int or type(artificial) is not int or not 0<=artificial<=total:raise ValueError("invalid counterexample")
    return {"observed":total,"hypothesis_a":{"human_clients":total,"artificial_clients":0},
            "hypothesis_b":{"human_clients":total-artificial,"artificial_clients":artificial},
            "aggregate_identifies_fraction":False}

def observe(app):
    if app not in (367520,1030300,2767030):raise ValueError("app not allowed")
    req=urllib.request.Request(PLAYER_URL+"?appid="+str(app),headers={"Accept":"application/json","User-Agent":"JANUS-Steam-Observatory/1.0"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=20) as r:
        raw=r.read(65537)
        if len(raw)>65536:raise ValueError("oversized")
        d=json.loads(raw)["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise ValueError("invalid response")
        return {"appid":app,"players":d["player_count"],"observed_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
if __name__=="__main__":
    d=json.loads(DATA.read_text())
    for game in d["games"]:
        print("STEAM_R162 "+json.dumps({"historical":summarize(game)},sort_keys=True),flush=True)
        print("STEAM_R162 "+json.dumps({"live":observe(game["appid"]),"credential_used":False},sort_keys=True),flush=True)
    print("STEAM_R162 "+json.dumps({"nonidentifiability_example":indistinguishable(10000,3000),"account_queries":0,"paid_operations":0}),flush=True)

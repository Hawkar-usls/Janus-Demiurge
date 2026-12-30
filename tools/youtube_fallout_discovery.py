#!/usr/bin/env python3
"""Read-only YouTube discovery; metadata is NOT model training permission."""
import hashlib,json,os,sys,urllib.parse,urllib.request
from datetime import datetime,timezone
from pathlib import Path

API="https://www.googleapis.com/youtube/v3/search"
GAMES=["Fallout 1","Fallout 2","Fallout Tactics","Fallout Brotherhood of Steel","Fallout 3","Fallout New Vegas","Fallout 4","Fallout 76","Fallout Shelter"]
QUERIES=[f"{who} {game} {kind}" for game in GAMES for who,kind in [("Мэддисон","стрим"),("Maddyson","stream")]]
def search(q,key,limit=3):
    token=None
    for _ in range(limit):
        params={"part":"snippet","type":"video","q":q,"maxResults":50,"key":key,"videoDuration":"long"}
        if token: params["pageToken"]=token
        req=urllib.request.Request(API+"?"+urllib.parse.urlencode(params),headers={"User-Agent":"JANUS-YouTube-Discovery/1.1"})
        with urllib.request.urlopen(req,timeout=30) as response:
            page=json.load(response)
        yield from page.get("items",[])
        token=page.get("nextPageToken")
        if not token: break
def main():
    key=os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("HOLD: YOUTUBE_API_KEY secret is absent; no API request made")
    items={}
    # 18 searches x 3 pages = maximum 54 calls per run; YouTube default 100 search calls/day.
    for q in QUERIES:
        for x in search(q,key):
            vid=x.get("id",{}).get("videoId")
            if not vid: continue
            s=x["snippet"]
            row=items.setdefault(vid,{"video_id":vid,"url":"https://www.youtube.com/watch?v="+vid,"title":s.get("title"),"channel_id":s.get("channelId"),"channel_title":s.get("channelTitle"),"published_at":s.get("publishedAt"),"description":s.get("description"),"queries":[],"review_status":"HOLD_UNVERIFIED_AUTHOR_AND_LICENSE","training_admission":"HOLD"})
            row["queries"].append(q)
    record={"schema":"janus.youtube.fallout.discovery.v1","generated_at":datetime.now(timezone.utc).isoformat(),"source":"YouTube Data API v3 search.list","games":GAMES,"query_terms":QUERIES,"count":len(items),"search_calls_upper_bound":54,"pagination":"up_to_three_pages_per_query","completeness":"DISCOVERY_NOT_EXHAUSTIVE","videos":sorted(items.values(),key=lambda v:v["video_id"]),"content_downloaded":False,"native_model_updated":False,"ocean_admission":"HOLD","survive_maat":"UNCHANGED","note":"Search relevance does not prove video authorship, transcript rights, or alternate timeline labels."}
    raw=json.dumps(record,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    out=Path("runtime/youtube-fallout/discovery.json");out.parent.mkdir(parents=True,exist_ok=True);out.write_text(raw,encoding="utf-8")
    print(json.dumps({"count":len(items),"sha256":hashlib.sha256(raw.encode()).hexdigest(),"path":str(out)}))
if __name__=="__main__":main()

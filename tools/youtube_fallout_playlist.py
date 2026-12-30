#!/usr/bin/env python3
"""Import a user-provided YouTube playlist as a verified source locator, not training permission."""
import hashlib,json,os,urllib.parse,urllib.request
from datetime import datetime,timezone
from pathlib import Path
PLAYLIST_IDS=["PLX96wxtCHJfB_1XbrM8RATIo0QsBPOdiS","PL9fiPU0y2iDR6xNWco7ogOsfucJpXYwWU","PLUhb5u7QUFEqse3hEgSA5DeDUApgjrhxP"]
API="https://www.googleapis.com/youtube/v3/playlistItems"
def main():
    key=os.environ.get("YOUTUBE_API_KEY")
    if not key: raise SystemExit("HOLD: YOUTUBE_API_KEY missing")
    videos=[];seen=set();pages=0
    for playlist_id in PLAYLIST_IDS:
        page_token=None
        while True:
            params={"part":"snippet,contentDetails","playlistId":playlist_id,"maxResults":50,"key":key}
            if page_token:params["pageToken"]=page_token
            with urllib.request.urlopen(API+"?"+urllib.parse.urlencode(params),timeout=30) as response:
                page=json.load(response)
            pages+=1
            for entry in page.get("items",[]):
                snippet=entry.get("snippet",{})
                vid=entry.get("contentDetails",{}).get("videoId") or snippet.get("resourceId",{}).get("videoId")
                if not vid:continue
                if vid in seen:
                    for existing in videos:
                        if existing["video_id"]==vid:
                            existing["playlist_memberships"].append({"playlist_id":playlist_id,"position":snippet.get("position")})
                            break
                    continue
                seen.add(vid)
                videos.append({"video_id":vid,"url":"https://www.youtube.com/watch?v="+vid,"title":snippet.get("title"),"channel_id":snippet.get("videoOwnerChannelId"),"channel_title":snippet.get("videoOwnerChannelTitle"),"published_at":snippet.get("publishedAt"),"playlist_memberships":[{"playlist_id":playlist_id,"position":snippet.get("position")}],"review_status":"HOLD_UNVERIFIED_AUTHOR_AND_LICENSE","training_admission":"HOLD"})
            page_token=page.get("nextPageToken")
            if not page_token:break
    record={"schema":"janus.youtube.fallout.playlist.v1","generated_at":datetime.now(timezone.utc).isoformat(),"source":"YouTube Data API v3 playlistItems.list","playlist_ids":PLAYLIST_IDS,"playlist_urls":["https://www.youtube.com/playlist?list="+p for p in PLAYLIST_IDS],"count":len(videos),"pages":pages,"videos":videos,"completeness":"API_VISIBLE_ITEMS_ONLY","content_downloaded":False,"native_model_updated":False,"ocean_admission":"HOLD","survive_maat":"UNCHANGED"}
    out=Path("runtime/youtube-fallout/playlist-source.json");out.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(record,ensure_ascii=False,indent=2)+"\n";out.write_text(raw,encoding="utf-8")
    print(json.dumps({"count":len(videos),"pages":pages,"sha256":hashlib.sha256(raw.encode()).hexdigest(),"path":str(out)}))
if __name__=="__main__":main()

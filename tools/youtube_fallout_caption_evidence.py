#!/usr/bin/env python3
"""Evidence-only Fallout caption intake. No invented game events or model training."""
import hashlib
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PLAYLISTS = ["PLX96wxtCHJfB_1XbrM8RATIo0QsBPOdiS", "PL9fiPU0y2iDR6xNWco7ogOsfucJpXYwWU", "PLUhb5u7QUFEqse3hEgSA5DeDUApgjrhxP"]
OUT = Path("runtime/youtube-fallout/caption-evidence.json")

def playlist_items(key):
    videos = {}
    for playlist in PLAYLISTS:
        token = None
        while True:
            params = {"part": "snippet,contentDetails", "playlistId": playlist, "maxResults": 50, "key": key}
            if token:
                params["pageToken"] = token
            with urllib.request.urlopen("https://www.googleapis.com/youtube/v3/playlistItems?" + urllib.parse.urlencode(params), timeout=30) as response:
                page = json.load(response)
            for item in page.get("items", []):
                vid = item.get("contentDetails", {}).get("videoId")
                if not vid:
                    continue
                if vid not in videos:
                    videos[vid] = {"video_id": vid, "title": item.get("snippet", {}).get("title"), "playlist_memberships": []}
                videos[vid]["playlist_memberships"].append({"playlist_id": playlist, "position": item.get("snippet", {}).get("position")})
            token = page.get("nextPageToken")
            if not token:
                break
    return list(videos.values())

def get_segments(video_id):
    # Public captions only; inaccessible, disabled, or restricted transcripts remain HOLD.
    from youtube_transcript_api import YouTubeTranscriptApi
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id, languages=["ru", "en"])
    return [{"start_seconds": round(float(s.start), 3), "duration_seconds": round(float(s.duration), 3), "text": s.text} for s in transcript]

def main():
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("HOLD: missing YOUTUBE_API_KEY")
    videos = playlist_items(key)
    limit = int(os.environ.get("MAX_VIDEOS", "96"))
    if not 1 <= limit <= 500:
        raise SystemExit("MAX_VIDEOS outside 1..500")
    evidence = []
    for v in videos[:limit]:
        entry = {**v, "source_url": "https://www.youtube.com/watch?v=" + v["video_id"], "content_status": "HOLD", "segments": [], "events": [], "conversation_topics": [], "native_learning": "HOLD"}
        try:
            segments = get_segments(v["video_id"])
            if segments:
                entry["segments"] = segments
                entry["content_status"] = "CAPTIONS_RETRIEVED_UNVERIFIED_GAME_EVENTS"
                entry["transcript_sha256"] = hashlib.sha256(json.dumps(segments, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            else:
                entry["reason"] = "EMPTY_CAPTIONS"
        except Exception as exc:
            entry["reason"] = type(exc).__name__
        evidence.append(entry)
    record = {"schema": "janus.fallout.caption_evidence.v1", "generated_at": datetime.now(timezone.utc).isoformat(), "source": "YouTube Data API playlistItems + public captions where available", "playlist_ids": PLAYLISTS, "total_unique_videos": len(videos), "attempted": len(evidence), "caption_retrieved": sum(v["content_status"].startswith("CAPTIONS_RETRIEVED") for v in evidence), "game_events_extracted": 0, "conversation_topics_extracted": 0, "training_admission": "HOLD", "survive_maat": "UNCHANGED", "videos": evidence}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    OUT.write_text(raw, encoding="utf-8")
    print(json.dumps({"unique": len(videos), "attempted": len(evidence), "caption_retrieved": record["caption_retrieved"], "sha256": hashlib.sha256(raw.encode()).hexdigest(), "path": str(OUT)}))
if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fail-closed real-video provenance and independent timeline exam intake."""
import hashlib,json,sys
from pathlib import Path
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=Path(sys.argv[1]) if len(sys.argv)>1 else Path("runtime/youtube-fallout/discovery.json")
    out=Path("runtime/youtube-fallout/exam-preflight.json");out.parent.mkdir(parents=True,exist_ok=True)
    result={"schema":"janus.fallout.timeline.exam.preflight.v1","source":str(source),"source_sha256":sha(source) if source.is_file() else None,"provenance":"HOLD","timeline_extraction":"HOLD","independent_exam":"HOLD","ocean_admission":"HOLD","native_training":"HOLD","survive_maat":"UNCHANGED","reasons":[]}
    if not source.is_file(): result["reasons"].append("NO_REAL_YOUTUBE_DISCOVERY_ARTIFACT")
    else:
        d=json.loads(source.read_text(encoding="utf-8"))
        videos=d.get("videos",[])
        if not videos: result["reasons"].append("NO_VERIFIED_REAL_VIDEOS")
        for v in videos:
            if v.get("training_admission")!="PASS" or v.get("review_status")!="PASS":
                result["reasons"].append("VIDEO_RIGHTS_OR_AUTHORSHIP_UNVERIFIED")
                break
        result["video_count"]=len(videos)
        result["unique_video_ids"]=len({v.get("video_id") for v in videos})==len(videos)
        if not result["unique_video_ids"]:result["reasons"].append("DUPLICATE_VIDEO_ID")
        result["reasons"].append("NO_TIMESTAMPED_AUTHORIZED_GAMEPLAY_EVENTS_OR_BLIND_LABELS")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
    return 0 # HOLD is a valid recorded result, never PASS.
if __name__=="__main__":sys.exit(main())

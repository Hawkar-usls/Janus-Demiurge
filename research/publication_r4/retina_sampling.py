"""Real RETINA decoding/sampling fixture; NOT visual-LLM inference."""
import json, subprocess, tempfile
from pathlib import Path
from component_smoke import fetch
def run(*args):
    return subprocess.check_output(args,stderr=subprocess.PIPE,timeout=60)
def main():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);mod=fetch("retina",root);frames=root/"source";frames.mkdir()
        # Isolated 20-frame lossless clip at 10 Hz. Three one-frame events.
        events={3,11,17}
        for i in range(20):
            val=240 if i in events else 16
            (frames/f"{i:03d}.ppm").write_bytes(b"P6\n64 48\n255\n"+bytes([val])*(64*48*3))
        video=root/"fixture.mkv"
        run("ffmpeg","-hide_banner","-loglevel","error","-framerate","10","-i",str(frames/"%03d.ppm"),"-c:v","ffv1",str(video))
        reports={}
        for label,interval in (("full_10hz",0.1),("sparse_2hz",0.5),("sparse_1hz",1.0)):
            dst=root/label;records=mod.extract_sample_frames(video,dst,interval,0,64)
            bright=[];hash_ok=True
            for rec in records:
                f=dst/rec.file
                hash_ok=hash_ok and rec.sha256==mod.sha256_file(f)
                pixel=run("ffmpeg","-hide_banner","-loglevel","error","-i",str(f),"-vf","scale=1:1,format=gray","-f","rawvideo","-")
                if len(pixel)!=1:raise RuntimeError("unexpected pixel count")
                if pixel[0]>128:bright.append(rec.pts_time_s)
            reports[label]={"sampled_frames":len(records),"bright_frames":len(bright),"bright_sample_pts_s":bright,"all_hashes_verified":hash_ok}
            if not hash_ok:raise RuntimeError("hash mismatch")
        if reports["full_10hz"]["sampled_frames"]!=20 or reports["full_10hz"]["bright_frames"]!=3:raise RuntimeError("full rate control failed")
        result={"status":"RETINA_SAMPLING_FIXTURE_ONLY","source_sha256":mod.sha256_file(video),"true_source_event_indices":sorted(events),"fps":10,"reports":reports,"vision_llm_calls":0,"claim_boundary":"sampling and brightness control only; no visual classification, cause inference, or generalization"}
        print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()

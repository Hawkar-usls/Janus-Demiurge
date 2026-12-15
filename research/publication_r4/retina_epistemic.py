"""R4.5 RETINA: correlated noise, amplitude-overlap, and pinned real video.
Frame selection only. All strategies share complete decoded input and cap.
"""
import hashlib,json,random,tempfile,urllib.request,statistics
from pathlib import Path
from retina_homeostasis import pick,homeostatic,hits,run,N,BUDGET
from component_smoke import fetch
URL="https://raw.githubusercontent.com/opencv/opencv/71d3237a093b60a27601c20e9ee6c3e52154e8b1/samples/data/vtest.avi"
BLOB="965ab12bdb5e498297cefb476e4efb8204c6a29a"
def observe(mod,video,work):
    dst=work/"frames"
    records=mod.extract_sample_frames(video,dst,0.1,N,64)
    if len(records)!=N or any(r.sha256!=mod.sha256_file(dst/r.file) for r in records):raise RuntimeError("DECODE_OR_HASH")
    vals=run("ffmpeg","-hide_banner","-loglevel","error","-framerate","10","-i",str(dst/"frame-%08d.jpg"),"-vf","scale=1:1,format=gray","-f","rawvideo","-")
    if len(vals)!=N:raise RuntimeError("SCAN_COUNT")
    return list(vals)
def robust(v):
    chosen=set(range(0,N,10))
    # Keep six reserves. Rank local deviations from recent median, scale by median absolute deviation.
    for start in range(0,N,10):
        candidates=[]
        for i in range(max(3,start),min(N,start+10)):
            if i in chosen:continue
            past=v[max(0,i-7):i]
            med=statistics.median(past)
            mad=statistics.median(abs(x-med) for x in past)
            score=(v[i]-med)/max(2,mad)
            if score>=2:candidates.append((score,i))
        if candidates:chosen.add(max(candidates,key=lambda z:(z[0],-z[1]))[1])
    for i in list(range(0,N,5))+list(range(N)):
        if len(chosen)==BUDGET:break
        chosen.add(i)
    return sorted(chosen)
def compare(v,events=None,nuisance=None):
    sets={"uniform":list(range(0,N,5)),"r44":homeostatic(v)[0],"r45":robust(v)}
    assert all(len(s)==BUDGET for s in sets.values())
    out={}
    for k,s in sets.items():
        row={"indices":s}
        if events is not None:row.update(target_intervals_retained=hits(s,events),nuisance_intervals_retained=hits(s,nuisance))
        out[k]=row
    return out
def main():
    rng=random.Random(845);reports=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);mod=fetch("retina",root)
        for family in ("ar1_weak","amplitude_overlap","ar1_overlap","negative_ar1"):
            work=root/family;work.mkdir();source=work/"source";source.mkdir()
            events=[] if family=="negative_ar1" else [(8,8,18),(26,27,18),(48,48,18)]
            nuisance=[(5,5,18),(16,17,18),(33,33,18),(43,44,18),(57,57,18)] if "overlap" in family else []
            noise=0
            for i in range(N):
                noise=0.85*noise+rng.gauss(0,4) if "ar1" in family else 0
                val=round(80+noise+sum(a for lo,hi,a in events+nuisance if lo<=i<=hi))
                val=max(0,min(255,val))
                (source/f"{i:03d}.ppm").write_bytes(b"P6\n64 48\n255\n"+bytes([val])*(64*48*3))
            video=work/"fixture.mkv"
            run("ffmpeg","-hide_banner","-loglevel","error","-framerate","10","-i",str(source/"%03d.ppm"),"-c:v","ffv1",str(video))
            v=observe(mod,video,work)
            reports.append(dict(family=family,source_sha256=mod.sha256_file(video),targets=len(events),nuisance=len(nuisance),comparison=compare(v,events,nuisance)))
        real={"status":"HOLD"}
        try:
            work=root/"real";work.mkdir();video=work/"vtest.avi"
            with urllib.request.urlopen(URL,timeout=35) as res:raw=res.read(10_000_001)
            if len(raw)!=8131690 or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=BLOB:raise RuntimeError("PIN_MISMATCH")
            video.write_bytes(raw)
            v=observe(mod,video,work)
            real=dict(status="DECODED_UNLABELLED",source=URL,git_blob=BLOB,sha256=hashlib.sha256(raw).hexdigest(),frames=len(v),comparison=compare(v),truth_labels=None)
        except Exception as e:real=dict(status="HOLD",error=type(e).__name__+":"+str(e)[:250])
        print(json.dumps(dict(status="R45_RETINA_SELECTION_ONLY",reports=reports,real=real,frame_budget=BUDGET,decoded_per_clip=N,vision_llm_calls=0,claim_boundary="synthetic interval retention; equal-amplitude events not identifiable by brightness alone; unlabelled real clip is acquisition/sampling check only"),sort_keys=True))
if __name__=="__main__":main()

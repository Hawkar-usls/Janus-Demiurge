"""R4.3 offline adaptive selection of real decoded synthetic frames.
No visual LLM calls. Equal selected-frame caps, full-rate cheap scan in both arms.
"""
import json, subprocess, tempfile, time
from pathlib import Path
from component_smoke import fetch

N=60
BUDGET=12
FAMILIES=[
 ("bright_sparse",[(3,3,230),(17,17,230),(43,43,230)],[]),
 ("weak_sparse",[(7,7,24),(21,21,24),(48,48,24)],[]),
 ("nuisance",[(13,13,120),(32,32,120),(57,57,120)],[(i,i,245) for i in (2,6,10,18,24,28,36,40,46,52)]),
 ("sustained",[(4,8,180),(27,32,180),(49,53,180)],[]),
 ("negative",[],[(i,i,200) for i in (11,25,39,51)])
]
def run(*args):
    return subprocess.check_output(args,stderr=subprocess.PIPE,timeout=60)
def pick(values):
    anchor=list(range(0,N,10))
    selected=set(anchor)
    # Fixed policy, no truth labels: six anchors + largest positive contrast to previous frame.
    # Below-threshold residual slots filled deterministically with uniform grid then earliest unused.
    ranked=sorted(range(1,N),key=lambda i:(-(values[i]-values[i-1]),i))
    triggered=[]
    for i in ranked:
        if len(selected)==BUDGET:break
        if i not in selected and values[i]-values[i-1]>=12:
            selected.add(i);triggered.append(i)
    for i in list(range(0,N,5))+list(range(N)):
        if len(selected)==BUDGET:break
        selected.add(i)
    return sorted(selected),triggered
def hits(indices,events):
    return sum(any(a<=i<=b for i in indices) for a,b,_ in events)
def main():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);mod=fetch("retina",root);reports=[]
        for name,events,nuisance in FAMILIES:
            work=root/name;work.mkdir();source=work/"source";source.mkdir()
            for i in range(N):
                val=16
                for a,b,x in events+nuisance:
                    if a<=i<=b:val=x
                (source/f"{i:03d}.ppm").write_bytes(b"P6\n64 48\n255\n"+bytes([val])*(64*48*3))
            video=work/"fixture.mkv"
            run("ffmpeg","-hide_banner","-loglevel","error","-framerate","10","-i",str(source/"%03d.ppm"),"-c:v","ffv1",str(video))
            t=time.monotonic()
            dst=work/"frames";records=mod.extract_sample_frames(video,dst,0.1,0,64)
            if len(records)!=N or any(r.sha256!=mod.sha256_file(dst/r.file) for r in records):raise RuntimeError("DECODE_OR_HASH")
            # Full cheap brightness scan: retain cost and do not imply full decoding savings.
            vals=run("ffmpeg","-hide_banner","-loglevel","error","-framerate","10","-i",str(dst/"frame-%08d.jpg"),"-vf","scale=1:1,format=gray","-f","rawvideo","-")
            if len(vals)!=N:raise RuntimeError("SCAN_COUNT")
            uniform=list(range(0,N,5));adaptive,trigger=pick(vals)
            assert len(uniform)==len(adaptive)==BUDGET
            reports.append(dict(family=name,source_sha256=mod.sha256_file(video),frames_decoded=N,selected_budget=BUDGET,true_events=len(events),nuisance_events=len(nuisance),uniform_hits=hits(uniform,events),adaptive_hits=hits(adaptive,events),uniform_nuisance=hits(uniform,nuisance),adaptive_nuisance=hits(adaptive,nuisance),uniform_indices=uniform,adaptive_indices=adaptive,trigger_indices=trigger,scan_seconds=round(time.monotonic()-t,6),frame_hashes_verified=True))
        print(json.dumps(dict(status="RETINA_OFFLINE_SELECTION_FIXTURE_ONLY",policy="6 uniform anchors + largest positive adjacent luminance jumps >=12 + uniform fill",reports=reports,vision_llm_calls=0,claim_boundary="event-frame retention only, not detection/classification; both arms decode and scan all 60 frames; artificial authored clips"),sort_keys=True))
if __name__=="__main__":main()

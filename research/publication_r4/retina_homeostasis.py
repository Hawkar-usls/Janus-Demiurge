"""R4.3 offline adaptive selection of real decoded synthetic frames.
No visual LLM calls. Equal selected-frame caps, full-rate cheap scan in both arms.
"""
import json, subprocess, tempfile, time
from pathlib import Path
from component_smoke import fetch

N=60
BUDGET=12
FAMILIES=[
 ("bright",[(4,4,205),(19,19,220),(46,46,210)],[]),
 ("weak",[(8,8,23),(23,23,24),(47,47,25)],[]),
 ("crowded",[(14,14,108),(33,33,112),(58,58,105)],[(i,i,245) for i in (1,6,11,18,24,29,36,41,49,55)]),
 ("sustained",[(3,7,150),(26,31,180),(48,52,160)],[]),
 ("negative",[],[(i,i,245) for i in (9,17,34,53)]),
 ("overlap",[(12,14,110),(31,32,120),(51,52,115)],[(i,i,245) for i in (5,12,20,31,40,51,57)])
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
def homeostatic(values):
    # No class labels; reserve anchors, split residual budget by fixed time windows.
    # Saturated changes capped; weak events admitted at a lower fixed threshold.
    # Cannot distinguish nuisance with identical observed signature.
    selected=set(range(0,N,10));triggered=[]
    for start in range(0,N,10):
        candidates=[i for i in range(max(1,start),min(N,start+10)) if i not in selected and values[i]-values[i-1]>=5]
        # Prefer non-saturated onset; this is a heuristic, not a physical classifier.
        if candidates:
            i=min(candidates,key=lambda i:(values[i]>=235,-min(values[i]-values[i-1],80),i))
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
            uniform=list(range(0,N,5));adaptive,trigger=pick(vals);home,home_trigger=homeostatic(vals)
            assert len(uniform)==len(adaptive)==len(home)==BUDGET
            reports.append(dict(family=name,source_sha256=mod.sha256_file(video),frames_decoded=N,selected_budget=BUDGET,true_events=len(events),nuisance_events=len(nuisance),uniform_hits=hits(uniform,events),adaptive_hits=hits(adaptive,events),uniform_nuisance=hits(uniform,nuisance),adaptive_nuisance=hits(adaptive,nuisance),home_hits=hits(home,events),home_nuisance=hits(home,nuisance),home_indices=home,home_trigger_indices=home_trigger,uniform_indices=uniform,adaptive_indices=adaptive,trigger_indices=trigger,scan_seconds=round(time.monotonic()-t,6),frame_hashes_verified=True))
        print(json.dumps(dict(status="RETINA_HOMEOSTASIS_FIXTURE_ONLY",policy="six anchors, six local time windows, prefer nonsaturated onset >=5, then uniform fill; prior adaptive and uniform controls",reports=reports,vision_llm_calls=0,claim_boundary="event-frame retention only, not detection/classification; all arms decode and scan all 60 frames; artificial authored clips"),sort_keys=True))
if __name__=="__main__":main()

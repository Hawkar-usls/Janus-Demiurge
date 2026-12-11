"""Read-only aggregation of bounded, instrumented neural operation receipts.

Measured call envelopes are not exact CPU occupancy. Unobserved intervals
are not proven idle; cross-machine clock agreement is not established.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import time
from janus_model.extensions.neural_activity import SCHEMA, KINDS, HEX, SHA, MAX_SPANS, seal

NS=1_000_000_000

def measure(rows,start,end):
    if type(start) is not int or type(end) is not int or not 0<start<end:
        raise ValueError("WINDOW")
    if len(rows)>MAX_SPANS+1:
        raise ValueError("RECEIPT_BOUND")
    seen=set()
    spans=[]
    cpu=0
    for r in rows:
        if not isinstance(r,dict) or r.get("schema")!=SCHEMA:
            raise ValueError("SPAN_SCHEMA")
        if r.get("sha256")!=seal({k:v for k,v in r.items() if k!="sha256"}):
            raise ValueError("SPAN_DIGEST")
        key=(r.get("run_id"),r.get("attempt"),r.get("operation"),r.get("ordinal"))
        if (key in seen or not all(isinstance(x,str) for x in key[:3])
            or not key[0].isdigit() or not key[1].isdigit() or key[2] not in KINDS
            or type(key[3]) is not int or not 1<=key[3]<=MAX_SPANS
            or not isinstance(r.get("source_sha"),str) or not SHA.fullmatch(r["source_sha"])
            or not isinstance(r.get("state_reference_sha256"),str) or not HEX.fullmatch(r["state_reference_sha256"])
            or r.get("authority_delta")!=0 or r.get("clock_cross_runner_verified") is not False):
            raise ValueError("SPAN_SCOPE")
        seen.add(key)
        a,b,elapsed,used=(r.get(k) for k in ("start_utc_ns","end_utc_ns","elapsed_monotonic_ns","process_cpu_ns"))
        if (any(type(x) is not int for x in (a,b,elapsed,used)) or not start<=a<b<=end
            or elapsed<=0 or used<0 or abs(b-a-elapsed)>50_000_000):
            raise ValueError("SPAN_CLOCK")
        spans.append((a,b,(key[0],key[1],r.get("process_id"))))
        cpu+=used
    points=sorted({start,end,*[v for a,b,_ in spans for v in (a,b)]})
    union=0
    peak=0
    gaps=[]
    for a,b in zip(points,points[1:]):
        active={p for s,e,p in spans if s<=a<e}
        if active:
            union+=b-a
            peak=max(peak,len(active))
        elif gaps and gaps[-1][1]==a:
            gaps[-1][1]=b
        else:
            gaps.append([a,b])
    return {"window_seconds":(end-start)/NS,
            "observed_operation_envelope_seconds":union/NS,
            "observed_envelope_fraction":union/(end-start),
            "exact_neural_duty_cycle":None,"measured_process_cpu_seconds":cpu/NS,
            "peak_overlapping_process_envelopes":peak,
            "cross_runner_neural_concurrency":None,
            "longest_unobserved_seconds":max((b-a for a,b in gaps),default=0)/NS,
            "unobserved_intervals_utc_ns":gaps,"receipt_count":len(rows),
            "claim_ceiling":"INSTRUMENTED_CALL_ENVELOPES_ONLY__UNOBSERVED_NOT_IDLE",
            "state_continuity_across_runs":"UNKNOWN"}

def continuity_status(rows, timeline_root, run, attempt):
    result={"within_attempt":"UNKNOWN","across_runs":"UNKNOWN",
            "restored_step":None,"final_step":None,"timeline_sha256":None,
            "all_training_step_spans_match":None}
    if not (timeline_root/"receipt.json").is_file():
        return result
    try:
        from janus_model.extensions.living_timeline import verify_bundle
        receipt=verify_bundle(timeline_root)
        first,final=receipt["first_receipt"],receipt["final_receipt"]
        if (receipt["run"]!=run or receipt["attempt"]!=attempt
            or receipt["scope"]!="SINGLE_NATIVE_TRAINING_ATTEMPT"
            or receipt["prefix_exact"] is not True or receipt["payloads_verified"]!=2
            or not 0<first["step"]<final["step"]==final["target"]
            or first["identity_sha256"]!=final["identity_sha256"]):
            raise ValueError("TIMELINE_SCOPE")
        training=[r for r in rows if r["operation"]=="TRAIN_STEP"]
        exact=(len(training)==final["step"]
               and {r["ordinal"] for r in training}==set(range(1,final["step"]+1))
               and all(r["state_reference_sha256"]==final["identity_sha256"] for r in training))
        result.update(within_attempt="ORIGINAL_TIMELINE_RECEIPT_VERIFIED",
                      restored_step=first["step"],final_step=final["step"],
                      timeline_sha256=receipt["sha256"],all_training_step_spans_match=exact)
    except (ValueError,TypeError,KeyError,OSError,ImportError):
        result["within_attempt"]="HOLD_TIMELINE_INVALID_OR_UNAVAILABLE"
    return result


def main():
    root=Path(sys.argv[1])
    start=int(Path(sys.argv[2]).read_text().strip())
    end=time.time_ns()
    rows=[]
    for p in sorted(root.glob("*.json")):
        if p.is_symlink() or p.stat().st_size>4096 or len(rows)>=MAX_SPANS+1:
            raise ValueError("SPAN_FILE_BOUND")
        r=json.loads(p.read_bytes())
        if r.get("run_id")!=os.environ.get("GITHUB_RUN_ID") or r.get("attempt")!=os.environ.get("GITHUB_RUN_ATTEMPT"):
            raise ValueError("STALE_RUN_RECEIPT")
        rows.append(r)
    summary={"schema":"janus.neural.activity.observation.r28.v1",
             "run_id":os.environ.get("GITHUB_RUN_ID"),"run_attempt":os.environ.get("GITHUB_RUN_ATTEMPT"),
             "metrics":measure(rows,start,end),"training_step_receipts":sum(r["operation"]=="TRAIN_STEP" for r in rows),
             "generation_receipts":sum(r["operation"]=="NATIVE_GENERATE" for r in rows),
             "status":"OBSERVED_PARTIAL_INSTRUMENTATION" if rows else "UNKNOWN_NO_RECEIPTS",
             "state_continuity":continuity_status(rows,root.parent/"living-timeline",os.environ.get("GITHUB_RUN_ID"),os.environ.get("GITHUB_RUN_ATTEMPT")),
             "authority_delta":0,"training_authority":False,"promotion_authority":False}
    summary["sha256"]=seal(summary)
    Path(sys.argv[3]).write_text(json.dumps(summary,sort_keys=True)+"\n")
    print("NEURAL_ACTIVITY_R28",json.dumps({"run_id":summary["run_id"],"status":summary["status"],"metrics":{k:v for k,v in summary["metrics"].items() if k!="unobserved_intervals_utc_ns"},"state_continuity":summary["state_continuity"],"receipt_sha256":summary["sha256"]},sort_keys=True))

if __name__=="__main__":
    main()

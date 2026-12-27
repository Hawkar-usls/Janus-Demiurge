"""Temporal anchor replay on actual GitHub Actions history; #1215.

No simulated observations, no live forecast claim, no gradient or scheduler.
Historical availability is conservatively approximated by platform updated_at.
The source and score jobs never give target metadata to the Native job.
"""
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
from urllib.parse import urlencode

from janus_model.extensions import tachyon_causal_memory as tc, temporal_address as t
from janus_model.extensions.tachyon_memory_value import organic_workflow_baseline_r37 as baseline
from tools.tachyon_organic_observation_r36 import read
from tools.tachyon_organic_forecast_r37 import run_url, duration

UTC=dt.timezone.utc
WORKFLOWS=("janus-native-model.yml","janus-demiurge-conductor.yml")
WINDOWS=tuple((f"2026-{m:02d}-01",f"2026-{m:02d}-09") for m in range(4,13))+(("2026-12-18","2026-12-26"),)
HORIZONS=(6,24,48)
PARENT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
MAX_PAGES=6

def require(ok, why):
    if not ok: raise ValueError(why)

def stamp(s):
    return tc._utc(s,"replay")

def iso(x):
    return x.isoformat(timespec="seconds").replace("+00:00","Z")

def day(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=UTC)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def context():
    return dict(run_id=os.environ["GITHUB_RUN_ID"],run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        checkout_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256=sha(Path(__file__).read_bytes()),authority_delta=0,
        training_admission=False,promotion_authority=False,survive="NOT_RUN",maat="HOLD")

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    obj=t.seal(data)
    raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    with path.open("xb") as f:f.write(raw)
    print("ANCHOR_ARTIFACT",path.name,sha(raw),obj["sha256"],flush=True)
    return obj

def load(path):
    d=json.loads(path.read_bytes())
    require(t.verified(d),"ARTIFACT_SEAL")
    return d

def fetch_window(wf, start, end):
    lo,hi=day(start),day(end)
    rows=[];pages=[];count=None
    try:
        for page in range(1,MAX_PAGES+1):
            query=urlencode(dict(branch="main",created=iso(lo)+".."+iso(hi),per_page=100,page=page))
            data=read(run_url(wf)+"?"+query)
            require(type(data["total_count"]) is int and isinstance(data["workflow_runs"],list),"API_SHAPE")
            if count is None:count=data["total_count"]
            require(count==data["total_count"],"API_COUNT_CHANGED")
            pages.append(t.digest(data))
            if count>MAX_PAGES*100:raise ValueError("WINDOW_PAGE_CAP")
            for r in data["workflow_runs"]:
                require(type(r["id"]) is int and r["head_branch"]=="main","RUN_SCOPE")
                created,updated=stamp(r["created_at"]),stamp(r["updated_at"])
                require(lo<=created<=hi and created<=updated,"RUN_TIME")
                rows.append(dict(id=r["id"],head_sha=r["head_sha"],created_at=r["created_at"],
                    updated_at=r["updated_at"],run_attempt=r["run_attempt"],status=r["status"],
                    conclusion=r["conclusion"],wall_seconds=duration(r)))
            if len(rows)>=count:break
        require(count==len(rows)==len({r["id"] for r in rows}),"WINDOW_INCOMPLETE")
        rows=[r for r in rows if stamp(r["created_at"])<hi]
        rows.sort(key=lambda r:(r["created_at"],r["id"]))
        return dict(workflow=wf,start=start,end=end,status="READBACK_COMPLETE_API_SCOPE",
                    reported_count=count,rows=rows,page_sha256=pages)
    except (ValueError,KeyError,TypeError,OSError) as e:
        return dict(workflow=wf,start=start,end=end,status="HOLD_SOURCE_WINDOW",reason=str(e)[:100],
                    reported_count=count,rows=[],page_sha256=pages)

def eligible(row):
    return row["run_attempt"]==1 and row["status"]=="completed" and row["conclusion"] in ("success","failure")

def event(row,wf):
    # updated_at is a conservative proxy for outcome availability; not a
    # contemporaneous JANUS capture or a guarantee of complete public history.
    return t.seal(dict(schema=tc.TEMPORAL_EVENT_SCHEMA,event_id=str(row["id"]),
        source_id="github-actions/"+wf,source_commit=row["head_sha"],
        evidence_sha256=t.digest(row),occurred_at=row["created_at"],
        observed_at=row["updated_at"],recorded_at=row["updated_at"]))

def target(window,anchor,hour):
    end=anchor+dt.timedelta(hours=hour)
    require(end<day(window["end"]),"TARGET_WINDOW_OUTSIDE_SOURCE")
    rows=[r for r in window["rows"] if anchor<stamp(r["created_at"])<=end]
    if not rows:return None,"NO_RUN_IN_WINDOW"
    if len(rows)>1 and rows[0]["created_at"]==rows[1]["created_at"]:
        return None,"AMBIGUOUS_FIRST_RUN"
    r=rows[0]
    if not eligible(r):return None,"FIRST_RUN_NOT_SCORABLE"
    return r,"RESOLVED"

def build_projection(source):
    actual=stamp(source["replay_issued_at"])
    cases=[];audit=[];feedback={}
    for w in sorted(source["windows"],key=lambda x:(x["start"],x["workflow"])):
        if w["status"]!="READBACK_COMPLETE_API_SCOPE":continue
        cf=[(r,event(r,w["workflow"])) for r in w["rows"] if eligible(r)]
        raws={str(r["id"]):r for r,_ in cf}
        history=[e for _,e in cf]
        for offset in (2,3,4,5):
            anchor=day(w["start"])+dt.timedelta(days=offset)
            for h in HORIZONS:
                view=tc.freeze_temporal_anchor(history,as_of=iso(anchor),
                    replay_issued_at=iso(actual),horizon_seconds=h*3600)
                prior=[raws[x] for x in view["known_event_ids"]][-12:]
                if len(prior)<3:
                    audit.append(dict(workflow=w["workflow"],anchor=iso(anchor),horizon_hours=h,status="HOLD_NO_PREFIX"))
                    continue
                require(all(stamp(x["updated_at"])<=anchor for x in prior),"FUTURE_DATA_LEAK")
                probs={"half":.5,"r37":baseline(prior)["p_workflow_success"],
                       "short":baseline(prior[-3:])["p_workflow_success"],
                       "last":.75 if prior[-1]["conclusion"]=="success" else .25}
                k=(w["workflow"],h)
                # Only previously forecast cases whose outcomes are known by
                # this historical anchor may influence selection.
                settled=[x for x in feedback.get(k,[]) if stamp(x["known_at"])<=anchor]
                seen=set();unique=[]
                for x in settled:
                    if x["target_id"] not in seen:unique.append(x);seen.add(x["target_id"])
                choice="r37"
                if len(unique)>=4:
                    choice=min(("r37","short","last"),key=lambda m:(st.mean(x["losses"][m] for x in unique),m))
                probs["adaptive"]=probs[choice]
                cid=f"{w['workflow']}:{iso(anchor)}:{h}"
                cases.append(dict(id=cid,workflow=w["workflow"],as_of=iso(anchor),horizon_hours=h,
                    prefix="".join("S" if x["conclusion"]=="success" else "F" for x in prior),
                    anchor=view,prior_count=len(prior),probabilities=probs,
                    adaptive_choice=choice,settled_feedback_count=len(unique)))
                y,status=target(w,anchor,h)
                audit.append(dict(id=cid,status=status))
                if y:
                    actual_y=int(y["conclusion"]=="success")
                    feedback.setdefault(k,[]).append(dict(known_at=y["updated_at"],target_id=y["id"],
                        losses={m:(p-actual_y)**2 for m,p in probs.items()}))
    return dict(schema="janus.tachyon.temporal_anchor.projection.r1",replay_issued_at=source["replay_issued_at"],
        cases=cases,training_admission=False,authority_delta=0),audit

def prepare(out):
    actual=dt.datetime.now(UTC)
    windows=[]
    for start,end in WINDOWS:
        require(day(end)<actual,"WINDOW_NOT_HISTORICAL")
        for wf in WORKFLOWS:windows.append(fetch_window(wf,start,end))
    source=write(out/"source.json",dict(schema="janus.tachyon.temporal_anchor.sources.r1",**context(),
        replay_issued_at=iso(actual),windows=windows,
        scope="CURRENT_PUBLIC_API_READBACK_CONSERVATIVE_UPDATED_AT_PROXY_NOT_CONTEMPORANEOUS_ATTESTATION"))
    p,audit=build_projection(source)
    # Do not include source seal, target IDs/counts or evaluation audit in the input.
    write(out/"projection.json",p)
    print("ANCHOR_PREPARED",json.dumps({"windows":len(windows),"complete":sum(w["status"].startswith("READBACK") for w in windows),
        "rows":sum(len(w["rows"]) for w in windows),"cases":len(p["cases"]),"prefix_holds":sum(x["status"]=="HOLD_NO_PREFIX" for x in audit)}),flush=True)

def native(inp,out):
    projection=load(inp)
    require(projection["schema"]=="janus.tachyon.temporal_anchor.projection.r1","PROJECTION_SCHEMA")
    result=dict(schema="janus.tachyon.temporal_anchor.native.r1",**context(),
        projection_sha256=projection["sha256"],status="NATIVE_NOT_EXECUTED_HOLD",
        checkpoint_sha256=None,model_forward_calls=0,rows=[])
    if not projection["cases"]:
        result["reason"]="NO_ADMITTED_HISTORICAL_PREFIX"
        write(out/"native.json",result);return
    try:
        import torch
        from janus_model.checkpoint_admission import preflight,PROMOTED
        from janus_model.train_registry import load_checkpoint
        from janus_model.model import ByteTokenizer
        from janus_model.decision import continuation_avg_nll
        ck=preflight(PROMOTED,expected_sha256=PARENT)
        model,_=load_checkpoint(PROMOTED,expected_sha256=PARENT)
        torch.set_num_threads(1);model.eval()
        result.update(checkpoint_sha256=ck,context_length=model.config.context_length)
        for c in projection["cases"]:
            prefix=c["prefix"]
            require(3<=len(prefix)<=12 and set(prefix)<=set("SF"),"PREFIX")
            require(t.verified(c["anchor"]) and c["anchor"]["as_of"]==c["as_of"],"ANCHOR")
            ps=[];prompt_hashes=[]
            for a_success in (True,False):
                labels="A=success B=failure" if a_success else "A=failure B=success"
                prompt=f"Past CI S=success F=failure: {prefix}. Next in {c['horizon_hours']}h? {labels}. Answer:"
                require(len(ByteTokenizer.encode(prompt,bos=True))+1<=model.config.context_length,"PROMPT_RESERVE")
                require(all(len(ByteTokenizer.encode(x,eos=False))==1 for x in "AB"),"ONE_TOKEN_LABEL")
                ls=[continuation_avg_nll(model,prompt,letter) for letter in "AB"]
                result["model_forward_calls"]+=2
                success,fail=ls if a_success else ls[::-1]
                delta=max(-80,min(80,success-fail))
                ps.append(1/(1+math.exp(delta)))
                prompt_hashes.append(sha(prompt.encode()))
            result["rows"].append(dict(id=c["id"],p_success=st.mean(ps),counterbalanced=ps,prompt_sha256=prompt_hashes))
        require(preflight(PROMOTED,expected_sha256=PARENT)==ck,"CHECKPOINT_MUTATED")
        result["status"]="FROZEN_NATIVE_READ_ONLY_REPLAY_REVIEW_HOLD"
    except (ValueError,RuntimeError,ImportError,OSError,TypeError,KeyError) as e:
        result["reason"]=str(e)[:200]
    write(out/"native.json",result)

def evaluate(source_path,projection_path,native_path,out):
    source=load(source_path);p=load(projection_path);n=load(native_path)
    rebuilt,audit=build_projection(source)
    require(t.seal(rebuilt)==p,"PROJECTION_REPLAY_MISMATCH")
    require(n["projection_sha256"]==p["sha256"],"NATIVE_PROJECTION_BINDING")
    for witness in (source,n):
        for key in ("run_id","run_attempt","checkout_sha","code_sha256"):
            require(witness[key]==context()[key],"SOURCE_RUN_BINDING")
    nn={r["id"]:r for r in n["rows"]}
    require(len(nn)==len(n["rows"]) and set(nn)<=set(c["id"] for c in p["cases"]),"NATIVE_IDS")
    if nn:require(n["checkpoint_sha256"]==PARENT and n["model_forward_calls"]>=4*len(nn),"NATIVE_IDENTITY")
    windows={(w["workflow"],w["start"]):w for w in source["windows"]}
    rows=[];seen=set();holds={}
    for a in audit:
        holds[a["status"]]=holds.get(a["status"],0)+1
    for c in p["cases"]:
        anchor=stamp(c["as_of"]);matches=[w for w in windows.values() if w["workflow"]==c["workflow"] and day(w["start"])<=anchor<day(w["end"])]
        require(len(matches)==1,"ANCHOR_WINDOW")
        y,status=target(matches[0],anchor,c["horizon_hours"])
        if not y:continue
        # One target per horizon/workflow; avoid counting repeated first runs as new evidence.
        k=(c["workflow"],c["horizon_hours"],y["id"])
        if k in seen:continue
        seen.add(k)
        obs=int(y["conclusion"]=="success")
        probabilities=dict(c["probabilities"])
        if c["id"] in nn:probabilities["native"]=nn[c["id"]]["p_success"]
        require(all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1 for x in probabilities.values()),"PROBABILITY")
        rows.append(dict(anchor=c["as_of"],workflow=c["workflow"],horizon_hours=c["horizon_hours"],
             age_seconds=(stamp(source["replay_issued_at"])-anchor).total_seconds(),
             losses={m:(prob-obs)**2 for m,prob in probabilities.items()},
             prediction_correct={m:int((prob>=.5)==bool(obs)) for m,prob in probabilities.items()},
             adaptive_choice=c["adaptive_choice"],settled_feedback_count=c["settled_feedback_count"]))
    def summarize(group):
        base={m:st.mean(r["losses"][m] for r in group) for m in ("half","r37","short","last","adaptive")} if group else {}
        paired=[r for r in group if "native" in r["losses"]]
        return dict(n=len(group),brier=base,n_native=len(paired),
            paired_native_brier={m:st.mean(r["losses"][m] for r in paired) for m in paired[0]["losses"]} if paired else None,
            oldest_anchor=min((r["anchor"] for r in group),default=None),
            latest_anchor=max((r["anchor"] for r in group),default=None))
    per_h={str(h):summarize([r for r in rows if r["horizon_hours"]==h]) for h in HORIZONS}
    per_month={month:summarize([r for r in rows if r["anchor"].startswith(month)]) for month in sorted({r["anchor"][:7] for r in rows})}
    # Do not infer a reliable maximum horizon from one public retrospective corpus.
    result=dict(schema="janus.tachyon.temporal_anchor.result.r1",**context(),
        status="REAL_HISTORICAL_ANCHOR_REPLAY_REVIEW_HOLD" if rows else "NO_SCORABLE_HISTORICAL_CASES_HOLD",
        synthetic_rows=0,source_sha256=source["sha256"],projection_sha256=p["sha256"],native_sha256=n["sha256"],
        source_windows=[{k:v for k,v in w.items() if k!="rows"}|{"rows_count":len(w["rows"])} for w in source["windows"]],
        source_count=sum(len(w["rows"]) for w in source["windows"]),requested_windows=len(source["windows"]),
        completed_cases=len(rows),projection_cases=len(p["cases"]),hold_counts=holds,
        oldest_scored_anchor=min((r["anchor"] for r in rows),default=None),
        maximum_scored_anchor_age_days=max((r["age_seconds"]/86400 for r in rows),default=None),
        prediction_horizon_hours=list(HORIZONS),by_horizon=per_h,by_month=per_month,
        native_status=n["status"],native_checkpoint_sha256=n["checkpoint_sha256"],native_forward_calls=n["model_forward_calls"],
        native_scored_cases=sum("native" in r["losses"] for r in rows),
        adaptive_nondefault_cases=sum(r["adaptive_choice"]!="r37" for r in rows),
        adaptive_feedback_cases=sum(r["settled_feedback_count"]>=4 for r in rows),
        validated_depth_hours=None,independent_evaluator=False,targets_exported=False,
        limits=["Public Actions API reflects current retained history; deleted runs and earlier attempts may be missing.",
            "updated_at is a conservative proxy for known outcome, not proof of actual historical ingestion.",
            "Retrospective input cutoff, not real historical model weights or a forecast issued in the past.",
            "Current Native model may have prior training exposure; no independent MAAT or gradient updates.",
            "Separate horizon aggregates may reuse targets; not independent statistical replicates.",
            "Anchor age is distinct from prediction horizon and predictive skill."],
        ocean_intake="REVIEW_ONLY_NOT_TRAINING",prospective_forecast=False)
    write(out/"result.json",result)
    print("ANCHOR_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("source_windows","limits","by_month")},sort_keys=True),flush=True)

if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="prepare":prepare(Path(sys.argv[2]))
    elif stage=="native":native(Path(sys.argv[2]),Path(sys.argv[3]))
    elif stage=="evaluate":evaluate(*(Path(v) for v in sys.argv[2:6]))
    else:raise ValueError("STAGE")

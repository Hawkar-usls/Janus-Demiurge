"""Counterforecast R2: one bounded, prospective, read-only Actions pilot.
Initial/calibration, revision, independent witness and evaluator. No schedules,
dispatch of production jobs, trainer, simulated data or promotion authority.
"""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import zipfile
from tools import future_observer_counterforecast_r1 as r1
from tools import tachyon_temporal_anchor_r1 as anchor
from tools.future_observer_r1 import write_new
from janus_model.extensions import temporal_address as t, tachyon_causal_memory as tc

REPO=r1.REPO
BRANCH="research/future-observer-r1-disclosure-20261230"
WORKFLOW=".github/workflows/future-observer-counterforecast-r2.yml"
MARKERS="protocol/FUTURE_OBSERVER_COUNTERFORECAST_R2"
ROOT=Path(os.environ["RUNNER_TEMP"])/"counterforecast-r2"
PILOT="janus-counterforecast-r2-20261230-01"
HISTORY="2026-12-27T00:00:00Z"
CAL_START="2026-12-30T10:00:00Z"
CAL_END="2026-12-31T18:00:00Z"
REVISE_LATEST="2026-12-31T23:00:00Z"
TARGET_START="2027-01-01T00:00:00Z"
TARGET_END="2027-01-03T00:00:00Z"
LABEL_CUTOFF="2027-01-03T02:00:00Z"
SCORE_LATEST="2027-01-03T12:00:00Z"
RUN=int(os.environ["GITHUB_RUN_ID"])
METHODS=("frozen","rolling","short")
CODE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
POLICY=dict(pilot=PILOT,history=HISTORY,cal_start=CAL_START,cal_end=CAL_END,
            revise_latest=REVISE_LATEST,target_start=TARGET_START,target_end=TARGET_END,
            label_cutoff=LABEL_CUTOFF,score_latest=SCORE_LATEST,
            workflows=list(r1.WORKFLOWS),fixed_min_support=6,prior_gain=.01,
            rate_shift=.20,gap_ratio=[.5,2],min_scored=20,min_changed_cases=6)
def now(): return anchor.iso(dt.datetime.now(anchor.UTC))
def ts(s): return anchor.stamp(s)
def require(ok,why): r1.require(ok,why)
def api(endpoint,raw=False):
    x=subprocess.check_output(["gh","api","--method","GET",endpoint],timeout=45)
    return x if raw else json.loads(x)
def save(name,obj):
    obj=t.seal(obj)
    write_new(ROOT/(name+".json"),obj)
    print("CF_R2_RECEIPT",name,obj["sha256"],flush=True)
    return obj
def marker(stage):
    name=stage if stage!="evaluate" else "score"
    path=f"{MARKERS}/{name}.json"
    changed=subprocess.check_output(["git","diff-tree","--no-commit-id","--name-status","-r","HEAD"],text=True).strip()
    require(changed=="A\t"+path,"ONE_SHOT_MARKER_ONLY")
    m=json.loads(Path(path).read_bytes())
    require(m["pilot"]==PILOT and m["stage"]==name,"MARKER_ID")
    require(os.environ["GITHUB_REPOSITORY"]==REPO and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
            and os.environ["GITHUB_EVENT_NAME"]=="push","RUN_SCOPE")
    info=run_info(RUN)
    require(info["head_sha"]==os.environ["GITHUB_SHA"],"HEAD_SCOPE")
    # All code/dependencies are fixed by the preregistered source commit; only
    # the immutable stage-marker files may differ from it.
    diffs=subprocess.check_output(["git","diff","--name-status",m["source_head"],"HEAD"],text=True).splitlines()
    allowed={f"A\t{MARKERS}/{x}.json" for x in ("initial","revise","score")}
    require(diffs and set(diffs)<=allowed,"SOURCE_CHANGED")
    return m
def run_info(run):
    x=api(f"repos/{REPO}/actions/runs/{run}")
    require(x["id"]==run and x["path"]==WORKFLOW and x["head_branch"]==BRANCH
            and x["event"]=="push" and x["run_attempt"]==1
            and x["repository"]["full_name"]==REPO,"RUN_IDENTITY")
    return x
def receipt(run,name,expected_id=None):
    inf=run_info(run)
    a=api(f"repos/{REPO}/actions/runs/{run}/artifacts?name=cf-r2-{name}&per_page=10")["artifacts"]
    a=[x for x in a if x["name"]=="cf-r2-"+name]
    require(len(a)==1,"ARTIFACT_UNIQUE_"+name); a=a[0]
    require(not a["expired"] and a["workflow_run"]["id"]==run and
            a["workflow_run"]["head_sha"]==inf["head_sha"] and
            (expected_id is None or a["id"]==expected_id),"ARTIFACT_ID")
    raw=api(f"repos/{REPO}/actions/artifacts/{a['id']}/zip",True)
    require(len(raw)<=2_000_000 and a["digest"]=="sha256:"+hashlib.sha256(raw).hexdigest(),"ARTIFACT_DIGEST")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        require(z.namelist()==[name+".json"] and z.getinfo(name+".json").file_size<=4_000_000,"ARTIFACT_CONTENT")
        obj=json.loads(z.read(name+".json"))
    require(t.verified(obj) and obj["pilot"]==PILOT and obj["run_id"]==run
            and obj["code_sha256"]==CODE and obj["policy"]==POLICY and
            obj["head_sha"]==inf["head_sha"] and obj["stage"]==name,"RECEIPT_SCOPE")
    return obj,{k:a[k] for k in ("id","name","digest","created_at")}
def common(stage):
    return dict(pilot=PILOT,stage=stage,run_id=RUN,head_sha=os.environ["GITHUB_SHA"],
                code_sha256=CODE,policy=POLICY,training_admission=False,promotion_authority=False,
                authority_delta=0,survive="UNCHANGED_NOT_RUN",maat="UNCHANGED_NOT_RUN")
def window(start,end):
    # Existing bounded complete API readback. Timestamps are explicit UTC.
    ws=[anchor.fetch_window(w,start[:-1],end[:-1]) for w in r1.WORKFLOWS]
    require(all(w["status"]=="READBACK_COMPLETE_API_SCOPE" for w in ws),"SOURCE_INCOMPLETE")
    return ws
def snapshot(cutoff,start=HISTORY):
    ws=window(start,cutoff)
    result=[]
    for w in ws:
        rows=[]
        for r in w["rows"]:
            known=anchor.eligible(r) and ts(r["updated_at"])<=ts(cutoff)
            # Retain actual starts, but never expose a not-yet-known outcome
            # or a later API updated_at to the forecaster.
            rows.append(r if known else {**r,"status":None,"conclusion":None,
                        "updated_at":None,"wall_seconds":None,"run_attempt":None})
        result.append(dict(workflow=w["workflow"],rows=rows,reported_count=w["reported_count"],
                           page_sha256=w["page_sha256"]))
    return result
def eligible(rows):
    return r1.chron_order([r for r in rows if anchor.eligible(r)])
def plan(wf,method,p,issued,cutoff,start,end):
    return tc.freeze_prospective_prediction(f"{PILOT}:{wf}:{start}:{method}",
        issued_at=issued,data_cutoff=cutoff,target_window_start=start,
        target_window_end=end,probability=p,model_sha256=CODE)
def make_initial(source,cutoff,issued):
    res=[]
    for w in source:
        wf=w["workflow"]; prior=eligible(w["rows"])
        require(len(prior)>=3,"INITIAL_SUPPORT_"+wf)
        probabilities={"frozen":r1.prob(prior[-12:]),"rolling":r1.prob(prior[-12:]),
                       "short":r1.prob(prior[-3:])}
        res.append(dict(workflow=wf,history_ids=[r["id"] for r in prior[-12:]],
            probabilities=probabilities,
            calibration={k:plan(wf,k,v,issued,cutoff,CAL_START,CAL_END) for k,v in probabilities.items()},
            original=plan(wf,"original",probabilities["frozen"],issued,cutoff,TARGET_START,TARGET_END)))
    return res
def timing(roosters,wf,rows,cutoff):
    require(rows,"ROOSTERS_NO_STARTS")
    packet={"workflow_runs":[{"id":r["id"],"name":wf,"head_sha":r["head_sha"],
       "created_at":r["created_at"],"status":r["status"],"conclusion":r["conclusion"],
       "html_url":f"https://github.com/{REPO}/actions/runs/{r['id']}"} for r in rows]}
    e=roosters.analyze(packet,t.digest(packet))
    require(not e["rejected"] and e["r8_admission"]=="HOLD" and
            not e["model_training"] and not e["juxtapose_activation"],"ROOSTERS_BOUNDARY")
    obs=e["observations"]; gap=obs[-1]["seconds_since_previous_start"]
    older=[x["seconds_since_previous_start"] for x in obs[:-1]
           if x["seconds_since_previous_start"] is not None and x["seconds_since_previous_start"]>0][-8:]
    centre=median(older) if len(older)>=4 else None
    silence=(ts(cutoff)-ts(rows[-1]["created_at"])).total_seconds()
    stale=bool(centre and ((gap is not None and (gap<centre/2 or gap>centre*2)) or silence>centre*2))
    return dict(last_start=rows[-1]["created_at"],gap_seconds=gap,prior_gap_median=centre,
                elapsed_since_last_start=silence,timing_shift=stale,roosters_sha256=t.digest(e))
def replay_revision(initial,source,cutoff,issued):
    roosters=r1.pinned_module("cf_r2_roosters",r1.ROOSTERS); aura=r1.pinned_module("cf_r2_aura",r1.AURA)
    mode=r1.search_mode(0.,0); require(mode=="COLD_JUXTAPOSE_FULL","JUXTAPOSE_BOUNDARY")
    rows=[]
    for w,first in zip(source,initial["forecasts"]):
        wf=w["workflow"]; require(wf==first["workflow"],"WORKFLOW_ORDER")
        prior=eligible(w["rows"]); require(len(prior)>=3,"REVISION_SUPPORT")
        p={"frozen":first["original"]["probability"],"rolling":r1.prob(prior[-12:]),
           "short":r1.prob(prior[-3:])}
        settled=[x for x in prior if ts(CAL_START)<=ts(x["created_at"])<ts(CAL_END)
                  and ts(x["updated_at"])<=ts(cutoff)][-12:]
        losses={k:mean((first["calibration"][k]["probability"]-int(r["conclusion"]=="success"))**2
                           for r in settled) for k in METHODS} if settled else {}
        gap=timing(roosters,wf,w["rows"],cutoff)
        rate=abs(p["short"]-p["frozen"])>=.20; stale=gap["timing_shift"] or rate
        chosen="frozen"; reason="KEEP_FROZEN"; advice=None
        if stale:
            reason="HOLD_SETTLED_SUPPORT"
            if len(settled)>=6:
                best=min(METHODS,key=lambda k:(losses[k],METHODS.index(k)))
                reason="HOLD_NO_PRIOR_GAIN"
                if best!="frozen" and losses[best]+.01<=losses["frozen"]:
                    advice=aura.propose((.5,.5),[aura.Question("observe_next_outcome",(p["frozen"],p[best]))],budget=0)
                    require(not advice["training_authorized"] and not advice["generation_promotion_authorized"]
                            and not advice["evidence_authority"],"AURA_BOUNDARY")
                    reason="HOLD_NO_INFORMATION_GAIN"
                    if advice["selected"] is not None:
                        chosen=best; reason="STALE_RECOMPUTE_ADVISORY"
        rows.append(dict(workflow=wf,probabilities=p,previous_brier=losses,choice=chosen,
            reason=reason,stale_signal=stale,rate_shift=rate,roosters=gap,aura_advice=advice,
            juxtapose_mode=mode,history_ids=[r["id"] for r in prior[-12:]],
            settled_feedback_ids=[r["id"] for r in settled],
            plans={k:plan(wf,k,v,issued,cutoff,TARGET_START,TARGET_END) for k,v in p.items()},
            selected=plan(wf,"adaptive",p[chosen],issued,cutoff,TARGET_START,TARGET_END)))
    return rows
def initial():
    marker("initial"); cutoff=now()
    require(ts(cutoff)<ts(CAL_START)-dt.timedelta(minutes=15),"INITIAL_TOO_LATE")
    source=snapshot(cutoff); issued=now()
    require(ts(issued)<ts(CAL_START)-dt.timedelta(minutes=10),"INITIAL_TOO_LATE")
    save("initial",{**common("initial"),"cutoff":cutoff,"issued":issued,"source":source,
                    "forecasts":make_initial(source,cutoff,issued)})
def load_initial(m):
    i,meta=receipt(m["initial_run"],"initial",m["initial_artifact"])
    require(ts(i["issued"])<=ts(meta["created_at"])<ts(CAL_START)-dt.timedelta(minutes=5),"INITIAL_PRECOMMIT")
    require(make_initial(i["source"],i["cutoff"],i["issued"])==i["forecasts"],"INITIAL_REPLAY")
    return i,meta
def revise():
    m=marker("revise"); i,im=load_initial(m); cutoff=now()
    require(ts(CAL_END)<=ts(cutoff)<ts(REVISE_LATEST),"REVISION_TIME")
    source=snapshot(cutoff); issued=now()
    require(ts(issued)<ts(REVISE_LATEST),"REVISION_LATE")
    rows=replay_revision(i,source,cutoff,issued)
    save("revision",{**common("revision"),"initial_sha256":i["sha256"],"initial_artifact":im,
         "cutoff":cutoff,"issued":issued,"source":source,"forecasts":rows})
def load_revision(m,i,im):
    r,rm=receipt(m["revision_run"],"revision",m["revision_artifact"])
    require(r["initial_sha256"]==i["sha256"] and r["initial_artifact"]==im and
            ts(CAL_END)<=ts(r["cutoff"])<=ts(r["issued"])<=ts(rm["created_at"])<ts(REVISE_LATEST)
            and ts(im["created_at"])<ts(r["issued"]),"REVISION_PRECOMMIT")
    require(replay_revision(i,r["source"],r["cutoff"],r["issued"])==r["forecasts"],"REVISION_REPLAY")
    return r,rm
def observe():
    m=marker("score"); require(ts(LABEL_CUTOFF)<=ts(now())<ts(SCORE_LATEST),"WITNESS_TIME")
    # Witness never downloads either forecast. Independent evaluator alone
    # reads the sealed plans and verifies their pre-window platform timestamps.
    w=window(TARGET_START,TARGET_END)
    save("witness",{**common("witness"),"observed":now(),"windows":w,"initial_artifact_id":m["initial_artifact"],"revision_artifact_id":m["revision_artifact"]})
def evaluate():
    m=marker("evaluate"); i,im=load_initial(m); r,rm=load_revision(m,i,im)
    w,wm=receipt(RUN,"witness")
    require(ts(LABEL_CUTOFF)<=ts(w["observed"])<=ts(wm["created_at"])<ts(SCORE_LATEST)
            and w["initial_artifact_id"]==im["id"] and w["revision_artifact_id"]==rm["id"],"WITNESS_SCOPE")
    fresh=window(TARGET_START,TARGET_END)
    require([(x["workflow"],x["rows"],x["reported_count"]) for x in fresh]==
            [(x["workflow"],x["rows"],x["reported_count"]) for x in w["windows"]],"READBACK_CHANGED")
    results=[]; skipped=[]; decisions=[]
    finalized=now()
    for fw,init,rev in zip(fresh,i["forecasts"],r["forecasts"]):
        wf=fw["workflow"]; require(wf==init["workflow"]==rev["workflow"],"SCORE_WORKFLOW")
        for row in fw["rows"]:
            require(ts(rm["created_at"])<ts(row["created_at"]),"TARGET_ALREADY_STARTED")
            if not anchor.eligible(row) or ts(row["updated_at"])>ts(LABEL_CUTOFF):
                skipped.append(dict(workflow=wf,id=row["id"],status=row["status"],
                                    conclusion=row["conclusion"],attempt=row["run_attempt"],updated_at=row["updated_at"]));continue
            y=int(row["conclusion"]=="success")
            plans={"frozen":init["original"],"rolling":rev["plans"]["rolling"],
                   "short":rev["plans"]["short"],"adaptive":rev["selected"]}
            scored={k:tc.score_prospective_prediction(p,outcome=y,finalized_at=finalized,
                           target_event=anchor.event(row,wf) if y else None) for k,p in plans.items()}
            results.append(dict(workflow=wf,id=row["id"],actual=y,created_at=row["created_at"],
                known_at=row["updated_at"],choice=rev["choice"],stale_signal=rev["stale_signal"],
                lead_seconds=(ts(row["created_at"])-ts(rm["created_at"])).total_seconds(),
                loss={k:s["brier_score"] for k,s in scored.items()},score_receipts=scored))
        own=[x for x in results if x["workflow"]==wf]
        decisions.append(dict(workflow=wf,choice=rev["choice"],reason=rev["reason"],stale_signal=rev["stale_signal"],
                              n=len(own),scores={k:mean(x["loss"][k] for x in own)
                              for k in (*METHODS,"adaptive")} if own else {},
                              confirmed_staleness=bool(own and mean(x["loss"]["adaptive"] for x in own)<mean(x["loss"]["frozen"] for x in own))))
    scores={k:mean(x["loss"][k] for x in results) for k in (*METHODS,"adaptive")} if results else {}
    changed=[x for x in results if x["choice"]!="frozen"]
    status="HOLD_SUPPORT" if len(results)<20 or len(changed)<6 else (
      "SHADOW_GAIN_OBSERVED_NOT_ADMITTED" if scores["adaptive"]<min(scores[k] for k in METHODS) else "NO_INCREMENTAL_GAIN")
    result=save("result",{**common("result"),"status":status,"source_readback_verified":True,
      "initial_artifact":im,"revision_artifact":rm,"witness_artifact":wm,
      "initial_sha256":i["sha256"],"revision_sha256":r["sha256"],"witness_sha256":w["sha256"],
      "n_scored":len(results),"n_changed_cases":len(changed),"n_decisions":len(decisions),
      "n_changed_decisions":sum(x["choice"]!="frozen" for x in decisions),"scores":scores,
      "decisions":decisions,"unscorable":skipped,"scored":results,
      "scope":"prospective common conditional probability per workflow; correlated cases, descriptive pilot only",
      "physical_observer_effect_tested":False,"native_model_inference":False})
    print("COUNTERFORECAST_R2_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("scored","unscorable")},sort_keys=True))
if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    {"initial":initial,"revise":revise,"score":observe,"evaluate":evaluate}[sys.argv[1]]()

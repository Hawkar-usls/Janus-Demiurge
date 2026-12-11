"""TACHYON R3.7: prospective operational baselines, never a production model.
Forecasts are sealed before future run creation. A separate workflow reads
platform timestamps and outcomes. No dispatch, external AI or weight changes.
"""
import datetime as dt
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path
from tools.tachyon_organic_observation_r36 import read, file
from janus_model.extensions import temporal_address as t
from janus_model.extensions.tachyon_memory_value import organic_workflow_baseline_r37 as baseline

CORE="Hawkar-usls/Janus-Demiurge"
TARGETS=("janus-native-model.yml","janus-demiurge-conductor.yml","janus-research-spine.yml",
         "janus-rex-lifecycle.yml","janus-outcome-learning.yml")
FORECAST_WF="tachyon-organic-forecast-r37.yml"
SCHEMA="janus.tachyon.organic.forecast.r37.v1"
HORIZON=6*3600
UTC=dt.timezone.utc

def now():return dt.datetime.now(UTC)
def stamp(s):return dt.datetime.fromisoformat(s.replace("Z","+00:00"))
def iso(x):return x.isoformat(timespec="seconds").replace("+00:00","Z")
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def run_url(wf):return f"repos/{CORE}/actions/workflows/{wf}/runs"
def duration(r):
    try:
        x=(stamp(r["updated_at"])-stamp(r["run_started_at"])).total_seconds()
        return x if 0<=x<=86400 else None
    except (KeyError,TypeError,ValueError):return None

def completed_history(wf,cutoff):
    d=read(run_url(wf)+"?branch=main&status=completed&per_page=20")
    rows=[]
    for r in d["workflow_runs"]:
        if (r.get("head_branch")=="main" and r.get("run_attempt")==1
            and r.get("status")=="completed" and r.get("conclusion") in ("success","failure")
            and stamp(r["updated_at"])<cutoff):
            rows.append({"id":r["id"],"head_sha":r["head_sha"],"conclusion":r["conclusion"],
                         "updated_at":r["updated_at"],"wall_seconds":duration(r)})
    return rows

def anchor_history(head,cutoff):
    state=file(CORE,"janus_model/state/JANUS_MODEL_STATE.json",head)
    hist=[]
    for h in state.get("history",[])[-12:]:
        try:
            ident=str(h["run_id"])
            if not ident.isdigit():continue
            run=read(f"repos/{CORE}/actions/runs/{ident}")
            if (run.get("run_attempt")!=1 or run.get("head_branch")!="main" or run.get("status")!="completed"
                or run.get("conclusion")!="success" or stamp(run["updated_at"])>=cutoff):continue
            receipt=file(CORE,f"janus_model/receipts/training-{ident}.json",head)
            a,b=receipt.get("incumbent_anchor_eval_loss"),receipt.get("candidate_anchor_eval_loss")
            if (receipt.get("schema")!="janus.model.training_receipt.v2" or receipt.get("source_commit")!=h.get("source_commit")
                or receipt.get("status") not in ("PROMOTED","REJECTED") or not finite(a) or not finite(b)
                or not re.fullmatch(r"[a-f0-9]{64}",str(receipt.get("anchor_sha256","")))):continue
            hist.append({"run_id":ident,"anchor_sha256":receipt["anchor_sha256"],"delta":b-a,
                         "receipt_sha256":t.digest(receipt)})
        except Exception:continue
    return hist
def freeze():
    cutoff=now()
    head=read(f"repos/{CORE}/commits/main")["sha"]
    targets=[]
    for wf in TARGETS:
        try:rows=completed_history(wf,cutoff)
        except Exception:rows=[]
        targets.append({"workflow":wf,"history":rows,"baseline":baseline(rows)})
    hist=anchor_history(head,cutoff)
    anchor=hist[-1]["anchor_sha256"] if hist else None
    hist=[r for r in hist if r["anchor_sha256"]==anchor]
    return t.seal({"schema":SCHEMA,"producer_run":os.environ["GITHUB_RUN_ID"],
        "producer_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"producer_sha":os.environ["GITHUB_SHA"],
        "observed_before_utc":iso(cutoff),"state_head":head,"horizon_seconds":HORIZON,
        "method":"LAPLACE_FREQUENCY_AND_MEDIAN_NOT_NEURAL","targets":targets,
        "anchor":{"anchor_sha256":anchor,"history":hist,
                  "p_candidate_anchor_regression":(sum(r["delta"]>0 for r in hist)+1)/(len(hist)+2) if len(hist)>=3 else None,
                  "median_delta":statistics.median([r["delta"] for r in hist]) if len(hist)>=3 else None},
        "unavailable":{"cpu_ram":"NO_MATCHED_FUTURE_VM_MEASUREMENT","knowledge_utility":"NO_PAIRED_CAUSAL_EXAM",
                       "organ_failure":"WORKFLOW_FAILURE_PROXY_ONLY","cycle_success":"WORKFLOW_SUCCESS_PROXY_ONLY"},
        "training_admission":False,"production_authority":False,"authority_delta":0,"gs_delta":0})

def load_forecast(run):
    import tempfile,zipfile,hashlib,io
    rid=run["id"];attempt=run["run_attempt"]
    if attempt!=1 or run.get("conclusion")!="success" or run.get("head_branch")!="main":return None
    name=f"tachyon-forecast-r37-{rid}-{attempt}"
    a=read(f"repos/{CORE}/actions/runs/{rid}/artifacts?name={name}&per_page=10")["artifacts"]
    a=[x for x in a if x.get("name")==name and not x.get("expired")]
    if len(a)!=1:return None
    a=a[0]
    if not 0<a.get("size_in_bytes",0)<=262144:return None
    p=subprocess.run(["gh","api",f"repos/{CORE}/actions/artifacts/{a['id']}/zip"],capture_output=True,timeout=30)
    if p.returncode or len(p.stdout)>262144:return None
    if a.get("digest") and a["digest"]!="sha256:"+hashlib.sha256(p.stdout).hexdigest():return None
    with zipfile.ZipFile(io.BytesIO(p.stdout)) as z:
        fs=z.infolist()
        if len(fs)!=1 or fs[0].filename!="forecast.json" or fs[0].file_size>524288:return None
        f=json.loads(z.read(fs[0]))
    if (not t.verified(f) or f.get("schema")!=SCHEMA or f.get("producer_run")!=str(rid)
        or f.get("producer_attempt")!=str(attempt) or f.get("producer_sha")!=run["head_sha"]
        or f.get("authority_delta")!=0 or f.get("training_admission") is not False
        or f.get("horizon_seconds")!=HORIZON or [x["workflow"] for x in f["targets"]]!=list(TARGETS)):return None
    created=stamp(a["created_at"]); ended=stamp(run["updated_at"])
    cutoff=stamp(f["observed_before_utc"])
    if not stamp(run["created_at"])<=cutoff<=created<=ended:return None
    for item in f["targets"]:
        if baseline(item["history"])!=item["baseline"] or any(stamp(r["updated_at"])>=cutoff for r in item["history"]):return None
    # Strictly after server-recorded completion plus a one-minute guard.
    return f,a,max(created,ended)+dt.timedelta(seconds=60)

def outcome(wf,start,end):
    # Query an entire closed selection window; refuse truncated or ambiguous data.
    if now()<end:return None,"WINDOW_OPEN"
    period=iso(start)+".."+iso(end)
    d=read(run_url(wf)+f"?branch=main&created={period}&per_page=100")
    rows=d["workflow_runs"]
    if d["total_count"]>len(rows):return None,"PARTIAL"
    rows=[r for r in rows if r.get("head_branch")=="main" and start<stamp(r["created_at"])<=end]
    if not rows:return None,"NO_ELIGIBLE_RUN"
    rows.sort(key=lambda r:(r["created_at"],r["id"]))
    if len(rows)>1 and rows[0]["created_at"]==rows[1]["created_at"]:return None,"AMBIGUOUS_FIRST_RUN"
    r=rows[0]
    if r.get("status")!="completed":return None,"FIRST_RUN_PENDING"
    if r.get("run_attempt")!=1 or r.get("conclusion") not in ("success","failure"):return None,"FIRST_RUN_NOT_SCORABLE"
    return r,"RESOLVED"
def resolve(f,a,start):
    end=start+dt.timedelta(seconds=HORIZON)
    head=read(f"repos/{CORE}/commits/main")["sha"]
    rows=[]
    for x in f["targets"]:
        wf=x["workflow"];b=x["baseline"]
        try:r,status=outcome(wf,start,end)
        except Exception:r,status=None,"SOURCE_UNKNOWN"
        row={"workflow":wf,"status":status,"outcome_run_id":None,"brier":None,"constant_half_brier":None,"wall_absolute_error":None}
        if r:
            y=int(r["conclusion"]=="success");p=b["p_workflow_success"];actual=duration(r)
            row.update(outcome_run_id=r["id"],outcome_head=r["head_sha"],outcome_created_at=r["created_at"],
                outcome_updated_at=r["updated_at"],actual_success=y,p_success=p,
                brier=(p-y)**2 if p is not None else None,constant_half_brier=.25,
                actual_wall_seconds=actual,wall_absolute_error=abs(actual-b["wall_seconds"]) if actual is not None and b["wall_seconds"] is not None else None)
            if wf=="janus-native-model.yml" and y:
                try:
                    q=file(CORE,f"janus_model/receipts/training-{r['id']}.json",head)
                    # The native workflow checks out an authoritative head and
                    # corpus source_commit is a distinct identity from event SHA.
                    # Require the committed run-specific lineage entry as well.
                    state=file(CORE,"janus_model/state/JANUS_MODEL_STATE.json",head)
                    matches=[h for h in state.get("history",[]) if str(h.get("run_id"))==str(r["id"])]
                    if len(matches)!=1:raise ValueError("missing lineage")
                    h=matches[0]
                    if (q.get("schema")!="janus.model.training_receipt.v2" or q.get("source_commit")!=h.get("source_commit")
                        or q.get("source_digest")!=h.get("source_digest") or q.get("status")!=h.get("status")
                        or any(q.get(k)!=h.get(k) for k in ("incumbent_anchor_eval_loss","candidate_anchor_eval_loss"))
                        or q.get("anchor_sha256")!=f["anchor"]["anchor_sha256"] or q.get("status") not in ("PROMOTED","REJECTED")):raise ValueError("anchor scope")
                    x0,x1=q["incumbent_anchor_eval_loss"],q["candidate_anchor_eval_loss"]
                    if not finite(x0) or not finite(x1):raise ValueError("anchor loss")
                    d=x1-x0;ap=f["anchor"]["p_candidate_anchor_regression"];md=f["anchor"]["median_delta"]
                    row["anchor"]={"receipt_sha256":t.digest(q),"state_head":head,"corpus_source_commit":q["source_commit"],"actual_delta":d,
                        "brier":(ap-int(d>0))**2 if ap is not None else None,"absolute_error":abs(md-d) if md is not None else None}
                except Exception:row["anchor"]={"status":"HOLD_RECEIPT_OR_IDENTITY"}
        rows.append(row)
    return t.seal({"schema":"janus.tachyon.organic.feedback.r37.v1","forecast_sha256":f["sha256"],
        "forecast_artifact_id":a["id"],"forecast_artifact_created_at":a["created_at"],
        "eligible_after_utc":iso(start),"window_end_utc":iso(end),"resolved_utc":iso(now()),
        "resolver_run":os.environ["GITHUB_RUN_ID"],"rows":rows,"chronology":"GITHUB_PLATFORM_METADATA",
        "independent_critic_attested":False,"training_admission":False,"authority_delta":0,"gs_delta":0})
def main():
    root=Path(os.environ["RUNNER_TEMP"])/"tachyon-r37";root.mkdir(exist_ok=True)
    import sys
    if sys.argv[1]=="freeze":
        f=freeze()
        (root/"forecast.json").write_text(json.dumps(f,sort_keys=True,allow_nan=False)+"\n")
        print("R37_FROZEN",json.dumps({"sha256":f["sha256"],"targets":[{"workflow":x["workflow"],"n":len(x["history"]),**x["baseline"]} for x in f["targets"]],"anchor":{k:v for k,v in f["anchor"].items() if k!="history"},"anchor_n":len(f["anchor"]["history"])}))
    else:
        runs=read(run_url(FORECAST_WF)+"?branch=main&status=completed&per_page=24")["workflow_runs"]
        records=[];pending=0;verified=[];readback_gaps=[]
        for run in runs:
            if run.get("conclusion")!="success":continue
            try:
                bundle=load_forecast(run)
                if not bundle:
                    readback_gaps.append(run["id"]);continue
                f,a,start=bundle
                verified.append({"producer_run":run["id"],"artifact_id":a["id"],"forecast_sha256":f["sha256"],"eligible_after_utc":iso(start),"window_end_utc":iso(start+dt.timedelta(seconds=HORIZON))})
                if now()<start+dt.timedelta(seconds=HORIZON):pending+=1
                else:records.append(resolve(f,a,start))
            except Exception:readback_gaps.append(run["id"])
            if len(records)>=4 or len(verified)>=12:break
        (root/"feedback.json").write_text(json.dumps({"schema":"janus.tachyon.organic.feedback.batch.r37.v1","verified":verified,"readback_gaps":readback_gaps,"records":records},sort_keys=True,allow_nan=False)+"\n")
        print("R37_FEEDBACK",json.dumps({"forecasts_checked":len(records),"verified_precommitments":verified,"readback_gaps":readback_gaps,"pending_window":pending,
            "resolved_rows":sum(r["status"]=="RESOLVED" for d in records for r in d["rows"]),"training_admission":False}))
if __name__=="__main__":main()

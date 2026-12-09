"""BELL R1.7 read-only prospective failure risk on real workflow metadata."""
import argparse, hashlib, json, math, os, pathlib, subprocess
from datetime import datetime, timezone
from janus_model.extensions import temporal_address as nimb
from tools.conductor_organism_observation import gh_read
from tools.beacon_external_receiver import seal, check
from daddy_keymaster import broker
ROOT="Hawkar-usls/Janus-Demiurge"
WORKFLOW="janus-research-spine.yml"
SIM="3eef9b178f03802458de70fc3cd4d65d9d451c80"
TERMINAL={"success":0,"failure":1,"timed_out":1}
def req(v,why):
    if not v: raise ValueError(why)
def epoch(v):
    return datetime.fromisoformat(v.replace("Z","+00:00")).timestamp()
def history():
    out={}
    for page in (1,2,3):
        z=gh_read(f"repos/{ROOT}/actions/workflows/{WORKFLOW}/runs?branch=main&per_page=100&page={page}")
        req(isinstance(z,dict) and isinstance(z.get("workflow_runs"),list),"HISTORY_UNKNOWN")
        for row in z["workflow_runs"]:
            req(row.get("head_branch")=="main" and row.get("path")==".github/workflows/"+WORKFLOW,"SOURCE_SCOPE")
            if row["id"] in out:raise ValueError("PAGINATION_MOVED")
            out[row["id"]]={k:row.get(k) for k in ("id","created_at","updated_at","status","conclusion","event","run_attempt","head_sha")}
        if len(z["workflow_runs"])<100:break
    return sorted(out.values(),key=lambda x:(epoch(x["created_at"]),x["id"]))
def features(rows,t):
    past=[x for x in rows if x["status"]=="completed" and x["conclusion"] in TERMINAL
          and x["run_attempt"]==1 and epoch(x["created_at"])<t and epoch(x["updated_at"])<t]
    if len(past)<5:return None
    last=past[-5:]; tail=past[-20:]
    rate=lambda s:sum(TERMINAL[x["conclusion"]] for x in s)/len(s)
    avg=lambda s:sum(min(1800,max(0,epoch(x["updated_at"])-epoch(x["created_at"]))) for x in s)/len(s)/1800
    return [rate(last),rate(tail),avg(last),min(7200,t-epoch(last[-1]["updated_at"]))/7200,TERMINAL[last[-1]["conclusion"]]]
def examples(rows,cutoff):
    result=[]
    for x in rows:
        t=epoch(x["created_at"])
        if x["status"]!="completed" or x["conclusion"] not in TERMINAL or x["run_attempt"]!=1 or epoch(x["updated_at"])>=cutoff:continue
        f=features(rows,t)
        if f is not None:result.append({"id":x["id"],"t":t,"updated":epoch(x["updated_at"]),"x":f,"y":TERMINAL[x["conclusion"]]})
    return result
def stats(rows,p):
    if not rows:return None
    return {"n":len(rows),"failures":sum(x["y"] for x in rows),
       "brier":sum((v-x["y"])**2 for x,v in zip(rows,p))/len(rows),
       "false_negative":sum(x["y"]==1 and v<.5 for x,v in zip(rows,p)),
       "false_positive":sum(x["y"]==0 and v>=.5 for x,v in zip(rows,p))}
def main():
    a=argparse.ArgumentParser();a.add_argument("--out",type=pathlib.Path,required=True);a.add_argument("--simptomat",type=pathlib.Path,required=True);v=a.parse_args()
    v.out.mkdir(parents=True,exist_ok=True)
    policy=broker.check_policy(broker.load(pathlib.Path("daddy_keymaster/POLICY.json")))
    req(policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True,"KEY")
    # Freeze observation time before reading; only completed outcomes strictly before it enter training.
    cutoff=datetime.now(timezone.utc).timestamp()
    rows=history(); data=examples(rows,cutoff)
    boundary=data[int(len(data)*.7)]["t"] if len(data)>=10 else cutoff
    train=[x for x in data if x["t"]<boundary and x["updated"]<boundary]
    test=[x for x in data if x["t"]>=boundary]
    f=features(rows,cutoff)
    base=sum(x["y"] for x in train)/len(train) if train else None
    report={"schema":"janus.bell.r17.predictive_immunity.v1","workflow":WORKFLOW,
      "issued_epoch":cutoff,"observed_run_ids":[x["id"] for x in rows],"history_sha256":nimb.digest(rows),
      "examples":len(data),"train":len(train),"test":len(test),"feature_names":["recent5_failure_fraction","recent20_failure_fraction","recent5_runtime_fraction","gap_since_last_completion","previous_failure"],
      "target":"first future main workflow run attempt 1 created strictly after forecast publication; success vs failure/timed_out",
      "training_executed":False,"forecast":None,"status":"HOLD_INSUFFICIENT_REAL_DATA",
      "authority_delta":0,"dispatch_authorized":False,"production_admitted":False,"paid_calls":0,"gs_delta":0,
      "autodidact":"TASK_SPECIFIC_TRAINING_ADAPTER_NOT_ORIGINAL_ORGAN"}
    if len(train)>=50 and len(test)>=12 and sum(x["y"] for x in train)>=3 and sum(1-x["y"] for x in train)>=3 and f is not None:
        import numpy as np
        from tachyon_engine import TachyonEngine
        # Original MLP trainer, explicit domain adapter. No historical pickle loaded.
        engine=TachyonEngine.__new__(TachyonEngine)
        engine.dataset=[(np.asarray(x["x"],dtype=float),np.asarray([x["y"]]*4,dtype=float)) for x in train]
        engine.model_path=str(v.out/"local-only-tachyon.pkl");engine.trained=False;engine.model=None
        req(engine.train() is True,"TACHYON_TRAIN")
        def pred(features):
            z=float(engine.model.predict(np.asarray([features],dtype=float))[0][0])
            req(math.isfinite(z),"NONFINITE")
            return min(1.,max(0.,z))
        predictions=[pred(x["x"]) for x in test]
        model_metrics=stats(test,predictions);baseline=stats(test,[base]*len(test));persistence=stats(test,[x["x"][4] for x in test])
        # Export numerical weights only; no external pickle deserialization.
        weights=[{"coefs":[a.tolist() for a in m.coefs_],"intercepts":[a.tolist() for a in m.intercepts_]} for m in engine.model.estimators_]
        (v.out/"weights.json").write_bytes(nimb.canonical(weights)+b"\n")
        pathlib.Path(engine.model_path).unlink()
        # Original Simptomat uncertainty routine, mathematical interval only.
        code="import json,sys;from tools.temporal_awareness_r2 import wilson_interval;print(json.dumps(wilson_interval(int(sys.argv[1]),int(sys.argv[2]))))"
        interval=json.loads(subprocess.check_output(["python3","-c",code,str(sum(x["y"] for x in train)),str(len(train))],cwd=v.simptomat,text=True,timeout=30))
        qualified=(model_metrics["brier"]<min(baseline["brier"],persistence["brier"]) and model_metrics["false_negative"]<=min(baseline["false_negative"],persistence["false_negative"]) and model_metrics["failures"]>=2)
        report.update(training_executed=True,weights_sha256=hashlib.sha256((v.out/"weights.json").read_bytes()).hexdigest(),
          tachyon_source_sha256=hashlib.sha256(pathlib.Path("tachyon_engine.py").read_bytes()).hexdigest(),
          retrospective={"model":model_metrics,"frequency_baseline":baseline,"persistence_baseline":persistence,"qualified":qualified},
          simptomat={"source_commit":SIM,"routine":"wilson_interval","historical_fraction_interval":interval,"independence_unverified":True,"clinical":False},
          forecast={"risk_score_uncalibrated":pred(f),"frequency_baseline":base,"persistence_baseline":f[4],"features":f,"use":"SHADOW_ONLY"},
          status="PROSPECTIVE_FORECAST_SHADOW" if qualified else "HOLD_RETROSPECTIVE_GATE_FORECAST_SHADOW")
    journal=nimb.Ledger()
    parent=journal.append("GENESIS","bell-r17-real-history",{"parents":[],"checkpoint_sha256":nimb.digest(data),"evidence_sha256":report["history_sha256"],"outcome":"OBSERVED"})
    if report["forecast"] is not None:
        journal.append("FORECAST","bell-r17-next-run-risk",{"anchor":parent["id"],"target":"bell-r17-next-run-outcome","predicted_sha256":nimb.digest(report["forecast"]),"confidence_ppm":0})
    report["nimb_journal"]=journal.document()
    result=seal(report);check(result)
    (v.out/"forecast.json").write_bytes(nimb.canonical(result)+b"\n")
    print("BELL_R17_FORECAST",json.dumps({k:report[k] for k in ("status","examples","train","test","training_executed","forecast","authority_delta")},sort_keys=True))
if __name__=="__main__":main()

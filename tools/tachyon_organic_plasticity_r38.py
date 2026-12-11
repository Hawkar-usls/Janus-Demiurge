"""R3.8: prospective residual learning from independently reread R3.7 outcomes."""
import datetime as dt
import hashlib,io,json,os,subprocess,sys,zipfile
from pathlib import Path
from tools import tachyon_organic_forecast_r37 as r37
from janus_model.extensions import temporal_address as t
from janus_model.extensions import tachyon_organic_plasticity as model

CORE=r37.CORE
REF_RUN=48863278591
REF_ART=16564091151
REF_SHA="45c33634c5028be8c120e39b98b1902d96ca2a172d39ce899fc40c81624bd7aa"
FEEDBACK="tachyon-organic-feedback-r37.yml"
SHADOW="tachyon-organic-plasticity-r38.yml"

def run(id):
    return r37.read(f"repos/{CORE}/actions/runs/{id}")
def history(wf,n):
    return r37.read(r37.run_url(wf)+f"?branch=main&status=completed&per_page={n}")["workflow_runs"]
def download(r,prefix,filename):
    if r.get("conclusion")!="success" or r.get("head_branch")!="main" or r.get("run_attempt")!=1:return None
    name=f"{prefix}-{r['id']}-1"
    a=r37.read(f"repos/{CORE}/actions/runs/{r['id']}/artifacts?name={name}&per_page=10")["artifacts"]
    a=[x for x in a if x.get("name")==name and not x.get("expired")]
    if len(a)!=1:return None
    a=a[0]
    if not 0<a.get("size_in_bytes",0)<=524288:return None
    p=subprocess.run(["gh","api",f"repos/{CORE}/actions/artifacts/{a['id']}/zip"],capture_output=True,timeout=25)
    if p.returncode or len(p.stdout)>524288 or a.get("digest")!="sha256:"+hashlib.sha256(p.stdout).hexdigest():return None
    with zipfile.ZipFile(io.BytesIO(p.stdout)) as z:
        fs=z.infolist()
        if len(fs)!=1 or fs[0].filename!=filename or fs[0].file_size>2_000_000:return None
        d=json.loads(z.read(fs[0]))
    if not r37.stamp(r["created_at"])<=r37.stamp(a["created_at"])<=r37.stamp(r["updated_at"]):return None
    return d,a

def reference():
    f,a,_=r37.load_forecast(run(REF_RUN))
    if f["sha256"]!=REF_SHA or a["id"]!=REF_ART:raise ValueError("REFERENCE_DRIFT")
    return f

def evidence(cutoff):
    groups={};gaps=[];witnesses=[]
    for w in reversed(history(FEEDBACK,12)):
        if r37.stamp(w["updated_at"])>=cutoff or w.get("conclusion")!="success":continue
        try:
            d,a=download(w,"tachyon-feedback-r37","feedback.json")
            if d.get("schema")!="janus.tachyon.organic.feedback.batch.r37.v1":raise ValueError("SCHEMA")
            witnesses.append({"run":w["id"],"artifact":a["id"],"records":len(d["records"])})
            pins={v["forecast_sha256"]:v for v in d["verified"]}
            for rec in d["records"]:
                if (not t.verified(rec) or rec.get("schema")!="janus.tachyon.organic.feedback.r37.v1"
                    or rec.get("resolver_run")!=str(w["id"]) or rec.get("authority_delta")!=0
                    or rec.get("training_admission") is not False):continue
                pin=pins.get(rec["forecast_sha256"])
                if not pin or rec["forecast_artifact_id"]!=pin["artifact_id"]:continue
                groups.setdefault(rec["forecast_sha256"],(pin,[]))[1].append((rec,w["id"],a["id"]))
        except Exception:gaps.append(w["id"])
    candidates=[]
    # Bounded batch. Requery actual outcomes; do not trust witness labels alone.
    for key,(pin,records) in list(groups.items())[-12:]:
        try:
            f,a,start=r37.load_forecast(run(pin["producer_run"]))
            end=start+dt.timedelta(seconds=r37.HORIZON)
            if f["sha256"]!=key or a["id"]!=pin["artifact_id"] or end>=cutoff:continue
            for item in f["targets"]:
                wf=item["workflow"];p=item["baseline"]["p_workflow_success"]
                if p is None:continue
                actual,status=r37.outcome(wf,start,end)
                if status!="RESOLVED" or r37.stamp(actual["updated_at"])>=cutoff:continue
                y=int(actual["conclusion"]=="success")
                for rec,wid,aid in records:
                    if (rec["eligible_after_utc"]!=r37.iso(start) or rec["window_end_utc"]!=r37.iso(end)
                        or r37.stamp(rec["resolved_utc"])<max(end,r37.stamp(actual["updated_at"]))):continue
                    match=[r for r in rec["rows"] if r.get("workflow")==wf and r.get("status")=="RESOLVED"
                           and r.get("outcome_run_id")==actual["id"] and r.get("outcome_head")==actual["head_sha"]
                           and r.get("outcome_created_at")==actual["created_at"] and r.get("outcome_updated_at")==actual["updated_at"]
                           and r.get("actual_success")==y and r.get("p_success")==p and r.get("brier")==(p-y)**2]
                    if len(match)!=1:continue
                    candidates.append((start,wf,{"outcome_run_id":actual["id"],"actual_success":y,"p_success":p,
                        "forecast_sha256":key,"forecast_run":pin["producer_run"],"witness_run":wid,
                        "witness_artifact":aid,"outcome_updated_at":actual["updated_at"],"error":y-p}))
                    break
        except Exception:gaps.append(pin["producer_run"])
    samples={wf:[] for wf in r37.TARGETS};seen=set()
    for _,wf,r in sorted(candidates,key=lambda x:(x[0],x[1],x[2]["forecast_run"])):
        k=(wf,r["outcome_run_id"])
        if k in seen:continue
        seen.add(k);samples[wf].append(r)
    return samples,{"witnesses":witnesses,"gaps":gaps,"duplicates_removed":len(candidates)-len(seen)}

def freeze():
    cutoff=r37.now();ref=reference();current=r37.freeze()
    samples,custody=evidence(cutoff)
    rows=[]
    for x,old in zip(current["targets"],ref["targets"]):
        wf=x["workflow"];fit=model.fit(samples[wf]);p=x["baseline"]["p_workflow_success"]
        rows.append({"workflow":wf,"original_p":old["baseline"]["p_workflow_success"],"current_p":p,
            "shadow_p":model.predict(p,fit["bias"]) if p is not None and fit["status"]=="SHADOW_TRAINED" else None,
            "fit":fit,"training_rows":samples[wf]})
    return t.seal({"schema":"janus.tachyon.organic.shadow.r38.v1","producer_run":os.environ["GITHUB_RUN_ID"],
        "producer_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"producer_sha":os.environ["GITHUB_SHA"],
        "cutoff_utc":r37.iso(cutoff),"reference_sha256":ref["sha256"],"current_baseline":current,"custody":custody,
        "targets":rows,"horizon_seconds":r37.HORIZON,"training_admission":False,
        "production_authority":False,"authority_delta":0,"gs_delta":0})


def verify_training_row(row,wf,cutoff,memo):
    """Independent runner reopens exact sealed input artifacts and GitHub outcome."""
    fk=row["forecast_run"];wk=row["witness_run"]
    if fk not in memo["forecast"]:
        memo["forecast"][fk]=r37.load_forecast(run(fk))
    f,a,start=memo["forecast"][fk]
    end=start+dt.timedelta(seconds=r37.HORIZON)
    if f["sha256"]!=row["forecast_sha256"] or end>=cutoff:return False
    target=next(x for x in f["targets"] if x["workflow"]==wf)
    p=target["baseline"]["p_workflow_success"]
    if p!=row["p_success"]:return False
    if wk not in memo["witness"]:
        w=run(wk);memo["witness"][wk]=(w,download(w,"tachyon-feedback-r37","feedback.json"))
    w,(d,wa)=memo["witness"][wk]
    if r37.stamp(w["updated_at"])>=cutoff or wa["id"]!=row["witness_artifact"]:return False
    if d.get("schema")!="janus.tachyon.organic.feedback.batch.r37.v1":return False
    if not any(v["forecast_sha256"]==f["sha256"] and v["artifact_id"]==a["id"] and v["producer_run"]==fk for v in d["verified"]):return False
    k=(fk,wf)
    if k not in memo["outcome"]:memo["outcome"][k]=r37.outcome(wf,start,end)
    actual,status=memo["outcome"][k]
    if status!="RESOLVED" or actual["id"]!=row["outcome_run_id"] or actual["updated_at"]!=row["outcome_updated_at"] or r37.stamp(actual["updated_at"])>=cutoff:return False
    y=int(actual["conclusion"]=="success")
    if y!=row["actual_success"] or row["error"]!=y-p:return False
    for rec in d["records"]:
        if (not t.verified(rec) or rec.get("schema")!="janus.tachyon.organic.feedback.r37.v1"
            or rec.get("resolver_run")!=str(wk) or rec.get("authority_delta")!=0 or rec.get("training_admission") is not False
            or rec.get("forecast_sha256")!=f["sha256"] or rec.get("forecast_artifact_id")!=a["id"]
            or rec.get("eligible_after_utc")!=r37.iso(start) or rec.get("window_end_utc")!=r37.iso(end)
            or not max(end,r37.stamp(actual["updated_at"]))<=r37.stamp(rec["resolved_utc"])<=r37.stamp(wa["created_at"])):continue
        if any(x.get("workflow")==wf and x.get("status")=="RESOLVED" and x.get("outcome_run_id")==actual["id"]
            and x.get("outcome_head")==actual["head_sha"] and x.get("outcome_created_at")==actual["created_at"]
            and x.get("outcome_updated_at")==actual["updated_at"] and x.get("actual_success")==y
            and x.get("p_success")==p and x.get("brier")== (p-y)**2 for x in rec["rows"]):return True
    return False

def validate(d,r,a,ref):
    if (not t.verified(d) or d.get("schema")!="janus.tachyon.organic.shadow.r38.v1"
        or d.get("producer_run")!=str(r["id"]) or d.get("producer_attempt")!="1" or d.get("producer_sha")!=r["head_sha"]
        or d.get("reference_sha256")!=REF_SHA or d.get("horizon_seconds")!=r37.HORIZON
        or d.get("authority_delta")!=0 or d.get("training_admission") is not False or d.get("production_authority") is not False):return False
    cutoff=r37.stamp(d["cutoff_utc"]);cur=d["current_baseline"]
    if (not t.verified(cur) or cur.get("producer_run")!=d["producer_run"] or cur.get("producer_sha")!=d["producer_sha"]
        or not r37.stamp(r["created_at"])<=cutoff<=r37.stamp(cur["observed_before_utc"])<=r37.stamp(a["created_at"])):return False
    if [x["workflow"] for x in d["targets"]]!=list(r37.TARGETS) or [x["workflow"] for x in cur["targets"]]!=list(r37.TARGETS):return False
    memo={"forecast":{},"witness":{},"outcome":{}}
    for x,y,z in zip(d["targets"],cur["targets"],ref["targets"]):
        if (r37.baseline(y["history"])!=y["baseline"] or any(r37.stamp(v["updated_at"])>=r37.stamp(cur["observed_before_utc"]) for v in y["history"])
            or x["original_p"]!=z["baseline"]["p_workflow_success"] or x["current_p"]!=y["baseline"]["p_workflow_success"]):return False
        fit=model.fit(x["training_rows"])
        if fit!=x["fit"] or any(r37.stamp(v["outcome_updated_at"])>=cutoff for v in x["training_rows"]):return False
        if not all(verify_training_row(v,x["workflow"],cutoff,memo) for v in x["training_rows"]):return False
        p=x["current_p"]
        if x["shadow_p"]!=(model.predict(p,fit["bias"]) if p is not None and fit["status"]=="SHADOW_TRAINED" else None):return False
    return True

def score():
    ref=reference();records=[];gaps=[];pending=0;seen=set();verified=[]
    for r in reversed(history(SHADOW,16)):
        if r.get("conclusion")!="success":continue
        try:
            d,a=download(r,"tachyon-shadow-r38","shadow.json")
            if not validate(d,r,a,ref):raise ValueError("BINDING")
            verified.append({"run":r["id"],"artifact":a["id"],"sha":d["sha256"]})
            start=r37.stamp(r["updated_at"])+dt.timedelta(seconds=60);end=start+dt.timedelta(seconds=r37.HORIZON)
            if r37.now()<end:pending+=1;continue
            for x in d["targets"]:
                wf=x["workflow"];actual,status=r37.outcome(wf,start,end)
                row={"workflow":wf,"status":status,"forecast_run":r["id"],"forecast_sha256":d["sha256"],
                    "artifact_id":a["id"],"eligible_after":r37.iso(start),"window_end":r37.iso(end)}
                if actual:
                    k=(wf,actual["id"])
                    # Only compare trained shadow models, and never score their training outcomes.
                    if x["shadow_p"] is None or k in seen or actual["id"] in {v["outcome_run_id"] for v in x["training_rows"]}:continue
                    seen.add(k);y=int(actual["conclusion"]=="success")
                    row.update(outcome_run=actual["id"],outcome_head=actual["head_sha"],actual=y,
                        scores={p:(x[p]-y)**2 for p in ("original_p","current_p","shadow_p")})
                records.append(row)
        except Exception:gaps.append(r["id"])
    comparisons={}
    for wf in r37.TARGETS:
        rr=[r for r in records if r["workflow"]==wf and "scores" in r]
        n=len(rr);means={p:sum(r["scores"][p] for r in rr)/n if n else None for p in ("original_p","current_p","shadow_p")}
        comparisons[wf]={"n":n,"classes":sorted({r["actual"] for r in rr}),"mean_brier":means,
            "status":"DESCRIPTIVE_ONLY_NO_INDEPENDENT_EGO_ADMISSION" if n else "HOLD_NO_PAIRED_FUTURE_OUTCOMES"}
    return t.seal({"schema":"janus.tachyon.organic.shadow.exam.r38.v1","verified":verified,"gaps":gaps,"pending":pending,
        "records":records,"comparisons":comparisons,"resolver_run":os.environ["GITHUB_RUN_ID"],
        "independent_ego_attested":False,"training_admission":False,"authority_delta":0,"gs_delta":0})

def main():
    root=Path(os.environ["RUNNER_TEMP"])/"tachyon-r38";root.mkdir(exist_ok=True)
    if sys.argv[1]=="freeze":
        d=freeze();name="shadow.json"
        print("R38_SHADOW",json.dumps({"sha":d["sha256"],"custody":d["custody"],"targets":[{"workflow":x["workflow"],"fit":x["fit"],"shadow_p":x["shadow_p"]} for x in d["targets"]]}))
    else:
        d=score();name="exam.json"
        print("R38_EXAM",json.dumps({k:d[k] for k in ("verified","gaps","pending","comparisons")}))
    (root/name).write_text(json.dumps(d,sort_keys=True,allow_nan=False)+"\n")
if __name__=="__main__":main()

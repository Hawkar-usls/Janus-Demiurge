"""Read durable TERMINAL observation into original TACHYON, on a separate runner."""
import datetime as dt
import json,os,re,math
from pathlib import Path
from tools.tachyon_organic_observation_r36 import read,file
from janus_model.extensions import tachyon_memory_value as tachyon
from janus_model.extensions import temporal_address as t
REG="Hawkar-usls/janus-meta-registry"

CORE="Hawkar-usls/Janus-Demiurge"
def review_residual(d):
    f=d["fit"];r=f.get("residual")
    if not r:return None
    w=r["weights"]
    if (r["status"]!="SHADOW_RESIDUAL_TRAINED" or r["production_admission"] is not False
        or len(w)!=6 or any(type(x) not in (int,float) or not math.isfinite(x) for x in w)):
        raise ValueError("RESIDUAL_WEIGHTS")
    def stamp(v):return dt.datetime.fromisoformat(v.replace("Z","+00:00"))
    cutoff=stamp(f["cutoff_utc"]);rows=[s for s in d["training_samples"] if stamp(s["created_at"])>=cutoff]
    by={"0":[],"1":[]}
    for s in rows:
        p=s["baseline_p"]
        z=math.log(p/(1-p))+w[0]+sum(a*b for a,b in zip(s["x"],w[1:]))
        pred=1/(1+math.exp(-max(-35,min(35,z))))
        by[str(s["y"])].append((pred-s["y"])**2)
    n=sum(map(len,by.values()))
    if not n or n!=f["test_n"]:raise ValueError("RESIDUAL_SUPPORT")
    brier=sum(sum(v) for v in by.values())/n
    if not math.isclose(brier,r["brier"],abs_tol=1e-12):raise ValueError("RESIDUAL_BRIER")
    groups={}
    for k,v in by.items():
        q=sum(v)/len(v) if v else None;old=r["by_class"][k]
        if old["n"]!=len(v) or (q is None and old["brier"] is not None) or (q is not None and not math.isclose(q,old["brier"],abs_tol=1e-12)):
            raise ValueError("RESIDUAL_CLASS_SCORE")
        groups[k]={"n":len(v),"brier":q}
    return {"status":"HISTORICAL_RESIDUAL_SCORE_RECOMPUTED","brier":brier,"by_class":groups,
            "production_admission":False}

def review_causal(d):
    c=d.get("causal_silence",{});head=c.get("source_sha")
    result={"pin_readback":[],"native":None,"gaps":[],"training_admission":False}
    if not isinstance(head,str) or not re.fullmatch("[a-f0-9]{40}",head):return result
    if c.get("authority") is not False:raise ValueError("CAUSAL_AUTHORITY")
    policy=file(CORE,"demiurge/JANUS_CONDUCTOR_POLICY.json",head)["workflow_blob_pins"]
    for row in c.get("pins",[]):
        name=row["workflow"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.yml",name) or name not in policy:raise ValueError("CAUSAL_PIN_SCOPE")
        actual=read(f"repos/{CORE}/contents/.github/workflows/{name}?ref={head}")["sha"]
        status="MATCH" if actual==policy[name] else "PIN_DRIFT"
        if row!={"workflow":name,"expected":policy[name],"actual":actual,"status":status}:raise ValueError("CAUSAL_PIN_DRIFT")
        result["pin_readback"].append(row)
    n=c.get("native")
    if n:
        rid=n["run"]
        r=read(f"repos/{CORE}/actions/runs/{rid}")
        jobs=read(f"repos/{CORE}/actions/runs/{rid}/attempts/1/jobs?per_page=100")
        j=next(x for x in jobs["jobs"] if x["id"]==n["job"] and x["name"]=="native")
        steps={s["name"]:s["conclusion"] for s in j["steps"]}
        if (r["head_sha"]!=n["head_sha"] or r["head_branch"]!="main" or r["run_attempt"]!=1 or r["status"]!="completed"
            or r["conclusion"]!=n["conclusion"] or r["updated_at"]!=n["completed_utc"]
            or jobs["total_count"]>len(jobs["jobs"]) or steps.get("Train native candidate")!=n["train_step"]
            or steps.get("R3.11E guard automatic method budget")!=n["admission_step"]):raise ValueError("NATIVE_READBACK")
        result["native"]={"run":rid,"train_step":n["train_step"],"state":"STEP_OUTCOME_VERIFIED_CAUSE_UNKNOWN"}
        if n["state"]=="ATTESTED_POLICY_ABSTENTION":
            base=f"janus_model/state/counterfactual-r311i/observations/{rid}/1/"
            a=file(CORE,base+"method-admission.json",head);w=file(CORE,base+"anticipatory-execution.json",head)
            if not (t.verified(a) and t.verified(w) and a["schema"]=="janus.phylogenesis.r311e.admission"
                and w["schema"]=="janus.anticipatory_plasticity.r311h.execution.v1"
                and a["run"]==w["run"]==str(rid) and a["attempt"]==w["attempt"]=="1"
                and w["admission_sha256"]==a["sha256"] and w["parent"]==a["parent"]
                and a["promotion_authority"] is False and w["authority"] is False
                and a["allow_training"] is False and w["allow_training"] is False
                and w["native_training_step_outcome"]==n["train_step"]=="skipped"
                and w["observed_native_candidate_updates"]==n["observed_candidate_updates"]==0
                and w["status"]=="HOLD_ENFORCED" and w["sha256"]==n["witness_sha256"] and a["reason"]==n["reason"]):
                raise ValueError("NATIVE_WITNESS")
            result["native"].update(state="ATTESTED_POLICY_ABSTENTION",witness_sha256=w["sha256"],reason=a["reason"])
    result["gaps"]=c.get("gaps",[])
    return result

def review_r53(d):
    q=d.get("causal_attention_r53")
    if q is None:return {"status":"HOLD_NO_R53_PACKET","training_admission":False}
    if not t.verified(q) or q.get("schema")!="janus.terminal.causal_attention.r53.v1" or q.get("authority") is not False or q.get("production_admission") is not False:
        raise ValueError("R53_SEAL_AUTHORITY")
    head=q.get("source_sha");rows=q["rows"]
    states=("FAILURE","ABSTENTION","MISSED_OPPORTUNITY","UNKNOWN","TRAIN_STEP_SUCCESS_OUTSIDE_TARGET")
    if len(rows)>40 or len({r["id"] for r in rows})!=len(rows):raise ValueError("R53_SCOPE")
    if q.get("status")=="HOLD_SOURCE_UNAVAILABLE":
        if rows or q["steps"]!=0:raise ValueError("R53_SOURCE_HOLD")
        return {"status":"HOLD_SOURCE_UNAVAILABLE","training_admission":False}
    if not isinstance(head,str) or not re.fullmatch("[a-f0-9]{40}",head):raise ValueError("R53_SOURCE")
    counts={k:sum(r["state"]==k for r in rows) for k in states}
    if q["counts"]!=counts or sum(counts.values())!=len(rows):raise ValueError("R53_COUNTS")
    from concurrent.futures import ThreadPoolExecutor
    def verify_row(row):
        k=row["state"]
        if k in ("UNKNOWN","TRAIN_STEP_SUCCESS_OUTSIDE_TARGET"):
            if row["label"] is not None:raise ValueError("R53_MASK")
            return 0
        if row["label"]!=k or k=="MISSED_OPPORTUNITY":raise ValueError("R53_UNSUPPORTED_LABEL")
        rid=row["id"];r=read(f"repos/{CORE}/actions/runs/{rid}")
        jobs=read(f"repos/{CORE}/actions/runs/{rid}/attempts/1/jobs?per_page=100")
        j=next(x for x in jobs["jobs"] if x["id"]==row["job"] and x["name"]=="native")
        steps={s["name"]:s["conclusion"] for s in j["steps"]}
        if (jobs["total_count"]>len(jobs["jobs"]) or r["head_sha"]!=row["head_sha"] or r["head_branch"]!="main"
            or r["run_attempt"]!=1 or r["status"]!="completed" or r["created_at"]!=row["created_at"]
            or r["updated_at"]!=row["updated_at"] or steps.get("Train native candidate")!=row["train_step"]):
            raise ValueError("R53_PLATFORM_BIND")
        if k=="FAILURE":
            if row["train_step"]!="failure":raise ValueError("R53_FAILURE")
            return 1
        base=f"janus_model/state/counterfactual-r311i/observations/{rid}/1/"
        a=file(CORE,base+"method-admission.json",head);w=file(CORE,base+"anticipatory-execution.json",head)
        if not (t.verified(a) and t.verified(w) and a["schema"]=="janus.phylogenesis.r311e.admission"
            and w["schema"]=="janus.anticipatory_plasticity.r311h.execution.v1"
            and a["run"]==w["run"]==str(rid) and a["attempt"]==w["attempt"]=="1"
            and w["admission_sha256"]==a["sha256"]==row["admission"] and w["sha256"]==row["witness"]
            and w["parent"]==a["parent"]==row["parent"] and w["plan_sha256"]==a["plan_sha256"]
            and a["promotion_authority"] is False and w["authority"] is False
            and a["allow_training"] is False and w["allow_training"] is False
            and w["native_training_step_outcome"]==row["train_step"]=="skipped"
            and w["observed_native_candidate_updates"]==0 and w["status"]=="HOLD_ENFORCED"
            and a["reason"]==row["reason"]):raise ValueError("R53_WITNESS_BIND")
        return 1
    with ThreadPoolExecutor(max_workers=4) as pool:n=sum(pool.map(verify_row,rows))
    # No counterfactual intake has yet been admitted; refuse unexpected model claims.
    if q["steps"]!=0 or q["fit"] is not None:raise ValueError("R53_MODEL_NOT_INDEPENDENTLY_ATTESTED")
    return {"status":"CAUSAL_LABEL_READBACK","source_sha":head,"packet_sha256":q["sha256"],
            "counts":counts,"verified_target_labels":n,"learner_status":q["status"],
            "training_admission":False,"missed_opportunity_admission":False}

def main():
    head=read(f"repos/{REG}/commits/main")["sha"]
    root="data/terminal-adaptive-attention/r40/"
    d=file(REG,root+"latest.json",head)
    run,attempt=d["registry_run"],d["registry_attempt"]
    if not re.fullmatch(r"\d{1,20}",run) or not re.fullmatch(r"\d{1,5}",attempt):raise ValueError("ATTENTION_ID")
    archived=file(REG,root+run+"-"+attempt+".json",head)
    if archived!=d:raise ValueError("ATTENTION_ARCHIVE_MISMATCH")
    r=read(f"repos/{REG}/actions/runs/{run}")
    if r.get("status")!="completed" or r.get("conclusion")!="success" or str(r.get("run_attempt"))!=attempt or r.get("head_branch")!="main":
        raise ValueError("ATTENTION_WRITER_NOT_ATTESTED")
    result=tachyon.terminal_attention_observation_r40(d)
    residual=review_residual(d)
    causal=review_causal(d)
    causal_r53=review_r53(d)
    receipt=t.seal({"schema":"janus.tachyon.terminal_attention.intake.r40.v1","registry_commit":head,
        "registry_path":root+run+"-"+attempt+".json","writer_run":run,"writer_head":r["head_sha"],
        "consumer_run":os.environ["GITHUB_RUN_ID"],"observation":result,
        "residual_exam":residual,"causal_readback":causal,"causal_attention_r53":causal_r53,
        "training_admission":False,"authority_delta":0})
    path=Path(os.environ["RUNNER_TEMP"])/"terminal-attention-intake.json"
    path.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("TACHYON_TERMINAL_R40",json.dumps({"receipt_sha":receipt["sha256"],"packet_sha":d["sha256"],
        "registry_commit":head,"samples":result["validated_historical_samples"],"fit_exam":result["fit_exam"],
        "residual_exam":residual,"causal_readback":causal,"training_admission":False}))
if __name__=="__main__":main()

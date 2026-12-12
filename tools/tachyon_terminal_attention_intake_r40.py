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
    receipt=t.seal({"schema":"janus.tachyon.terminal_attention.intake.r40.v1","registry_commit":head,
        "registry_path":root+run+"-"+attempt+".json","writer_run":run,"writer_head":r["head_sha"],
        "consumer_run":os.environ["GITHUB_RUN_ID"],"observation":result,
        "residual_exam":residual,"causal_readback":causal,
        "training_admission":False,"authority_delta":0})
    path=Path(os.environ["RUNNER_TEMP"])/"terminal-attention-intake.json"
    path.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("TACHYON_TERMINAL_R40",json.dumps({"receipt_sha":receipt["sha256"],"packet_sha":d["sha256"],
        "registry_commit":head,"samples":result["validated_historical_samples"],"fit_exam":result["fit_exam"],
        "residual_exam":residual,"causal_readback":causal,"training_admission":False}))
if __name__=="__main__":main()

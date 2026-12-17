"""R6.5C: bounded matched experiments inside the existing native THINK job.
Research-only; never calls production promotion, never writes incumbent/state.
Actual native MAAT training, R3.5 trace verification, immutable NIMB-format custody.
"""
import gzip,hashlib,json,os,subprocess,sys
from pathlib import Path
from tools.native_epistemic_feedback_r65 import observe,sealed,digest,need
from tools.temporal_causal_curiosity_r35 import trace,measure

PARENT=Path("janus_model/checkpoints/promoted.pt")
STATE=Path("janus_model/state/JANUS_MODEL_STATE.json")
ROOT=Path("janus_model/state/r65c-protected-exploration")
RUNTIME=Path("runtime/r65c-protected-exploration")
def read(p):return json.loads(p.read_bytes())
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
def checked(p):
    v=read(p);need(v.get("sha256")==digest({k:x for k,x in v.items() if k!="sha256"}),"R65C_SEAL");return v
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R65C_SCOPE")
    parent=filehash(PARENT);state_hash=filehash(STATE);state=read(STATE)
    need(parent==state["checkpoint_sha256"],"R65C_PARENT")
    p=read(Path("runtime/temporal-allocation-r32/plan.json"))
    admission=checked(Path("runtime/temporal-allocation-r32/method-admission.json"))
    from janus_model.extensions import temporal_address as t
    need(p["parent"]==parent and p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]=="1" and admission["plan_sha256"]==t.digest(p) and admission["forced"] is False,"R65C_GATE")
    # R6.5C is research-only for the native HOLD lane. A genuine admitted
    # training plan is not an error and must never be diverted into R6.5C.
    if admission["allow_training"] is True:
        print("R65C_SKIPPED_NATIVE_TRAINING_ADMITTED", flush=True)
        return
    need(admission["allow_training"] is False,"R65C_GATE")
    f=observe(parent);need(f["status"]=="VERIFIED_HISTORICAL_NEGATIVE" and p.get("epistemic_feedback_r65")==f,"R65C_FEEDBACK")
    corpus=Path("runtime/corpus");m=read(corpus/"corpus_manifest.json")
    need(p["corpus"]==m["source_digest"] and m["anchor_is_training_source"] is False,"R65C_CORPUS")
    source={k:filehash(corpus/k) for k in ("train.txt","holdout.txt")}
    identity=digest({"parent":parent,"bytes":source,"evaluation_contract":m["evaluation_contract_sha256"]})
    dest=ROOT/identity
    RUNTIME.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        old=checked(dest/"result.json");need(old["identity"]==identity and old["production_promotion"] is False,"R65C_REPLAY")
        print("R65C_HOLD_ALREADY_OBSERVED",identity,flush=True);return
    prior=[]
    for q in sorted(ROOT.glob("*/result.json")):
        v=checked(q)
        if v["parent"]==parent:prior.append(v)
    if len(prior)>=3:
        print("R65C_HOLD_PARENT_BUDGET",parent,flush=True);return
    # A historical failure is a reason for a bounded comparison, not a
    # target-parent label. The no-feedback policy remains the actual HOLD.
    # Subsequent distinct corpora may change the tested LR using same-parent
    # measured comparisons; no selection result can promote weights.
    baseline_lr=.00003
    alt_lr=.000015
    reason="HISTORICAL_NEGATIVE_PROTECTED_DOSE_COMPARISON"
    if prior:
        prev=max(prior,key=lambda x:int(x["run"]))
        a,b=prev["arms"]["REFERENCE"],prev["arms"]["FEEDBACK"]
        if b["gate_pass"] and b["relative_losses"][0]<a["relative_losses"][0]:
            baseline_lr,alt_lr=prev["learning_rates"]["FEEDBACK"],prev["learning_rates"]["REFERENCE"]
            reason="SAME_PARENT_PRIOR_PAIRED_GAIN_REVERSE_CHALLENGE"
        else:reason="SAME_PARENT_PRIOR_NO_ADMISSION_REPEAT_ON_DISTINCT_CORPUS"
    plan=sealed({"schema":"janus.protected.exploration.plan.r65c.v1","run":p["run"],"identity":identity,"parent":parent,"source_bytes":source,"corpus":p["corpus"],"evaluation_contract_sha256":m["evaluation_contract_sha256"],"native_plan_sha256":t.digest(p),"feedback_sha256":f["sha256"],"previous_result_sha256":max(prior,key=lambda x:int(x["run"]))["sha256"] if prior else None,"without_feedback":"HOLD","with_feedback":"EXPLORE_MATCHED_ISOLATED_PAIR","decision_changed":True,"reason":reason,"learning_rates":{"REFERENCE":baseline_lr,"FEEDBACK":alt_lr},"steps_per_arm":24,"maximum_updates":48,"seed":6501,"batch_size":12,"authority":False,"production_promotion":False})
    write(RUNTIME/"plan.json",plan);print("R65C_PLAN",json.dumps(plan,sort_keys=True),flush=True)
    results={};receipts={};executions={}
    for label,lr in plan["learning_rates"].items():
        d=RUNTIME/label;d.mkdir(exist_ok=False)
        env=dict(os.environ,JANUS_NEURAL_ACTIVITY_DIR=str((d/"spans").resolve()),JANUS_NEURAL_ACTIVITY_SOURCE=p["head"])
        cmd=[sys.executable,"-m","janus_model.train_registry","--train",str(corpus/"train.txt"),"--holdout",str(corpus/"holdout.txt"),"--corpus-manifest",str(corpus/"corpus_manifest.json"),"--incumbent",str(PARENT),"--out",str(d/"candidate.pt"),"--receipt",str(d/"receipt.json"),"--steps","24","--batch-size","12","--lr",str(lr),"--seed","6501","--exact-seed","--continuity-dir",str(d/"continuity"),"--continuity-interval","40"]
        need(subprocess.run(cmd+["--stop-after","12"],env=env,timeout=240).returncode==75,"R65C_SEGMENT")
        seal=read(d/"continuity/latest-receipt.json")["manifest_sha256"]
        need(subprocess.run(cmd+["--resume-seal",seal],env=env,timeout=240).returncode in (0,2),"R65C_RESUME")
        rec=read(d/"receipt.json");need(rec["parent_checkpoint_sha256"]==parent and rec["source_digest"]==p["corpus"] and rec["steps"]==24,"R65C_RECEIPT")
        results[label]=measure(rec,trace(d/"continuity",rec,d/"spans"));receipts[label]=rec
        execution=sealed({"schema":"janus.protected.exploration.execution.r65c.v1","run":p["run"],"identity":identity,"parent":parent,"plan_sha256":plan["sha256"],"label":label,"learning_rate":lr,"steps":24,"seed":6501,"batch_size":12,"source_bytes":source,"evaluation_contract_sha256":m["evaluation_contract_sha256"],"receipt_sha256":digest(rec)})
        executions[label]=execution
    a,b=receipts["REFERENCE"],receipts["FEEDBACK"]
    for k in ("parent_checkpoint_sha256","source_digest","evaluation_contract_sha256","anchor_sha256","training_seed","evaluation_seeds","incumbent_eval_loss","incumbent_anchor_eval_loss","steps","config"):
        need(a[k]==b[k],"R65C_MATCH:"+k)
    need(results["REFERENCE"]["batch_sha256"]==results["FEEDBACK"]["batch_sha256"] and filehash(PARENT)==parent and filehash(STATE)==state_hash,"R65C_IMMUTABILITY")
    dest.mkdir(parents=True,exist_ok=False);archives={}
    for label in results:
        d=RUNTIME/label
        raw=(d/"continuity/latest.json").read_bytes()
        packed=gzip.compress(raw,compresslevel=6,mtime=0);need(gzip.decompress(packed)==raw,"R65C_ARCHIVE")
        target=dest/(label+".continuity.json.gz");target.write_bytes(packed)
        write(dest/(label+".training.json"),receipts[label])
        archives[label]={"archive_sha256":filehash(target),"payload_sha256":receipts[label]["continuity"]["receipt"]["payload_sha256"]}
    result=sealed({"schema":"janus.protected.exploration.result.r65c.v1","run":p["run"],"identity":identity,"parent":parent,"plan_sha256":plan["sha256"],"previous_result_sha256":plan["previous_result_sha256"],"learning_rates":plan["learning_rates"],"gradient_updates":48,"arms":results,"executions":executions,"archives":archives,"decision_changed":True,"scope":"native adaptive and anchor losses only; not independent acquisition or cold restoration","production_promotion":False,"independent_ego":False,"snap_generations":0,"authority":False,"gs_delta":0})
    write(dest/"plan.json",plan);write(dest/"result.json",result);write(RUNTIME/"result.json",result)
    for label,execution in executions.items():write(dest/("execution-"+label+".json"),execution)
    (RUNTIME/"persist-path.txt").write_text(str(dest)+"\n")
    print("R65C_RESULT",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":main()

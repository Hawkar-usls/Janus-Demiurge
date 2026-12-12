"""Question-conditioned bounded native candidate comparison on the current live corpus.
The actual native candidate remains the baseline; optional alternative is never promoted.
"""
import json,math,os,statistics as st,subprocess,time
from pathlib import Path
from tools import tachyon_clock_blind_r1 as cb
from tools import tachyon_temporal_causal_r3 as r
from janus_model.extensions import temporal_address as t

ROOT=Path("runtime/temporal-allocation-r32")
ALT=Path("runtime/causal-curiosity-alternative-r35")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
PARENT=Path("janus_model/checkpoints/promoted.pt")
def read(p):return json.loads(p.read_bytes())
def sha(x):return r.sha(r.canon(x))
def require(ok,why):r.require(ok,why)
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(r.canon(x)+b"\n")

def freeze(plan,prior):
    # The same current native planner is used in both arms. The optional answer
    # may only change the LR of an already authorized 24-step candidate.
    qref=plan.get("inherited_akinator")
    before=plan["bounded_profile"]
    base_lr=plan.get("bounded_lr",.00003) if before in ("ACQUIRE","REFLECT") else None
    previous=list(prior.get("curiosity_history",[])) if prior else []
    seen=set();parent=None
    for e in previous:
        require(e["seal"]==sha({k:v for k,v in e.items() if k!="seal"}) and e["previous"]==parent and e["run"] not in seen,"CURIOSITY_CHAIN")
        seen.add(e["run"]);parent=e["seal"]
    q=None;source=None;cost=None;access_ns=None
    if qref:
        source=next(e for e in prior["history"] if e["run"]==qref["source_run"])
        start=time.monotonic_ns()
        q=read(STATE.parent/"temporal-akinator-r32"/(source["run"]+"-"+source["attempt"]+".json"))
        require(t.verified(q) and q["sha256"]==qref["sha256"] and q["feedback_sha256"]==sha(source) and q["plan_sha256"]==source["plan_sha256"] and q["authority"] is False,"QUESTION_BINDING")
        access_ns=time.monotonic_ns()-start
        ns=q.get("elapsed_ns")
        require(type(ns) is int and ns>0,"QUESTION_CLOCK")
        cal_ns=q.get("position_calibration",{}).get("training_ns",0)
        require(type(cal_ns) is int and cal_ns>=0,"CALIBRATION_CLOCK")
        cost=(ns+cal_ns+access_ns)/1e9
    pre=q.get("preanswer_prediction") if q else None
    if pre is not None:
        require(t.verified(pre) and pre["run"]==q["run"] and pre["attempt"]==q["attempt"] and pre["plan_sha256"]==q["plan_sha256"] and pre["parent"]==source["parent"] and pre["authority"] is False,"PREANSWER_BINDING")
    # Fingerprint actual train and holdout bytes, not changing registry metadata.
    train_hash=r.sha(Path("runtime/corpus/train.txt").read_bytes())
    hold_hash=r.sha(Path("runtime/corpus/holdout.txt").read_bytes())
    content_sha=sha({"train":train_hash,"holdout":hold_hash})
    chosen=q.get("selected") if q else None
    fresh=bool(q and not any(e.get("question_sha256")==q["sha256"] for e in previous))
    answer=q.get("answer") if q else None
    alt_lr=base_lr
    reason="NO_VERIFIED_QUESTION" if not q else ("ALREADY_ACCOUNTED" if not fresh else "ABSTAIN_NO_ANSWER" if chosen is None else "ANSWER_DOES_NOT_CHANGE_PROFILE")
    # Freeze the intervention before any new candidate update. Severe protected
    # regression on the SAME parent is evidence to test half LR, not to admit it.
    if fresh and chosen=="EVAL" and base_lr==.00003 and source["parent"]==plan["parent"]:
        require(answer=={"status":source["candidate_status"],"relative_losses":source["relative_losses"]},"EVAL_ANSWER_BINDING")
        if answer["status"]=="REJECTED" and answer["relative_losses"][1]>=.02:
            alt_lr=base_lr/2
            reason="EVAL_ANCHOR_REGRESSION_HALF_LR_EXPLORATION"
    # R3.9 bounded local method exploration. Distinct from knowledge acquisition:
    # the source is already inherited, and AKINATOR abstention stays abstention.
    # At most one pair per content identity, at most three per parent.
    exploration=None
    old_explorations=[e for e in previous if e.get("method_exploration") and e.get("parent")==plan["parent"]]
    if alt_lr==base_lr and base_lr==.00003 and before=="REFLECT" and prior and len(old_explorations)<3 and not any(e.get("corpus_bytes_sha256")==content_sha and e.get("method_exploration") for e in previous):
        recent=next((e for e in reversed(prior["history"]) if e["parent"]==plan["parent"] and e["executed"]=="REFLECT" and e["candidate_status"]=="REJECTED" and e["relative_losses"][1]>.0005),None)
        if recent:
            alt_lr=base_lr/2
            exploration={"scope":"LOCAL_INHERITED_ERROR_METHOD_PAIR_NOT_CCV","source_run":recent["run"],"source_feedback_sha256":sha(recent),"source_receipt_sha256":recent["receipt_sha256"],"extra_updates_max":24,"parent_exploration_ordinal":len(old_explorations)+1}
            reason="BOUNDED_LOCAL_METHOD_EXPLORATION"
    compatible=[e["delta_candidate_utility"] for e in previous if e.get("status")=="MATCHED_CANDIDATE_PAIR" and e.get("question_type")==chosen and e.get("profile")==before and e.get("parent")==plan["parent"]]
    # Forecast expected incremental candidate utility only from earlier observed pairs.
    forecast=st.mean(compatible) if compatible else None
    return {"schema":"janus.causal.curiosity.r35.plan","previous":parent,"question_sha256":q["sha256"] if q else None,"question_run":q["run"] if q else None,"question_type":chosen,"method_exploration":exploration,"preanswer_prediction":pre,"corpus_bytes_sha256":content_sha,"fresh_question":fresh,"question_cost_seconds":cost if fresh else None,"answer_access_ns":access_ns,"question_cost_scope":"recorded inference/permutation + calibration + local read; excludes setup/model loading","profile":before,"base_lr":base_lr,"alternative_lr":alt_lr,"reason":reason,"forecast_delta_utility":forecast,"forecast_pairs":len(compatible),"run":plan["run"],"attempt":plan["attempt"],"parent":plan["parent"],"corpus":plan["corpus"],"authority":False}

def trace(directory,receipt,span_dir):
    envelope=read(directory/"latest.json");m=envelope["manifest"]
    c=receipt["continuity"]["receipt"]
    require(cb.sealed(m) and cb.sealed(c) and m["sha256"]==c["manifest_sha256"] and sha(m["identity"])==c["identity_sha256"],"TRACE_MANIFEST")
    import base64
    payload=base64.b64decode(envelope["payload"],validate=True)
    require(len(payload)==m["payload_bytes"] and r.sha(payload)==m["payload_sha256"]==c["payload_sha256"],"PAYLOAD")
    node=cb.field(m["tree"],"trace")
    require(node["t"]=="list","TRACE_TYPE")
    rows=[]
    for i,v in enumerate(node["v"],1):
        step=cb.scalar(cb.field(v,"step"));batch=cb.scalar(cb.field(v,"batch_sha256"));loss=cb.scalar(cb.field(v,"loss_hex"))
        require(step==i and len(batch)==64 and math.isfinite(float.fromhex(loss)),"TRACE_ROW")
        rows.append({"step":step,"batch_sha256":batch,"loss_hex":loss})
    require(len(rows)==m["step"]==receipt["steps"]==24 and sha(rows)==c["trace_sha256"],"TRACE_SEAL")
    spans={}
    for p in span_dir.glob("TRAIN_STEP-*.json"):
        v=read(p)
        require(cb.sealed(v) and v["state_reference_sha256"]==c["identity_sha256"] and str(v["run_id"])==os.environ["GITHUB_RUN_ID"] and str(v["attempt"])==os.environ["GITHUB_RUN_ATTEMPT"] and v["operation"]=="TRAIN_STEP","SPAN")
        i=v["ordinal"];ns=v["elapsed_monotonic_ns"]
        require(i not in spans and type(ns) is int and ns>0,"SPAN_CLOCK")
        spans[i]=ns
    require(set(spans)==set(range(1,25)),"SPAN_COVERAGE")
    return {"trace_sha256":c["trace_sha256"],"batch_sha256":sha([x["batch_sha256"] for x in rows]),"operation_seconds":sum(spans.values())/1e9}
def measure(receipt,observations):
    delta=[receipt["candidate_eval_loss"]/receipt["incumbent_eval_loss"]-1,receipt["candidate_anchor_eval_loss"]/receipt["incumbent_anchor_eval_loss"]-1]
    require(all(math.isfinite(x) for x in delta),"LOSS")
    from janus_model import train_registry as n
    gate=n.promotion_gate(candidate_loss=receipt["candidate_eval_loss"],incumbent_loss=receipt["incumbent_eval_loss"],candidate_anchor_loss=receipt["candidate_anchor_eval_loss"],incumbent_anchor_loss=receipt["incumbent_anchor_eval_loss"])
    require(gate==receipt["promotion_gate"] and (receipt["status"]=="PROMOTED")==gate["promote"],"ORIGINAL_GATE")
    return dict(observations,relative_losses=delta,utility=max(0.,-min(delta)) if gate["promote"] else 0.,gate_pass=gate["promote"],receipt_sha256=sha(receipt))

def run():
    p=read(ROOT/"plan.json");q=p["causal_curiosity"]
    execution=read(ROOT/"execution.json");receipt=read(Path("runtime/training-receipt.json"))
    require(p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and q["run"]==p["run"] and q["corpus"]==p["corpus"],"LIVE_BINDING")
    result={**q,"plan_sha256":sha(p),"actual_profile":execution["action"],"status":"HOLD_UNMEASURED","delta_candidate_utility":None,"delta_utility_per_question_second":None,"paired_updates":0,"independent_admission":False,"gs_delta":0}
    if not q["fresh_question"] and not q.get("method_exploration"):
        result["status"]="NO_NEW_QUESTION"
    elif q["alternative_lr"]==q["base_lr"]:
        result["status"]="NO_DECISION_CHANGE"
        # Same specified action, not an estimate of counterfactual learning quality.
        result["decision_changes"]=0
    elif execution["action"]!=q["profile"] or execution["steps"]!=24 or execution["learning_rate"]!=q["base_lr"]:
        result["status"]="HOLD_BASELINE_PROFILE_NOT_EXECUTED"
    else:
        require(r.sha(PARENT.read_bytes())==p["parent"]==receipt["parent_checkpoint_sha256"] and receipt["source_digest"]==p["corpus"],"PARENT_OR_CORPUS")
        baseline=measure(receipt,trace(Path("runtime/native-continuity"),receipt,Path("runtime/neural-activity")))
        ALT.mkdir(parents=True,exist_ok=False)
        env=dict(os.environ,JANUS_NEURAL_ACTIVITY_DIR=str((ALT/"spans").resolve()),JANUS_NEURAL_ACTIVITY_SOURCE=p["head"])
        cmd=[sys.executable,"-m","janus_model.train_registry","--train","runtime/corpus/train.txt","--holdout","runtime/corpus/holdout.txt","--corpus-manifest","runtime/corpus/corpus_manifest.json","--incumbent",str(PARENT),"--out",str(ALT/"candidate.pt"),"--receipt",str(ALT/"receipt.json"),"--steps","24","--batch-size","12","--lr",str(q["alternative_lr"]),"--seed",str(receipt["requested_seed"]),"--continuity-dir",str(ALT/"continuity"),"--continuity-interval","40"]
        alternative_start=time.monotonic_ns()
        first=subprocess.run(cmd+["--stop-after","12"],env=env,timeout=180)
        require(first.returncode==75,"ALT_STOP")
        seal=read(ALT/"continuity/latest-receipt.json")["manifest_sha256"]
        second=subprocess.run(cmd+["--resume-seal",seal],env=env,timeout=180)
        require(second.returncode in (0,2),"ALT_RESUME")
        alt=read(ALT/"receipt.json")
        for key in ("parent_checkpoint_sha256","source_digest","evaluation_contract_sha256","anchor_sha256","training_seed","evaluation_seeds","incumbent_eval_loss","incumbent_anchor_eval_loss","steps","config"):
            require(alt[key]==receipt[key],"PAIR_MISMATCH:"+key)
        alternative=measure(alt,trace(ALT/"continuity",alt,ALT/"spans"))
        require(baseline["batch_sha256"]==alternative["batch_sha256"] and r.sha(PARENT.read_bytes())==p["parent"],"PAIR_BATCH_OR_PARENT")
        delta=alternative["utility"]-baseline["utility"]
        local=bool(q.get("method_exploration"))
        result.update({"status":"MATCHED_LOCAL_METHOD_PAIR" if local else "MATCHED_CANDIDATE_PAIR","decision_changes":1,"baseline":baseline,"alternative":alternative,"paired_updates":48,"delta_candidate_utility":delta,"delta_utility_per_question_second":None if local else delta/q["question_cost_seconds"],"extra_candidate_wall_ns":time.monotonic_ns()-alternative_start,"question_causal_label_eligible":not local,"local_method_delta_per_extra_candidate_second":delta/((time.monotonic_ns()-alternative_start)/1e9) if local else None,"additional_operation_seconds":alternative["operation_seconds"]-baseline["operation_seconds"],"counterfactual_authority":False,"comparison_scope":"same actual native parent, corpus, seed, batch sequence and evaluation contract; baseline first; only candidate loss utility; alternative cannot promote"})
    write(ROOT/"causal-curiosity.json",result)
    print("R35_CURIOSITY",json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    import sys
    run()

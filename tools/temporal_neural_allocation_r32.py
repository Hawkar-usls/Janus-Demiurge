"""Native-cycle neural allocation, observed candidate feedback and original critic/inquiry.
Candidate policy has no promotion authority. R31 bootstrap is not independent validation.
"""
import argparse,hashlib,json,math,os,statistics as st,sys,time,subprocess
from pathlib import Path
from tools import tachyon_temporal_causal_r3 as r
from tools import tachyon_clock_blind_r1 as cb

ROOT=Path("runtime/temporal-allocation-r32")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
ACTIONS=("ACQUIRE","TRAIN","REFLECT","KEEP")
REPORT_SHA="d73618edcd168b8a2942eb2174a43181f38590769a9ac76a4402e74fe3bece04"
POLICY_SHA="5e9ab4e0def97db962281bf4df63e2fa9dce227a57b3499442e60716c4e41550"
ARTIFACT=16606565364
ARTIFACT_SHA="c274aaebe4af11870cc36e96ecc8341f56dc09934f7ae1480d8c79046e6e049a"
def write(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(r.canon(x)+b"\n")
def read(path):return json.loads(path.read_bytes())
def digest(x):return r.sha(r.canon(x))
def require(ok,reason):r.require(ok,reason)
def bootstrap():
    import io,zipfile
    raw=cb.api("/repos/"+cb.REPO+"/actions/artifacts/"+str(ARTIFACT)+"/zip",4_000_000)
    require(r.sha(raw)==ARTIFACT_SHA,"R31_ARCHIVE")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        p=cb.zip_json(z,"policy.json",500_000);report=cb.zip_json(z,"report.json",500_000)
    require(digest(p)==POLICY_SHA and digest(report)==REPORT_SHA and report["policy_sha256"]==POLICY_SHA and report["status"]=="REAL_FOUR_ACTION_PILOT","R31_BINDING")
    rows=[]
    for s in report["shards"]:
        for t in s["trials"]:
            for a in ACTIONS:
                v=t["arms"][a]
                rows.append({"group":s["shard"],"seed":t["seed"],"action":a,"utility":v["utility"],"seconds":v["training_seconds"]+v["evaluation_seconds"],"gate":bool(v["gate"] and v["gate"]["promote"])})
    require(len(rows)==16,"R31_ROWS")
    return p,rows
AUTODIDACT_PIN="edf9dd1fc922fcc70d33c4be1afcc3935a9e1476"
def original_autodidact():
    import types
    path=Path("runtime/original-autodidact/tools/janus_autodidact_method_memory.py")
    if path.exists():
        raw=path.read_bytes()
    else:
        root=Path("runtime/autodidact-pinned-source")
        root.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","init","-q",str(root)],check=True,timeout=30)
        subprocess.run(["git","-C",str(root),"fetch","--depth=1","https://github.com/Hawkar-usls/-Terminal-for-Janus.git","c6174ee45e6d113aca3b413c661047738ffdfa79"],check=True,timeout=90)
        raw=subprocess.check_output(["git","-C",str(root),"show","FETCH_HEAD:tools/janus_autodidact_method_memory.py"],timeout=30)
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==AUTODIDACT_PIN,"AUTODIDACT_SOURCE_PIN")
    m=types.ModuleType("original_autodidact")
    exec(compile(raw,str(path),"exec"),m.__dict__)
    return m

def journal(prior,history,current_receipt=None):
    m=original_autodidact()
    rows=list(prior.get("autodidact_journal",[])) if prior else []
    count=len(rows)
    require(m.verify_chain(rows)==(prior.get("autodidact_head") if prior else None),"AUTODIDACT_PARENT")
    require(count<=len(history),"AUTODIDACT_COVERAGE")
    for i,e in enumerate(history):
        require(str(e["run"]).isdigit() and str(e["attempt"]).isdigit(),"RUN_ID")
        path=Path("janus_model/receipts/training-"+e["run"]+".json")
        raw=(current_receipt if current_receipt is not None and i==len(history)-1 else path).read_bytes()
        receipt=m.strict(raw)
        require(digest(receipt)==e["receipt_sha256"] and receipt["status"]==e["candidate_status"] and receipt["parent_checkpoint_sha256"]==e["parent"] and receipt["source_digest"]==e["corpus"] and receipt["steps"]==e["steps"],"AUTODIDACT_RECEIPT")
        event={"source":{"blob":m.gitblob(raw),"path":str(path),"receipt_sha256":e["receipt_sha256"]},"run":e["run"],"scope":"native_training_"+e["attempt"],"method":e["executed"],"skill":"native_registry_retention","model_family":"JanusTinyTransformer","parent":e["parent"],"candidate":receipt.get("candidate_checkpoint_sha256"),"measurements":{"candidate_status":e["candidate_status"],"candidate_utility":e["candidate_utility"],"relative_losses":e["relative_losses"],"operation_seconds":e["operation_seconds"],"feedback_sha256":digest(e),"evaluation_contract_sha256":receipt["evaluation_contract_sha256"]},"cost":m.costs(optimizer_updates=e["steps"],gradient_evaluations=e["steps"]),"cost_scope":"sum of TRAIN_STEP monotonic spans stored as operation_seconds; full wall and CPU unknown","decision":"HOLD","decision_reason":"Native receipt outcome is not independent proof of general ability"}
        rows,added=m.append(rows,event)
        require(added==(i>=count),"AUTODIDACT_REPLAY")
    require(len(rows)==len(history),"AUTODIDACT_COVERAGE")
    return rows,m.verify_chain(rows)

def plan():
    import torch
    from torch import nn
    torch.set_num_threads(2);torch.manual_seed(3201)
    state=read(Path("janus_model/state/JANUS_MODEL_STATE.json"))
    corpus=read(Path("runtime/corpus/corpus_manifest.json"))
    prior=read(STATE) if STATE.exists() else None
    if prior:
        require(prior["seal"]==digest({k:v for k,v in prior.items() if k!="seal"}),"INHERITANCE_SEAL")
        require(prior["bootstrap_sha256"]==REPORT_SHA,"BOOTSTRAP_CHANGED")
        rows=prior["bootstrap_rows"]
        require(len(rows)==16 and prior["bootstrap_rows_sha256"]==digest(rows),"BOOTSTRAP_ROWS")
    else:
        _,rows=bootstrap()
    inherited_journal,inherited_head=journal(prior,prior["history"] if prior else [])
    # Only real R31 outcomes; do not conflate 24-update pilot and live long native runs.
    X=torch.eye(4)[torch.tensor([ACTIONS.index(x["action"]) for x in rows])]
    Y=torch.tensor([[x["utility"]*10., math.log1p(x["seconds"])] for x in rows],dtype=torch.float32)
    def fit(indices,inherited=None,mask=None):
        model=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2),nn.Softplus())
        if inherited is not None:
            model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in inherited.items()},strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.025)
        before=digest({k:v.detach().tolist() for k,v in model.state_dict().items()})
        for _ in range(160):
            opt.zero_grad();error=(model(X[indices])-Y[indices]).square()
            loss=error.mean() if mask is None else (error*mask[indices]).sum()/mask[indices].sum()
            loss.backward();opt.step()
        after={k:v.detach().tolist() for k,v in model.state_dict().items()}
        require(before!=digest(after),"NO_WEIGHT_CHANGE")
        return model,after
    validation=[]
    for g in (0,1):
        train=[i for i,x in enumerate(rows) if x["group"]!=g];test=[i for i,x in enumerate(rows) if x["group"]==g]
        m,_=fit(train)
        with torch.no_grad(): y=m(X[test]).tolist()
        baselines={a:st.mean(rows[i]["utility"] for i in train if rows[i]["action"]==a) for a in ACTIONS}
        validation.append({"heldout_shard":g,"neural_utility_mae":st.mean(abs(v[0]/10-rows[i]["utility"]) for i,v in zip(test,y)),"mean_baseline_utility_mae":st.mean(abs(baselines[rows[i]["action"]]-rows[i]["utility"]) for i in test)})
    if prior: require(prior["weights_sha256"]==digest(prior["weights"]),"INHERITED_WEIGHT_DIGEST")
    # New live outcomes are legitimate utility labels only for the exact 24-step
    # bounded action and parent. Cost labels remain separate because native spans
    # exclude evaluation, while R31 measured training + evaluation.
    live=[]
    for e in prior["history"] if prior else []:
        if e.get("executed") in ("ACQUIRE","REFLECT") and e.get("steps")==24 and e.get("executed_lr",.00003)==.00003 and e.get("parent")==state["checkpoint_sha256"] and e.get("cost_scope")=="NATIVE_TRAIN_STEP_SPANS_ONLY":
            live.append(e)
    live=live[-64:]
    bootstrap_n=len(rows)
    if live:
        X=torch.cat((X,torch.eye(4)[torch.tensor([ACTIONS.index(e["executed"]) for e in live])]))
        Y=torch.cat((Y,torch.tensor([[e["candidate_utility"]*10.,0.] for e in live],dtype=torch.float32)))
    mask=torch.ones_like(Y)
    if live:mask[bootstrap_n:,1]=0.
    last_trained=prior.get("live_training_receipts",[]) if prior else []
    current_receipts=[e["receipt_sha256"] for e in live]
    # Predictions scoped to a checkpoint generation. Do not carry fitted
    # old-generation coefficients as if their evidence were current.
    weight_scope=state["checkpoint_sha256"]
    previous_weight_scope=prior.get("weight_scope","06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662") if prior else None
    same_weight_scope=previous_weight_scope==weight_scope
    if prior and same_weight_scope and last_trained==current_receipts:
        m=nn.Sequential(nn.Linear(4,8),nn.Tanh(),nn.Linear(8,2),nn.Softplus())
        m.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in prior["weights"].items()},strict=True)
        weights=prior["weights"];updated=False
    else:
        m,weights=fit(list(range(len(X))),prior["weights"] if prior and same_weight_scope else None,mask)
        updated=True
    live_comparisons=[e for e in live if isinstance(e.get("prediction_abs_error"),(int,float)) and isinstance(e.get("baseline_abs_error"),(int,float))]
    live_neural_mae=st.mean(e["prediction_abs_error"] for e in live_comparisons) if live_comparisons else None
    live_baseline_mae=st.mean(e["baseline_abs_error"] for e in live_comparisons) if live_comparisons else None
    with torch.no_grad():pred=m(torch.eye(4)).tolist()
    predictions={a:{"utility":v[0]/10,"seconds":math.expm1(v[1]),"score":v[0]/10/(1+math.expm1(v[1]))} for a,v in zip(ACTIONS,pred)}
    predictions["KEEP"]={"utility":0.,"seconds":0.,"score":0.}
    same=state.get("last_source_digest")==corpus["source_digest"]
    previous_manifest=Path("janus_model/state/LAST_CORPUS_MANIFEST.json")
    old_hashes={x["sha256"] for x in read(previous_manifest).get("records",[]) if x.get("split")=="train"} if previous_manifest.exists() else set()
    current_hashes={x["sha256"] for x in corpus.get("records",[]) if x.get("split")=="train"}
    novel_count=len(current_hashes-old_hashes) if old_hashes else None
    # A changed aggregate source digest is not proof of novel training records.
    # After observed rejection, REFLECT is a conservative METHOD intervention,
    # not a claim that the entire corpus is identical. Retry limits stay native.
    rejected=state.get("last_training_status")=="REJECTED"
    eligible=["TRAIN","KEEP"]
    if novel_count and not same:eligible.insert(0,"ACQUIRE")
    if rejected:eligible.insert(0,"REFLECT")
    if not rejected and same:eligible.insert(0,"REFLECT")
    inquiry=None
    if prior:
        from janus_model.extensions import temporal_address as t
        for e in reversed(prior["history"]):
            qpath=STATE.parent/"temporal-akinator-r32"/(e["run"]+"-"+e["attempt"]+".json")
            if not qpath.exists():continue
            q=read(qpath)
            require(t.verified(q) and q["run"]==e["run"] and q["attempt"]==e["attempt"] and q["feedback_sha256"]==digest(e) and q["plan_sha256"]==e["plan_sha256"],"AKINATOR_INHERITANCE")
            require(q["authority"] is False,"AKINATOR_AUTHORITY")
            inquiry={"sha256":q["sha256"],"selected":q["selected"],"answer":q["answer"],"source_run":q["run"]}
            break
    # RIVER: observed compatible actions influence rule utility, not invented counterfactuals.
    utility_history={a:[x["utility"] for x in rows if x["action"]==a] for a in ACTIONS}
    for e in live:utility_history[e["executed"]].append(e["candidate_utility"])
    rule_predictions={a:st.mean(v) for a,v in utility_history.items()}
    rule_scores={a:rule_predictions[a]/(1+st.mean(x["seconds"] for x in rows if x["action"]==a)) for a in ACTIONS}
    inquiry_resolution=None
    if inquiry:
        ev=next(e for e in prior["history"] if e["run"]==inquiry["source_run"])
        inquiry_resolution={"source_run":ev["run"],"original_selected":inquiry["selected"],"routing":"ORIGINAL_SELECTED_EVIDENCE" if inquiry["selected"] else "ABSTAIN_READ_ALL_LOCAL_EVIDENCE","evidence":{"EVAL":{"status":ev["candidate_status"],"relative_losses":ev["relative_losses"]},"CLOCK":{"operation_seconds":ev["operation_seconds"],"steps":ev["steps"]},"CORPUS":{"source_digest":ev["corpus"]}}}
        if inquiry["selected"] is not None:
            inquiry_resolution["evidence"]={inquiry["selected"]:inquiry_resolution["evidence"][inquiry["selected"]]}
    rule_selected=max(eligible,key=lambda a:rule_scores[a])
    # Historical bootstrap scores are descriptive and never become a permanent
    # veto after genuine later evidence. Require prospectively frozen errors on
    # distinct corpus groups and both actual actions, with no repeat inflation.
    grouped={}
    for e in live_comparisons:
        grouped.setdefault(e["corpus"],[]).append(e)
    fresh_actions={a:len({e["corpus"] for e in live_comparisons if e["executed"]==a}) for a in ("ACQUIRE","REFLECT")}
    group_neural=st.mean(st.mean(e["prediction_abs_error"] for e in g) for g in grouped.values()) if grouped else None
    group_rule=st.mean(st.mean(e["baseline_abs_error"] for e in g) for g in grouped.values()) if grouped else None
    model_valid=len(grouped)>=8 and min(fresh_actions.values())>=2 and group_rule is not None and group_rule>0 and group_neural<=.95*group_rule
    # Low-data neural recommendations cannot grant authority. A bounded candidate
    # may use a prior evidence-supported rule with the original native gate intact.
    effective=max(eligible,key=lambda a:predictions[a]["score"]) if model_valid else rule_selected
    supported=effective in ("ACQUIRE","REFLECT") and all(x["gate"] for x in rows if x["action"]==effective) and rule_predictions[effective]>0
    parent_scope=state["checkpoint_sha256"]=="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
    # If the original inquiry requests more evidence, keep the evidence explicit;
    # no invented answer or independent authority from a menu selection.
    profile=effective if supported and parent_scope and (effective!="REFLECT" or state.get("last_training_status")=="REJECTED") else "NATIVE_EXISTING_PROFILE"
    transfer=None
    # A newly admitted parent may justify a bounded feasibility probe, but
    # old-generation success is not a new-generation ability label.
    if not parent_scope and prior and rejected and len(live)<2:
        origin=next((e for e in reversed(prior["history"]) if e["candidate_status"]=="PROMOTED" and e["executed"]=="REFLECT" and e["steps"]==24),None)
        latest=prior["history"][-1]
        if origin and latest["parent"]==weight_scope and latest["candidate_status"]=="REJECTED":
            raw=read(Path("janus_model/receipts/training-"+origin["run"]+".json"))
            require(digest(raw)==origin["receipt_sha256"] and raw["status"]=="PROMOTED","TRANSFER_RECEIPT")
            if raw["candidate_checkpoint_sha256"]==weight_scope and raw["promotion_gate"]["promote"] is True:
                profile="REFLECT"
                transfer={"status":"UNVERIFIED_METHOD_TRANSFER_PROBE","source_run":origin["run"],"source_receipt_sha256":origin["receipt_sha256"],"source_parent":origin["parent"],"target_parent":weight_scope,"target_rejection_receipt_sha256":latest["receipt_sha256"],"previous_target_bounded_observations":len(live),"target_probe_max":2,"steps":24,"learning_rate":.00003,"authority":False,"claim_ceiling":"bounded candidate only; no acquired ability or causal dependency claim"}
    # Live decision only selects among observable corpus availability. Existing native
    # retry budget and admission remain authoritative; no automatic skip on this small dataset.
    selected=max(eligible,key=lambda a:predictions[a]["score"])
    output={"schema":"janus.temporal.neural.allocation.r32.plan","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"parent":state["checkpoint_sha256"],"corpus":corpus["source_digest"],"same_source":same,"bootstrap_sha256":REPORT_SHA,"prior_state_seal":prior["seal"] if prior else None,"rows":len(rows),"bootstrap_rows":rows,"live_training_receipts":current_receipts,"live_training_rows":len(live),"neural_weights_updated":updated,"weight_scope":weight_scope,"method_transfer":transfer,"live_prospective_comparisons":len(live_comparisons),"live_neural_utility_mae":live_neural_mae,"live_baseline_utility_mae":live_baseline_mae,"validation":validation,"weights":weights,"weights_sha256":digest(weights),"predictions":predictions,"recommended":selected,"rule_selected":rule_selected,"rule_predictions":rule_predictions,"autodidact_parent":inherited_head,"autodidact_events":len(inherited_journal),"inquiry_resolution":inquiry_resolution,"model_beats_baseline":model_valid,"prospective_distinct_corpora":len(grouped),"prospective_action_coverage":fresh_actions,"prospective_group_neural_mae":group_neural,"prospective_group_rule_mae":group_rule,"effective_experimental_action":effective,"bounded_profile":profile,"novel_training_hashes":novel_count,"train_record_set_sha256":digest(sorted(current_hashes)),"train_record_count":len(current_hashes),"eligible_actions":eligible,"last_native_status":state.get("last_training_status"),"reflection_scope":"conservative method after actual rejection; no claim of identical full corpus","inherited_akinator":inquiry,"authority":"BOUNDED_RULE_OR_VALIDATED_NEURAL_CANDIDATE__NATIVE_GATE_UNCHANGED","gs_delta":0}
    # The contextual predictor is advisory. Evidence-qualified routing is
    # separate; old queued workflows may not yet enforce the new hold flag.
    output["bounded_lr"]=.00003
    if prior:
        try:
            from tools import temporal_phylogenesis_r311e as phylo
            shadow=phylo.forecast(output,prior)
            route=phylo.route(output,prior)
            output["phylogenesis_route"]=route
            output["phylogenesis_forecast_sha256"]=shadow["sha256"]
            if not parent_scope:
                output["method_transfer"]=route.get("transfer")
            if route["status"] in ("TRANSFER_PROBE","TARGET_EVIDENCE_BOUNDED_HALF_PROBE"):
                output["bounded_profile"]="REFLECT"
                output["bounded_lr"]=route["lr"]
            phylo.write(ROOT/"phylogenesis-forecast.json",shadow)
            print("R311E_PHYLOGENESIS",json.dumps({k:v for k,v in shadow.items() if k not in ("weights","biographies")},sort_keys=True),flush=True)
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            output["phylogenesis_route"]={"status":"HOLD_PHYLOGENESIS_VALIDATION","hold":not parent_scope,"error":type(exc).__name__,"reason":str(exc)[:160]}
            print("R311E_HOLD",json.dumps(output["phylogenesis_route"]),flush=True)
    from tools.native_epistemic_feedback_r65 import observe as observe_epistemic_feedback
    output["epistemic_feedback_r65"]=observe_epistemic_feedback(weight_scope)
    print("R65_NATIVE_INTAKE",json.dumps(output["epistemic_feedback_r65"],sort_keys=True),flush=True)
    from tools import temporal_causal_curiosity_r35 as curiosity
    output["causal_curiosity"]=curiosity.freeze(output,prior)
    write(ROOT/"plan.json",output)
    try:
        from tools import temporal_potentiality_r311 as potentiality
        frozen=potentiality.freeze(output,prior)
        potentiality.write(ROOT/"potentiality-plan.json",frozen)
        print("R311_FROZEN",frozen["sha256"],frozen["suite_sha256"],flush=True)
        try:
            potentiality.readiness(output,frozen,prior)
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            print("R311N_READINESS_HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
        print("R311_FREEZE_HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    # Freeze current-question predictions before native training and before
    # original AKINATOR resolves the current answer. Old queued workflows also
    # execute this planner; do not require a separate workflow revision.
    if prior is not None:
        try:
            from tools import temporal_epistemic_value_r36 as epistemic
            forecast=epistemic.forecast(output,prior)
            epistemic.write(ROOT/"epistemic-preanswer.json",forecast)
            from tools import temporal_epistemic_economy_r38 as economy
            accounting=economy.plan(output,forecast,prior)
            economy.write(ROOT/"epistemic-economy.json",accounting)
            print("R38_ECONOMY",json.dumps(accounting,sort_keys=True),flush=True)
            print("R37_PREANSWER",json.dumps({k:v for k,v in forecast.items() if k!="models"},sort_keys=True),flush=True)
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            print("R37_FORECAST_HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    print("R32_PLAN",json.dumps({k:v for k,v in output.items() if k not in ("weights","bootstrap_rows")},sort_keys=True),flush=True)
def feedback():
    p=read(ROOT/"plan.json");receipt=read(Path("runtime/training-receipt.json"))
    require(p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"],"RUN_BINDING")
    require(receipt["parent_checkpoint_sha256"]==p["parent"] and receipt["source_digest"]==p["corpus"],"RECEIPT_BINDING")
    spans=[]
    for path in Path("runtime/neural-activity").glob("TRAIN_STEP-*.json"):
        x=read(path);require(cb.sealed(x) and str(x["run_id"])==p["run"] and str(x["attempt"])==p["attempt"] and x["operation"]=="TRAIN_STEP","SPAN_BINDING");spans.append(x)
    spans.sort(key=lambda x:x["ordinal"])
    require([x["ordinal"] for x in spans]==list(range(1,len(spans)+1)) and spans,"SPAN_SEQUENCE")
    seconds=sum(x["elapsed_monotonic_ns"] for x in spans)/1e9
    delta=[receipt["candidate_eval_loss"]/receipt["incumbent_eval_loss"]-1,receipt["candidate_anchor_eval_loss"]/receipt["incumbent_anchor_eval_loss"]-1]
    execution=read(ROOT/"execution.json") if (ROOT/"execution.json").exists() else {"action":"NATIVE_EXISTING_PROFILE"}
    executed=execution["action"]
    if executed in ("ACQUIRE","REFLECT"):
        require(executed==p["bounded_profile"] and len(spans)==24 and receipt["steps"]==24,"EXECUTED_PROFILE")
    event={"run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"corpus":p["corpus"],"recommendation":p["recommended"],"executed":executed,"executed_lr":execution.get("learning_rate"),"decision_source":execution.get("decision_source"),"cost_scope":"NATIVE_TRAIN_STEP_SPANS_ONLY","candidate_status":receipt["status"],"relative_losses":delta,"operation_seconds":seconds,"steps":len(spans),"receipt_sha256":digest(receipt),"plan_sha256":digest(p),"weight_sha256":p["weights_sha256"],"candidate_utility":max(0.,-min(delta)) if receipt["status"]=="PROMOTED" else 0.,"scope":"actual native candidate; cost scope distinct from R31 training+evaluation; no mixed labels"}
    ph=ROOT/"phylogenesis-forecast.json"
    if ph.exists():
        from janus_model.extensions import temporal_address as t
        q=read(ph)
        require(t.verified(q) and q["sha256"]==p.get("phylogenesis_forecast_sha256") and q["run"]==event["run"] and q["attempt"]==event["attempt"] and q["parent"]==event["parent"] and q["prior_state_seal"]==p["prior_state_seal"] and q["authority"] is False,"PHYLOGENESIS_BINDING")
        event["phylogenesis_forecast"]=t.seal({k:q[k] for k in ("run","attempt","parent","features","forecasts","dataset_sha256","scope","authority")}|{"full_forecast_sha256":q["sha256"]})
        event["phylogenesis_route"]=p.get("phylogenesis_route")
        rate=execution.get("learning_rate")
        ff=q["forecasts"].get(executed+":"+str(rate))
        if ff is None and q.get("schema")=="janus.phylogenesis.r311e.forecast":ff=q["forecasts"].get(str(rate))
        if executed in ("REFLECT","ACQUIRE") and len(spans)==24 and ff and ff.get("predicted_relative_losses") is not None and ff.get("mean_baseline_relative_losses") is not None:
            pred=ff["predicted_relative_losses"]
            base=ff["mean_baseline_relative_losses"]
            event["phylogenesis_prospective_error"]={"scope":"frozen prediction of actual executed 24-step candidate only; no counterfactual or capability inference","lr":rate,"neural_loss_abs_error":[abs(x-y) for x,y in zip(pred,delta)],"mean_loss_abs_error":[abs(x-y) for x,y in zip(base,delta)],"neural_log_active_time_abs_error":abs(math.log1p(ff["predicted_active_seconds"])-math.log1p(seconds)),"mean_log_active_time_abs_error":abs(ff["mean_baseline_log_active_seconds"]-math.log1p(seconds))}
        if executed in ("ACQUIRE","REFLECT") and len(spans)==24 and ff and ff.get("anchor_limit") is not None:
            actual=not receipt["promotion_gate"]["anchor_nonregression"]
            require(ff["anchor_limit"]==receipt["promotion_gate"]["nonregression_noise_fraction"],"ANCHOR_LIMIT_DRIFT")
            event["evolutionary_foresight"]={"scope":"frozen anchor alarm for executed method only; no calibrated probability or counterfactual","method":executed+":"+str(rate),"actual_anchor_violation":actual,"neural_alarm":ff["neural_anchor_alarm"],"mean_alarm":ff["mean_anchor_alarm"],"neural_correct":None if ff["neural_anchor_alarm"] is None else ff["neural_anchor_alarm"]==actual,"mean_correct":None if ff["mean_anchor_alarm"] is None else ff["mean_anchor_alarm"]==actual,"forecast_sha256":q["sha256"]}
    if p.get("method_transfer") and executed=="REFLECT" and execution.get("learning_rate")==p["method_transfer"]["learning_rate"]:
        event["method_transfer"]=p["method_transfer"]
    elif p.get("method_transfer"):
        event["method_transfer_execution_mismatch"]=True
    if executed in ("ACQUIRE","REFLECT") and execution.get("learning_rate",.00003)==.00003:
        u=event["candidate_utility"]
        event.update({"predicted_utility":p["predictions"][executed]["utility"],"baseline_utility":p["rule_predictions"][executed],"prediction_abs_error":abs(p["predictions"][executed]["utility"]-u),"baseline_abs_error":abs(p["rule_predictions"][executed]-u)})
    prior=read(STATE) if STATE.exists() else None
    require((prior["seal"] if prior else None)==p["prior_state_seal"],"STALE_INHERITANCE")
    history=list(prior["history"]) if prior else []
    require(not any(x["run"]==event["run"] and x["attempt"]==event["attempt"] for x in history),"REPLAY")
    prepath=ROOT/"epistemic-preanswer.json"
    if prepath.exists():
        from janus_model.extensions import temporal_address as t
        pre=read(prepath)
        require(t.verified(pre) and pre["plan_sha256"]==event["plan_sha256"] and pre["run"]==event["run"] and pre["attempt"]==event["attempt"] and pre["state_seal"]==p["prior_state_seal"] and pre["authority"] is False,"EPISTEMIC_PREANSWER_BINDING")
        event["epistemic_preanswer_sha256"]=pre["sha256"]
    econpath=ROOT/"epistemic-economy.json"
    if econpath.exists():
        from janus_model.extensions import temporal_address as t
        econ=read(econpath)
        require(t.verified(econ) and econ["plan_sha256"]==event["plan_sha256"] and econ["preanswer_sha256"]==event.get("epistemic_preanswer_sha256") and econ["prior_state_seal"]==p["prior_state_seal"] and econ["authority"] is False,"ECONOMY_BINDING")
        event["epistemic_economy_sha256"]=econ["sha256"]
    potentiality_history=list(prior.get("potentiality_history",[])) if prior else []
    pp=ROOT/"potentiality-observation.json"
    if pp.exists():
        from janus_model.extensions import temporal_address as t
        o=read(pp);frozen=read(ROOT/"potentiality-plan.json")
        require(t.verified(o) and t.verified(frozen) and o["run"]==event["run"] and o["attempt"]==event["attempt"] and o["plan_sha256"]==event["plan_sha256"] and o["native_receipt_sha256"]==event["receipt_sha256"] and o["frozen_exam_sha256"]==frozen["sha256"] and o["authority"] is False,"POTENTIALITY_BINDING")
        require(not any(x["run"]==o["run"] for x in potentiality_history),"POTENTIALITY_REPLAY")
        potentiality_history.append(o);event["potentiality_sha256"]=o["sha256"]
    curiosity_history=list(prior.get("curiosity_history",[])) if prior else []
    causal_path=ROOT/"causal-curiosity.json"
    if causal_path.exists():
        causal=read(causal_path)
        require(causal["run"]==event["run"] and causal["attempt"]==event["attempt"] and causal["plan_sha256"]==event["plan_sha256"] and causal["previous"]==(curiosity_history[-1]["seal"] if curiosity_history else None) and causal["authority"] is False,"CAUSAL_CURIOSITY_BINDING")
        if causal["status"] in ("MATCHED_CANDIDATE_PAIR","MATCHED_LOCAL_METHOD_PAIR"):
            require(causal["baseline"]["receipt_sha256"]==event["receipt_sha256"] and causal["baseline"]["utility"]==event["candidate_utility"],"CAUSAL_BASELINE")
            require(causal["baseline"]["batch_sha256"]==causal["alternative"]["batch_sha256"] and causal["paired_updates"]==48,"CAUSAL_PAIR")
            require(causal["delta_candidate_utility"]==causal["alternative"]["utility"]-causal["baseline"]["utility"],"CAUSAL_DELTA")
            if causal["status"]=="MATCHED_LOCAL_METHOD_PAIR":
                require(causal["question_causal_label_eligible"] is False and causal["delta_utility_per_question_second"] is None,"LOCAL_NOT_CCV")
                exp=causal["method_exploration"]
                source=next(e for e in prior["history"] if e["run"]==exp["source_run"])
                require(digest(source)==exp["source_feedback_sha256"] and source["receipt_sha256"]==exp["source_receipt_sha256"] and source["parent"]==event["parent"],"LOCAL_SOURCE_BINDING")
        causal["seal"]=digest(causal)
        curiosity_history.append(causal)
        event["causal_curiosity_seal"]=causal["seal"]
    history.append(event)
    require(len(history)<=4096 and len(curiosity_history)<=4096,"HISTORY_BUDGET")
    journal_rows,journal_head=journal(prior,history,Path("runtime/training-receipt.json"))
    require(original_autodidact().verify_chain(journal_rows[:-1])==p["autodidact_parent"],"AUTODIDACT_PLAN_PARENT")
    out={"schema":"janus.nimb.temporal.allocation.r32.v1","bootstrap_sha256":REPORT_SHA,"bootstrap_rows":p["bootstrap_rows"],"bootstrap_rows_sha256":digest(p["bootstrap_rows"]),"weights":p["weights"],"weights_sha256":p["weights_sha256"],"weight_scope":p.get("weight_scope",p["parent"]),"live_training_receipts":p.get("live_training_receipts",[]),"parent_seal":p["prior_state_seal"],"history":history,"autodidact_journal":journal_rows,"autodidact_head":journal_head,"curiosity_history":curiosity_history,"potentiality_history":potentiality_history,"authority":False,"gs_delta":0}
    if ph.exists():out["phylogenesis_latest"]=q
    elif prior and prior.get("phylogenesis_latest"):out["phylogenesis_latest"]=prior["phylogenesis_latest"]
    out["seal"]=digest(out)
    write(ROOT/"feedback.json",event)
    critic()
    out["ego_review"]=read(ROOT/"ego.json")
    # A measurement extension never authorizes candidate promotion. On a
    # lineage gap preserve native training feedback and report explicit HOLD.
    try:
        from tools import temporal_becoming_r310 as becoming
        inherited=prior.get("becoming") if prior else None
        observed=becoming.build(history,curiosity_history,inherited)
        out["becoming"]=observed
        write(ROOT/"becoming.json",observed)
        print("R310_BECOMING",json.dumps(observed["summary"],sort_keys=True),flush=True)
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
        if prior and prior.get("becoming"):out["becoming"]=prior["becoming"]
        out["becoming_hold"]={"run":event["run"],"error":type(exc).__name__,"reason":str(exc)[:160]}
        print("R310_BECOMING_HOLD",json.dumps(out["becoming_hold"]),flush=True)
    out.pop("seal");out["seal"]=digest(out)
    write(STATE,out)
    write(ROOT/"autodidact.json",{"source_blob":AUTODIDACT_PIN,"head":journal_head,"events":len(journal_rows),"last":journal_rows[-1],"authority":False})
    print("R32_AUTODIDACT",json.dumps({"events":len(journal_rows),"head":journal_head,"previous":p["autodidact_parent"]}),flush=True)
    print("R32_FEEDBACK",json.dumps(event,sort_keys=True),flush=True)
def critic():
    # Original EGO source from exact immutable Git object. No new critic substituted.
    import subprocess,types
    commit="e72e7bcfc6978334b7df1a8b2e3d05aba759a200"
    raw=subprocess.check_output(["git","show",commit+":research/ego/critic.py"])
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    require(blob=="940d3cbae91a11a7d59a01aa8113df81740c8e90","EGO_SOURCE_PIN")
    mod=types.ModuleType("original_ego");exec(compile(raw,"original_ego","exec"),mod.__dict__)
    f=read(ROOT/"feedback.json");p=read(ROOT/"plan.json")
    prior=read(STATE) if STATE.exists() else None
    previous=prior.get("ego_review") if prior else None
    if previous and previous.get("change_sha")==p["head"]:previous=None
    review=mod.review(p["head"],{"CONTINUAL_LEARNING":{"verdict":"UNKNOWN","receipt_sha256":digest(f),"change_sha":p["head"]}},previous=previous)
    require(not review["independent_verification"] and not review["authority"],"EGO_AUTHORITY")
    write(ROOT/"ego.json",review)
    print("R32_EGO",json.dumps(review,sort_keys=True),flush=True)
if __name__=="__main__":
    {"plan":plan,"feedback":feedback,"critic":critic}[sys.argv[1]]()

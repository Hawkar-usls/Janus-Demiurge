"""R3.11E: inherited method biographies and contextual shadow forecasts.
Real native receipt outcomes only; no synthetic labels or capability admission.
"""
import base64,gzip,hashlib,io,json,math,statistics as st,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
ROOT=Path("runtime/temporal-allocation-r32")
R65C_ROOT=Path("janus_model/state/r65c-protected-exploration")
ORIGIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
BASE=.00003
HALF=.000015
LEGACY_FEATURES=("lr_ratio","generation_log","prior_same_parent_log","mean_adaptive_delta","mean_anchor_delta","last_adaptive_delta","last_anchor_delta","prior_observed","same_aggregate_source","novelty_known","novelty_log","public_diagnostic_known","public_diagnostic_fraction")
FEATURES=LEGACY_FEATURES+("action_acquire","action_reflect")
ACTIONS=("ACQUIRE","REFLECT")
def native_method_allowed(parent, bound, route, *, force_requested=False):
    """Source-repeat requests cannot grant descendant training-method authority.

    The force flag is deliberately accepted only as request metadata. Preserve
    bootstrap/origin and evidence-qualified routes; never authorize a high-dose
    legacy fallback when the current descendant method is on HOLD.
    """
    need(type(bound) is bool and type(force_requested) is bool and isinstance(route,dict),
         "NATIVE_METHOD_ADMISSION_SCHEMA")
    if bound and route.get("hold") is True:
        return False
    return parent in (None,ORIGIN) or (bound and route.get("hold") is False
        and route.get("status") in ("TRANSFER_PROBE","TARGET_EVIDENCE_BOUNDED_HALF_PROBE"))

def method_key(action,rate):
    need(action in ACTIONS and rate in (BASE,HALF),"METHOD_KEY")
    return action+":"+str(rate)
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_bytes(t.canonical(x)+b"\n")
def file_sha256(path):
    path=Path(path)
    need(path.is_file() and not path.is_symlink(),"R65C_FILE")
    return hashlib.sha256(path.read_bytes()).hexdigest()
def r65c_method_pair(parent,*,root=R65C_ROOT,manifest_path=Path("runtime/corpus/corpus_manifest.json")):
    """Return the newest same-parent, same-evaluation-contract R65C result."""
    contract=read(manifest_path)["evaluation_contract_sha256"]
    paths=sorted(Path(root).glob("*/result.json"))
    need(len(paths)<=256,"R65C_HISTORY_BOUND")
    from janus_model.train_registry import promotion_gate
    candidates=[];parent_count=0
    for result_path in paths:
        folder=result_path.parent
        need(folder.is_dir() and not folder.is_symlink() and result_path.is_file()
             and not result_path.is_symlink(),"R65C_RESULT_PATH")
        result=read(result_path)
        need(t.verified(result) and result["schema"]=="janus.protected.exploration.result.r65c.v1","R65C_RESULT_SEAL")
        if result["parent"]!=parent:continue
        parent_count+=1
        plan_path=folder/"plan.json"
        need(plan_path.is_file() and not plan_path.is_symlink(),"R65C_PLAN_PATH")
        plan=read(plan_path)
        rates=plan["learning_rates"]
        need(t.verified(plan) and plan["schema"]=="janus.protected.exploration.plan.r65c.v1"
             and plan["identity"]==folder.name and plan["parent"]==parent
             and plan["run"]==result["run"] and plan["corpus"]
             and set(plan["source_bytes"])=={"train.txt","holdout.txt"}
             and all(t.sha(plan["source_bytes"][key]) for key in ("train.txt","holdout.txt"))
             and plan["steps_per_arm"]==24 and plan["maximum_updates"]==48
             and plan.get("seed",6501)==6501 and plan.get("batch_size",12)==12
             and plan["authority"] is False and plan["production_promotion"] is False,
             "R65C_PLAN_BINDING")
        need(set(rates)=={"REFERENCE","FEEDBACK"} and set(rates.values())=={BASE,HALF}
             and result["plan_sha256"]==plan["sha256"] and result["learning_rates"]==rates
             and result["gradient_updates"]==48 and result["production_promotion"] is False
             and result["authority"] is False and result["gs_delta"]==0
             and set(result["arms"])=={"REFERENCE","FEEDBACK"}
             and set(result["archives"])=={"REFERENCE","FEEDBACK"},"R65C_RESULT_BINDING")
        executions=result.get("executions")
        need(executions is None or set(executions)=={"REFERENCE","FEEDBACK"},"R65C_EXECUTIONS")
        receipts={};contracts=set()
        for label,rate in rates.items():
            receipt_path=folder/(label+".training.json")
            need(receipt_path.is_file() and not receipt_path.is_symlink(),"R65C_RECEIPT_PATH")
            receipt=read(receipt_path)
            observation=result["arms"][label]
            need(t.digest(receipt)==observation["receipt_sha256"]
                 and receipt["parent_checkpoint_sha256"]==parent
                 and receipt["source_digest"]==plan["corpus"]
                 and receipt["training_seed"]==6501 and receipt["steps"]==24,
                 "R65C_RECEIPT_BINDING")
            pair_contract=receipt["evaluation_contract_sha256"];contracts.add(pair_contract)
            identity=t.digest({"parent":parent,"bytes":plan["source_bytes"],
                               "evaluation_contract":pair_contract})
            need(identity==folder.name and (plan.get("evaluation_contract_sha256") in (None,pair_contract)),
                 "R65C_IDENTITY")
            archive=folder/(label+".continuity.json.gz");packed=archive.read_bytes()
            need(file_sha256(archive)==result["archives"][label]["archive_sha256"]
                 and result["archives"][label]["payload_sha256"]==receipt["continuity"]["receipt"]["payload_sha256"]
                 and len(packed)<=64_000_000,"R65C_ARCHIVE_BINDING")
            with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:wrapper_bytes=stream.read(64_000_001)
            need(len(wrapper_bytes)<=64_000_000,"R65C_ARCHIVE_BOUND")
            wrapper=json.loads(wrapper_bytes);manifest_record=wrapper["manifest"]
            need(t.verified(manifest_record) and manifest_record["promotion_authority"] is False
                 and manifest_record["step"]==24
                 and manifest_record["payload_sha256"]==receipt["continuity"]["receipt"]["payload_sha256"],
                 "R65C_CONTINUITY_MANIFEST")
            payload=base64.b64decode(wrapper["payload"],validate=True)
            need(len(payload)==manifest_record["payload_bytes"]
                 and hashlib.sha256(payload).hexdigest()==manifest_record["payload_sha256"],
                 "R65C_CONTINUITY_PAYLOAD")
            identity_record=manifest_record["identity"]
            need(identity_record["parent"]==parent
                 and identity_record["train"]==plan["source_bytes"]["train.txt"]
                 and identity_record["holdout"]==plan["source_bytes"]["holdout.txt"]
                 and identity_record["corpus"]==t.sha(identity_record["corpus"])
                 and identity_record["anchor"]==receipt["anchor_sha256"]
                 and identity_record["lr"]==rate and identity_record["steps"]==24
                 and identity_record["batch_size"]==12 and identity_record["seed"]==6501,
                 "R65C_CONTINUITY_IDENTITY")
            if executions is not None:
                execution=executions[label];execution_path=folder/("execution-"+label+".json")
                need(execution_path.is_file() and not execution_path.is_symlink()
                     and t.verified(execution) and read(execution_path)==execution
                     and execution["schema"]=="janus.protected.exploration.execution.r65c.v1"
                     and execution["run"]==result["run"] and execution["identity"]==folder.name
                     and execution["parent"]==parent and execution["plan_sha256"]==plan["sha256"]
                     and execution["label"]==label and execution["learning_rate"]==rate
                     and execution["steps"]==24 and execution["seed"]==6501
                     and execution["batch_size"]==12 and execution["source_bytes"]==plan["source_bytes"]
                     and execution["evaluation_contract_sha256"]==pair_contract
                     and execution["receipt_sha256"]==t.digest(receipt),"R65C_EXECUTION_BINDING")
            gate=promotion_gate(candidate_loss=receipt["candidate_eval_loss"],
                incumbent_loss=receipt["incumbent_eval_loss"],
                candidate_anchor_loss=receipt["candidate_anchor_eval_loss"],
                incumbent_anchor_loss=receipt["incumbent_anchor_eval_loss"])
            losses=[receipt["candidate_eval_loss"]/receipt["incumbent_eval_loss"]-1,
                    receipt["candidate_anchor_eval_loss"]/receipt["incumbent_anchor_eval_loss"]-1]
            utility=max(0.,-min(losses)) if gate["promote"] else 0.
            need(receipt["promotion_gate"]==gate
                 and receipt["status"]==("PROMOTED" if gate["promote"] else "REJECTED")
                 and observation["gate_pass"]==gate["promote"]
                 and observation["relative_losses"]==losses and observation["utility"]==utility,
                 "R65C_GATE_REPLAY")
            receipts[label]=receipt
        need(len(contracts)==1 and receipts["REFERENCE"]["anchor_sha256"]==receipts["FEEDBACK"]["anchor_sha256"]
             and all(receipts["REFERENCE"][key]==receipts["FEEDBACK"][key] for key in
                     ("source_digest","evaluation_contract_sha256","training_seed","evaluation_seeds",
                      "incumbent_eval_loss","incumbent_anchor_eval_loss","steps","config"))
             and result["arms"]["REFERENCE"]["batch_sha256"]==result["arms"]["FEEDBACK"]["batch_sha256"],
             "R65C_PAIR_MISMATCH")
        if next(iter(contracts))!=contract:continue
        low="REFERENCE" if rates["REFERENCE"]==HALF else "FEEDBACK"
        high="FEEDBACK" if low=="REFERENCE" else "REFERENCE"
        delta=result["arms"][low]["utility"]-result["arms"][high]["utility"]
        if result["arms"][low]["gate_pass"] and delta>0:
            candidates.append({"run":result["run"],"result_sha256":result["sha256"],
                "plan_sha256":plan["sha256"],"corpus":plan["corpus"],"low_lr":HALF,
                "high_lr":BASE,"delta_candidate_utility":delta,"half_gate_pass":True,"authority":False})
    need(parent_count<=3,"R65C_PARENT_BUDGET")
    return max(candidates,key=lambda x:int(x["run"])) if candidates else None
def context(prefix,parent,corpus,rate,novel=None,diagnostic=None,action="REFLECT"):
    prev=[x for x in prefix if x["parent"]==parent]
    last=prev[-1] if prev else None
    # No current outcome, exact checkpoint ID or future data in features.
    g=len({x["parent"] for x in prefix}|{parent})-1
    m=lambda i:st.mean(x["relative_losses"][i] for x in prev[-8:])*10 if prev else 0.
    vals=[rate/BASE,math.log1p(g),math.log1p(len(prev)),m(0),m(1),last["relative_losses"][0]*10 if last else 0.,last["relative_losses"][1]*10 if last else 0.,float(bool(prev)),float(bool(prefix and prefix[-1]["corpus"]==corpus)),float(novel is not None),math.log1p(novel) if novel is not None else 0.,float(diagnostic is not None),diagnostic if diagnostic is not None else 0.]
    vals.extend([float(action=="ACQUIRE"),float(action=="REFLECT")])
    need(action in ACTIONS and len(vals)==len(FEATURES) and all(math.isfinite(v) for v in vals),"CONTEXT")
    return vals
def collect(prior):
    hist=prior["history"];pairs={c["run"]:c for c in prior.get("curiosity_history",[])}
    need(len(pairs)==len(prior.get("curiosity_history",[])),"PAIR_REPLAY")
    rows=[];bios={};seen=set()
    def add(e,rate,obs,context_values,source,scope):
        action=e["executed"];key=(e["parent"],action,rate)
        b=bios.setdefault(key,{"parent":key[0],"action":action,"lr":rate,"steps":24,"observations":[]})
        loss=obs["relative_losses"];sec=obs["operation_seconds"]
        need(len(loss)==2 and all(math.isfinite(x) for x in loss) and math.isfinite(sec) and sec>0,"OUTCOME")
        gate=obs["gate_pass"];need(type(gate) is bool,"GATE")
        entry={"run":e["run"],"receipt_sha256":obs["receipt_sha256"],"group":e["run"],"parent":e["parent"],"action":action,"lr":rate,"x":context_values,"y":[loss[0]*10,loss[1]*10,math.log1p(sec)],"relative_losses":loss,"active_seconds":sec,"gate_pass":gate,"scope":scope,"source":source}
        need(entry["receipt_sha256"] not in seen,"REPLAY");seen.add(entry["receipt_sha256"]);rows.append(entry)
        b["observations"].append({k:entry[k] for k in ("run","receipt_sha256","relative_losses","active_seconds","gate_pass","scope","source")})
    for i,e in enumerate(hist):
        r=read("janus_model/receipts/training-"+e["run"]+".json")
        need(t.digest(r)==e["receipt_sha256"] and r["parent_checkpoint_sha256"]==e["parent"] and r["status"]==e["candidate_status"],"NATIVE_RECEIPT")
        if e["executed"] in ("REFLECT","ACQUIRE") and e["steps"]==24:
            rate=e.get("executed_lr") or BASE
            need(rate in (BASE,HALF),"METHOD_RATE")
            x=context(hist[:i],e["parent"],e["corpus"],rate,action=e["executed"])
            f=e.get("phylogenesis_forecast")
            if f:
                need(t.verified(f) and f["run"]==e["run"] and f["parent"]==e["parent"],"FORECAST_BINDING")
                if f["features"]==list(LEGACY_FEATURES) and str(rate) in f["forecasts"]:
                    x=f["forecasts"][str(rate)]["features"]+[float(e["executed"]=="ACQUIRE"),float(e["executed"]=="REFLECT")]
                elif f["features"]==list(FEATURES) and method_key(e["executed"],rate) in f["forecasts"]:
                    x=f["forecasts"][method_key(e["executed"],rate)]["features"]
                need(len(x)==len(FEATURES),"FEATURE_MIGRATION")
            add(e,rate,{"relative_losses":e["relative_losses"],"operation_seconds":e["operation_seconds"],"gate_pass":r["promotion_gate"]["promote"],"receipt_sha256":e["receipt_sha256"]},x,e["receipt_sha256"],"ACTUAL_NATIVE_BOUNDED")
        c=pairs.get(e["run"])
        if c and c["status"]=="MATCHED_LOCAL_METHOD_PAIR":
            need(c["seal"]==t.digest({k:v for k,v in c.items() if k!="seal"}) and e.get("causal_curiosity_seal")==c["seal"] and c["baseline"]["receipt_sha256"]==e["receipt_sha256"] and c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["paired_updates"]==48 and c["question_causal_label_eligible"] is False,"PAIR")
            rate=c["alternative_lr"]
            if rate in (BASE,HALF):
                add(e,rate,c["alternative"],context(hist[:i],e["parent"],e["corpus"],rate,action=e["executed"]),c["seal"],"MATCHED_LOCAL_ALTERNATIVE_NOT_PRODUCTION")
    for b in bios.values():
        obs=b["observations"];passes=sum(x["gate_pass"] for x in obs)
        b.update({"attempts":len(obs),"gate_passes":passes,"mean_active_seconds":st.mean(x["active_seconds"] for x in obs),"status":"OBSERVED_ON_SOURCE" if passes else "NO_PASS_OBSERVED","replicated_transfer":False})
    return rows,list(bios.values())
def forecast(p,prior):
    import torch
    from torch import nn
    start=time.monotonic_ns()
    need(prior and prior["seal"]==p["prior_state_seal"] and prior["seal"]==t.digest({k:v for k,v in prior.items() if k!="seal"}),"STATE")
    rows,bios=collect(prior)
    need(all(int(x["run"])<int(p["run"]) for x in rows),"FUTURE")
    hist=prior["history"]
    diagnostic=None
    for v in reversed(prior.get("potentiality_history",[])):
        e=next((e for e in hist if e["run"]==v["run"]),None)
        if e and e["parent"]==p["parent"] and t.verified(v) and e.get("potentiality_sha256")==v["sha256"] and v["task_count"]>0:
            diagnostic=v["parent_correct"]/v["task_count"];break
    fp=t.digest(rows);out={};weights=None;trained=0;metrics=None
    # Initial historical fit is explicitly retrospective. No score from this
    # fit grants execution authority. Pair arms share group; no row-level split.
    groups=list(dict.fromkeys(x["group"] for x in rows))
    if len(groups)>=6 and len({(x["action"],x["lr"]) for x in rows})>=2:
        torch.manual_seed(31105);torch.set_num_threads(2)
        X=torch.tensor([r["x"] for r in rows],dtype=torch.float32);Y=torch.tensor([r["y"] for r in rows],dtype=torch.float32)
        model=lambda:nn.Sequential(nn.Linear(len(FEATURES),4),nn.Tanh(),nn.Linear(4,3))
        def fit(ids):
            m=model();opt=torch.optim.AdamW(m.parameters(),lr=.01)
            for _ in range(100):
                opt.zero_grad();loss=nn.functional.smooth_l1_loss(m(X[ids]),Y[ids]);loss.backward();opt.step()
            return m
        # Hold out last two receipt groups; descriptive only, not generation-held-out.
        inherited=prior.get("phylogenesis_latest")
        if inherited and t.verified(inherited) and inherited["dataset_sha256"]==fp and inherited["features"]==list(FEATURES) and inherited.get("weights"):
            m=model()
            m.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in inherited["weights"].items()},strict=True)
            weights=inherited["weights"];metrics=inherited["diagnostic_validation"]
        else:
            tr=[i for i,x in enumerate(rows) if x["group"] not in groups[-2:]]
            te=[i for i,x in enumerate(rows) if x["group"] in groups[-2:]]
            if len(tr)>=4 and all(any((rows[j]["action"],rows[j]["lr"])==(rows[i]["action"],rows[i]["lr"]) for j in tr) for i in te):
                m=fit(tr);trained+=100
                with torch.no_grad():pr=m(X[te])
                baseline=torch.tensor([[st.mean(rows[j]["y"][k] for j in tr if (rows[j]["action"],rows[j]["lr"])==(rows[i]["action"],rows[i]["lr"])) for k in range(3)] for i in te])
                metrics={"train_groups":len(groups)-2,"holdout_groups":2,"contextual_mae_scaled":(pr-Y[te]).abs().mean(0).tolist(),"method_mean_mae_scaled":(baseline-Y[te]).abs().mean(0).tolist(),"scope":"retrospective chronological groups; not independent or generation-heldout"}
            m=fit(list(range(len(rows))));trained+=100
            weights={k:v.detach().tolist() for k,v in m.state_dict().items()}
        need(all(torch.isfinite(v).all().item() for v in m.state_dict().values()),"WEIGHTS")
    from janus_model.train_registry import VERIFIED_NONREGRESSION_NOISE_FRACTION as limit
    for action in ACTIONS:
        for rate in (BASE,HALF):
            key=method_key(action,rate)
            x=context(hist,p["parent"],p["corpus"],rate,p.get("novel_training_hashes"),diagnostic,action=action)
            samples=[r for r in rows if r["lr"]==rate and r["action"]==action]
            local=[r for r in samples if r["parent"]==p["parent"]]
            item={"features":x,"action":action,"lr":rate,"predicted_relative_losses":None,"predicted_active_seconds":None,"status":"UNKNOWN_INSUFFICIENT_METHOD_ROWS","observed_target_rows":len(local)}
            if weights is not None and len(samples)>=2:
                with torch.no_grad():y=m(torch.tensor([x],dtype=torch.float32))[0].tolist()
                need(all(math.isfinite(z) for z in y),"NONFINITE_FORECAST")
                item.update({"predicted_relative_losses":[y[0]/10,y[1]/10],"predicted_active_seconds":math.expm1(min(10.,max(0.,y[2]))),"status":"SHADOW_ONLY"})
            item["mean_baseline_relative_losses"]=[st.mean(r["relative_losses"][i] for r in samples) for i in range(2)] if samples else None
            item["mean_baseline_log_active_seconds"]=st.mean(r["y"][2] for r in samples) if samples else None
            item["mean_baseline_rows"]=len(samples)
            # Historical failure rate is a descriptive baseline, not calibrated risk.
            # Neural point alarm is evaluated prospectively even if not admitted.
            item["anchor_limit"]=limit
            item["neural_anchor_alarm"]=item["predicted_relative_losses"][1]>limit if item["predicted_relative_losses"] is not None else None
            item["mean_anchor_alarm"]=item["mean_baseline_relative_losses"][1]>limit if samples else None
            item["target_anchor_failures"]=sum(r["relative_losses"][1]>limit for r in local)
            item["target_gate_failures"]=sum(not r["gate_pass"] for r in local)
            item["evolutionary_state"]="CONTEXT_SHIFT_WARNING" if local and any(r["relative_losses"][1]>limit for r in local) else "UNKNOWN"
            item["calibrated_risk"]=None
            out[key]=item
    return t.seal({"schema":"janus.phylogenesis.r311g.forecast","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"prior_state_seal":prior["seal"],"features":list(FEATURES),"dataset_sha256":fp,"training_rows":len(rows),"groups":len(groups),"generation_count":len({x["parent"] for x in rows}),"biographies":bios,"forecasts":out,"diagnostic_validation":metrics,"weights":weights,"optimizer_updates":trained,"fit_wall_ns":time.monotonic_ns()-start,"scope":"actual bounded candidate signed loss/active seconds; historical context reconstruction and public diagnostic only; no capability labels or policy authority","authority":False,"gs_delta":0})
def route(p,prior):
    """No hardcoded descendant fallback to expensive profile after bounded probes.
    Explicitly held if insufficient comparable evidence; native inference unaffected.
    """
    if not prior or p["parent"]==ORIGIN:return {"status":"LEGACY_ORIGIN_ROUTE","hold":False,"lr":BASE}
    hist=[e for e in prior["history"] if e["parent"]==p["parent"] and e["executed"] in ("ACQUIRE","REFLECT") and e["steps"]==24]
    target_all=[e for e in prior["history"] if e["parent"]==p["parent"]]
    # Generalize to every direct verified descendant, including descendants
    # of successful half-rate candidates. New generations need not first
    # suffer an expensive rejection. An actual new train record or existing
    # target rejection is required; the native source retry gate still applies.
    if len(hist)<2 and (p.get("novel_training_hashes") or (target_all and target_all[-1]["candidate_status"]=="REJECTED")):
        for source in reversed(prior["history"]):
            if source["candidate_status"]!="PROMOTED" or source["steps"]!=24 or source["executed"] not in ("REFLECT","ACQUIRE"):continue
            raw=read("janus_model/receipts/training-"+source["run"]+".json")
            need(t.digest(raw)==source["receipt_sha256"] and raw["status"]=="PROMOTED" and raw["promotion_gate"]["promote"] is True,"TRANSFER_SOURCE")
            if raw["candidate_checkpoint_sha256"]!=p["parent"]:continue
            rate=source.get("executed_lr") or BASE
            need(rate in (BASE,HALF),"TRANSFER_RATE")
            transfer={"status":"UNVERIFIED_METHOD_TRANSFER_PROBE","source_run":source["run"],"source_receipt_sha256":source["receipt_sha256"],"source_parent":source["parent"],"target_parent":p["parent"],"target_rejection_receipt_sha256":target_all[-1]["receipt_sha256"] if target_all and target_all[-1]["candidate_status"]=="REJECTED" else None,"novel_training_hashes":p.get("novel_training_hashes"),"previous_target_bounded_observations":len(hist),"target_probe_max":2,"steps":24,"learning_rate":rate,"authority":False,"claim_ceiling":"bounded candidate only; no replicated transfer or capability dependency"}
            return {"status":"TRANSFER_PROBE","hold":False,"lr":rate,"transfer":transfer}
    used_half=sum(e.get("executed_lr")==HALF for e in hist)
    # At most one new half-rate feasibility trial, justified by an observed
    # matched positive alternative on the exact target parent. Never call this replication.
    eligible=[c for c in prior.get("curiosity_history",[]) if c["parent"]==p["parent"] and c["status"]=="MATCHED_LOCAL_METHOD_PAIR" and c["alternative_lr"]==HALF and c["alternative"]["gate_pass"] is True and c["delta_candidate_utility"]>0]
    if eligible and used_half==0 and p["last_native_status"]=="REJECTED":
        c=eligible[-1]
        need(c["seal"]==t.digest({k:v for k,v in c.items() if k!="seal"}) and c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["paired_updates"]==48 and c["actual_profile"]=="REFLECT","HALF_PROBE_BINDING")
        return {"status":"TARGET_EVIDENCE_BOUNDED_HALF_PROBE","hold":False,"lr":HALF,"source_pair":c["seal"],"source_run":c["run"],"freshness":"NOVEL_TRAIN_RECORDS" if p.get("novel_training_hashes") else "REPLICATION_FEASIBILITY_NOT_FRESH_GENERALIZATION","authority":False}
    # Preserve verified target-parent rejection evidence when a fresh corpus
    # resets the source-local last_native_status to NONE.
    # R65C evidence and MAAT replay checks remain unchanged.
    parent_rejected=any(e["candidate_status"]=="REJECTED" for e in target_all)
    if used_half==0 and (p.get("last_native_status")=="REJECTED" or parent_rejected):
        pair=r65c_method_pair(p["parent"])
        if pair and int(pair["run"])<int(p["run"]):
            return {"status":"TARGET_EVIDENCE_BOUNDED_HALF_PROBE","hold":False,"lr":HALF,
                    "source_pair":pair["result_sha256"],"source_run":pair["run"],
                    "source_plan_sha256":pair["plan_sha256"],
                    "source_corpus":pair["corpus"],
                    "freshness":"SAME_PARENT_SAME_EVALUATION_CONTRACT_CROSS_CORPUS_REPLICATION",
                    "delta_candidate_utility":pair["delta_candidate_utility"],"authority":False}
    # If no evidence-qualified candidate, hold automatic gradient updates.
    return {"status":"HOLD_DESCENDANT_METHOD_EVIDENCE","hold":True,"lr":None,"target_observations":len(hist),"positive_half_pairs":len(eligible),"used_half_trials":used_half,"half_trial_budget_exhausted":used_half>=1,"parent_rejection_observed":parent_rejected,"reason":"HALF_RATE_PARENT_TRIAL_ALREADY_USED" if used_half>=1 else "NO_EVIDENCE_QUALIFIED_METHOD","authority":False}

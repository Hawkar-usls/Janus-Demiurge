"""Pre-answer CCV predictor. Train only on sealed, realized native pairs.
No imputation of unknown/abstained answers or unobserved counterfactuals.
"""
import argparse,hashlib,json,math,statistics as st,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
QUESTIONS=("EVAL","CLOCK","CORPUS")
PROFILES=("ACQUIRE","REFLECT","NATIVE_EXISTING_PROFILE")
MIN_TRAIN=8
MIN_TEST=4
def read(p):return json.loads(Path(p).read_bytes())
def require(ok,why):
    if not ok:raise ValueError(why)
def digest(x):return t.digest(x)
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.canonical(value)+b"\n")
def features(context):
    # Explicit allowlist: no answer, realized loss, query scores, timestamps or cost.
    require(set(context)=={"question","profile","same_source","novelty_known","novel_train_records","previous_measurements"},"FEATURE_SCHEMA")
    require(context["question"] in QUESTIONS and context["profile"] in PROFILES,"FEATURE_SCOPE")
    return [float(context["question"]==q) for q in QUESTIONS]+[float(context["profile"]==p) for p in PROFILES]+[float(context["same_source"]),float(context["novelty_known"]),math.log1p(context["novel_train_records"]),math.log1p(context["previous_measurements"])]
def make_context(p,q):
    novel=p.get("novel_training_hashes")
    return {"question":q,"profile":p["bounded_profile"],"same_source":bool(p["same_source"]),"novelty_known":novel is not None,"novel_train_records":int(novel or 0),"previous_measurements":int(p.get("autodidact_events",0))}
def history(state,run):
    require(state["seal"]==digest({k:v for k,v in state.items() if k!="seal"}),"STATE_SEAL")
    seen=set();seen_groups=set();parent=None;rows=[];rejected={}
    events={(e["run"],e["attempt"]):e for e in state["history"]}
    for c in state.get("curiosity_history",[]):
        require(c["seal"]==digest({k:v for k,v in c.items() if k!="seal"}) and c["previous"]==parent and c["run"] not in seen,"CHAIN")
        parent=c["seal"];seen.add(c["run"])
        e=events.get((c["run"],c["attempt"]))
        require(e is not None and e.get("causal_curiosity_seal")==parent and e["plan_sha256"]==c["plan_sha256"],"NATIVE_BINDING")
        reason=None
        if int(c["run"])>=int(run):reason="NOT_PRIOR"
        elif c["status"]!="MATCHED_CANDIDATE_PAIR":reason="NO_PAIRED_LABEL"
        elif not c.get("preanswer_prediction"):reason="NO_PREANSWER_CONTEXT"
        elif not c.get("corpus_bytes_sha256"):reason="NO_CONTENT_IDENTITY"
        elif c["corpus_bytes_sha256"] in seen_groups:reason="DUPLICATE_CONTENT"
        if reason:
            rejected[reason]=rejected.get(reason,0)+1;continue
        pre=c["preanswer_prediction"]
        require(t.verified(pre) and int(pre["run"])<int(c["run"]) and pre["run"]==c["question_run"] and pre["parent"]==c["parent"],"PREANSWER_BINDING")
        q=c["question_type"];entry=pre["predictions"][q];x=entry["context"]
        require(x["question"]==q,"QUESTION_SCOPE")
        source=next((v for v in state["history"] if v["run"]==pre["run"] and v["attempt"]==pre["attempt"]),None)
        if source is None or source.get("epistemic_preanswer_sha256")!=pre["sha256"] or source["plan_sha256"]!=pre["plan_sha256"]:
            rejected["NO_DURABLE_PREANSWER_BINDING"]=rejected.get("NO_DURABLE_PREANSWER_BINDING",0)+1;continue
        if c["profile"]!=x["profile"]:
            rejected["PROFILE_SHIFT"]=rejected.get("PROFILE_SHIFT",0)+1;continue
        u=c["alternative"]["utility"]-c["baseline"]["utility"]
        cost=c["question_cost_seconds"]
        require(math.isfinite(u) and math.isfinite(cost) and cost>0 and math.isclose(u,c["delta_candidate_utility"],abs_tol=1e-12) and math.isclose(u/cost,c["delta_utility_per_question_second"],abs_tol=1e-12),"CCV_LABEL")
        require(c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["baseline"]["receipt_sha256"]==e["receipt_sha256"],"PAIR_BINDING")
        seen_groups.add(c["corpus_bytes_sha256"])
        rows.append({"run":c["run"],"parent":c["parent"],"context":x,"target":u/cost,"receipt":c["seal"],"preanswer_sha256":pre["sha256"],"frozen_candidate_prediction":entry.get("candidate_prediction_ccv"),"frozen_baseline_prediction":entry.get("baseline_ccv"),"frozen_historical_pass":entry.get("status")=="HISTORICAL_GATE_PASS_FUTURE_HOLD" or entry.get("historical_gate_pass") is True})
    return rows,rejected
def forecast(p,state):
    import torch
    from torch import nn
    start=time.monotonic_ns()
    rows,rejected=history(state,p["run"])
    torch.manual_seed(3601);torch.set_num_threads(2)
    predictions={};models={}
    for q in QUESTIONS:
        x=make_context(p,q)
        sample=[v for v in rows if v["context"]["question"]==q and v["parent"]==p["parent"] and v["context"]["profile"]==x["profile"]]
        item={"context":x,"prediction_ccv":None,"baseline_ccv":None,"observations":len(sample),"status":"UNKNOWN_NO_LABELS" if not sample else "HOLD_INSUFFICIENT_DISTINCT_PAIRS","validation":None}
        if len(sample)>=MIN_TRAIN+MIN_TEST:
            cut=max(MIN_TRAIN,len(sample)*2//3)
            cut=min(cut,len(sample)-MIN_TEST)
            train,test=sample[:cut],sample[cut:]
            # Chronological content-deduplicated holdout. Fit normalization only on train.
            scale=max(1e-6,max(abs(v["target"]) for v in train))
            X=torch.tensor([features(v["context"]) for v in train],dtype=torch.float32)
            Y=torch.tensor([[v["target"]/scale] for v in train],dtype=torch.float32)
            m=nn.Sequential(nn.Linear(10,4),nn.Tanh(),nn.Linear(4,1))
            opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.01)
            before=digest({k:v.detach().tolist() for k,v in m.state_dict().items()})
            for _ in range(100):
                opt.zero_grad();loss=nn.functional.smooth_l1_loss(m(X),Y);loss.backward();opt.step()
            weights={k:v.detach().tolist() for k,v in m.state_dict().items()}
            require(before!=digest(weights),"NO_WEIGHT_CHANGE")
            baseline=st.mean(v["target"] for v in train)
            with torch.no_grad():
                ys=(m(torch.tensor([features(v["context"]) for v in test],dtype=torch.float32)).flatten()*scale).tolist()
                pred=float(m(torch.tensor([features(x)],dtype=torch.float32)).item()*scale)
            mae=st.mean(abs(y-v["target"]) for y,v in zip(ys,test))
            bmae=st.mean(abs(baseline-v["target"]) for v in test)
            require(all(math.isfinite(v) for v in (pred,mae,bmae)),"NONFINITE")
            passed=bmae>0 and mae<=.95*bmae
            item.update({"prediction_ccv":pred if passed else None,"candidate_prediction_ccv":pred,"baseline_ccv":baseline,"status":"HISTORICAL_GATE_PASS_FUTURE_HOLD" if passed else "HOLD_BASELINE_NOT_BEATEN","validation":{"train":len(train),"holdout":len(test),"neural_mae":mae,"baseline_mae":bmae,"holdout_receipts":[v["receipt"] for v in test]},"weights_sha256":digest(weights)})
            models[q]={"weights":weights,"scale":scale,"train_receipts":[v["receipt"] for v in train]}
        # R3.7: no value classification based only on retrospective fit.
        # Residuals are from genuinely earlier frozen predictions, evaluated once
        # on distinct observed corpus content. Refit predictions are not residuals.
        prospective=[v for v in sample if v["frozen_historical_pass"] and isinstance(v["frozen_candidate_prediction"],(int,float)) and isinstance(v["frozen_baseline_prediction"],(int,float)) and math.isfinite(v["frozen_candidate_prediction"]) and math.isfinite(v["frozen_baseline_prediction"])]
        item["historical_gate_pass"]=item["status"]=="HISTORICAL_GATE_PASS_FUTURE_HOLD"
        item["epistemic_state"]="UNKNOWN"
        item["prediction_interval"]=None
        item["prospective_pairs"]=len(prospective)
        item["prediction_ccv"]=None
        item["classification_reason"]="INSUFFICIENT_DISTINCT_PROSPECTIVE_PAIRS"
        if len(prospective)>=9 and item["historical_gate_pass"]:
            errs=sorted(abs(v["frozen_candidate_prediction"]-v["target"]) for v in prospective)
            bmae=st.mean(abs(v["frozen_baseline_prediction"]-v["target"]) for v in prospective)
            mae=st.mean(errs)
            item["prospective_neural_mae"]=mae
            item["prospective_baseline_mae"]=bmae
            # Finite empirical residual envelope, not a guaranteed coverage claim.
            k=math.ceil(.9*(len(errs)+1))
            if k<=len(errs) and bmae>0 and mae<=.95*bmae:
                width=errs[k-1]
                pred=item["candidate_prediction_ccv"]
                lo,hi=pred-width,pred+width
                item["prediction_interval"]=[lo,hi]
                item["prediction_ccv"]=pred
                item["epistemic_state"]="USEFUL" if lo>0 else ("NON_BENEFICIAL" if hi<=0 else "UNKNOWN")
                item["classification_reason"]="EMPIRICAL_ENVELOPE_POSITIVE" if lo>0 else ("EMPIRICAL_ENVELOPE_NONPOSITIVE" if hi<=0 else "ENVELOPE_STRADDLES_ZERO")
            else:item["classification_reason"]="PROSPECTIVE_BASELINE_OR_ENVELOPE_GATE_HOLD"
        elif len(prospective)>=9:
            item["classification_reason"]="HISTORICAL_GATE_HOLD"
        predictions[q]=item
    return t.seal({"schema":"janus.epistemic.value.r36.preanswer","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"plan_sha256":digest(p),"state_seal":state["seal"],"labels":len(rows),"rejected":rejected,"predictions":predictions,"models":models,"elapsed_ns":time.monotonic_ns()-start,"authority":False,"gs_delta":0,"scope":"prior sealed native matched pairs; empirical residual envelope from frozen distinct-content predictions, not guaranteed coverage; advisory only; no current answer or original adapter weight update"})
if __name__=="__main__":
    a=argparse.ArgumentParser()
    for k in ("plan","state","out"):a.add_argument("--"+k,required=True)
    args=a.parse_args();p=read(args.plan);s=read(args.state)
    result=forecast(p,s);write(args.out,result)
    print("R36_PREANSWER",json.dumps({k:v for k,v in result.items() if k!="models"},sort_keys=True),flush=True)

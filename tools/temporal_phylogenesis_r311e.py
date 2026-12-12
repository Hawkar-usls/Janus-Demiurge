"""R3.11E: inherited method biographies and contextual shadow forecasts.
Real native receipt outcomes only; no synthetic labels or capability admission.
"""
import json,math,statistics as st,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
ROOT=Path("runtime/temporal-allocation-r32")
ORIGIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
BASE=.00003
HALF=.000015
FEATURES=("lr_ratio","generation_log","prior_same_parent_log","mean_adaptive_delta","mean_anchor_delta","last_adaptive_delta","last_anchor_delta","prior_observed","same_aggregate_source","novelty_known","novelty_log","public_diagnostic_known","public_diagnostic_fraction")
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_bytes(t.canonical(x)+b"\n")
def context(prefix,parent,corpus,rate,novel=None,diagnostic=None):
    prev=[x for x in prefix if x["parent"]==parent]
    last=prev[-1] if prev else None
    # No current outcome, exact checkpoint ID or future data in features.
    g=len({x["parent"] for x in prefix}|{parent})-1
    m=lambda i:st.mean(x["relative_losses"][i] for x in prev[-8:])*10 if prev else 0.
    vals=[rate/BASE,math.log1p(g),math.log1p(len(prev)),m(0),m(1),last["relative_losses"][0]*10 if last else 0.,last["relative_losses"][1]*10 if last else 0.,float(bool(prev)),float(bool(prefix and prefix[-1]["corpus"]==corpus)),float(novel is not None),math.log1p(novel) if novel is not None else 0.,float(diagnostic is not None),diagnostic if diagnostic is not None else 0.]
    need(len(vals)==len(FEATURES) and all(math.isfinite(v) for v in vals),"CONTEXT")
    return vals
def collect(prior):
    hist=prior["history"];pairs={c["run"]:c for c in prior.get("curiosity_history",[])}
    need(len(pairs)==len(prior.get("curiosity_history",[])),"PAIR_REPLAY")
    rows=[];bios={};seen=set()
    def add(e,rate,obs,context_values,source,scope):
        key=(e["parent"],rate)
        b=bios.setdefault(key,{"parent":key[0],"lr":rate,"steps":24,"observations":[]})
        loss=obs["relative_losses"];sec=obs["operation_seconds"]
        need(len(loss)==2 and all(math.isfinite(x) for x in loss) and math.isfinite(sec) and sec>0,"OUTCOME")
        gate=obs["gate_pass"];need(type(gate) is bool,"GATE")
        entry={"run":e["run"],"receipt_sha256":obs["receipt_sha256"],"group":e["run"],"parent":e["parent"],"lr":rate,"x":context_values,"y":[loss[0]*10,loss[1]*10,math.log1p(sec)],"relative_losses":loss,"active_seconds":sec,"gate_pass":gate,"scope":scope,"source":source}
        need(entry["receipt_sha256"] not in seen,"REPLAY");seen.add(entry["receipt_sha256"]);rows.append(entry)
        b["observations"].append({k:entry[k] for k in ("run","receipt_sha256","relative_losses","active_seconds","gate_pass","scope","source")})
    for i,e in enumerate(hist):
        r=read("janus_model/receipts/training-"+e["run"]+".json")
        need(t.digest(r)==e["receipt_sha256"] and r["parent_checkpoint_sha256"]==e["parent"] and r["status"]==e["candidate_status"],"NATIVE_RECEIPT")
        if e["executed"] in ("REFLECT","ACQUIRE") and e["steps"]==24:
            rate=e.get("executed_lr",BASE)
            need(rate in (BASE,HALF),"METHOD_RATE")
            x=context(hist[:i],e["parent"],e["corpus"],rate)
            f=e.get("phylogenesis_forecast")
            if f:
                need(t.verified(f) and f["run"]==e["run"] and f["parent"]==e["parent"] and f["features"]==list(FEATURES),"FORECAST_BINDING")
                x=f["forecasts"][str(rate)]["features"]
            add(e,rate,{"relative_losses":e["relative_losses"],"operation_seconds":e["operation_seconds"],"gate_pass":r["promotion_gate"]["promote"],"receipt_sha256":e["receipt_sha256"]},x,e["receipt_sha256"],"ACTUAL_NATIVE_BOUNDED")
        c=pairs.get(e["run"])
        if c and c["status"]=="MATCHED_LOCAL_METHOD_PAIR":
            need(c["seal"]==t.digest({k:v for k,v in c.items() if k!="seal"}) and e.get("causal_curiosity_seal")==c["seal"] and c["baseline"]["receipt_sha256"]==e["receipt_sha256"] and c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["paired_updates"]==48 and c["question_causal_label_eligible"] is False,"PAIR")
            rate=c["alternative_lr"]
            if rate in (BASE,HALF):
                add(e,rate,c["alternative"],context(hist[:i],e["parent"],e["corpus"],rate),c["seal"],"MATCHED_LOCAL_ALTERNATIVE_NOT_PRODUCTION")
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
    if len(groups)>=6 and len({x["lr"] for x in rows})>=2:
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
            if len(tr)>=4 and all(any(rows[j]["lr"]==rows[i]["lr"] for j in tr) for i in te):
                m=fit(tr);trained+=100
                with torch.no_grad():pr=m(X[te])
                baseline=torch.tensor([[st.mean(rows[j]["y"][k] for j in tr if rows[j]["lr"]==rows[i]["lr"]) for k in range(3)] for i in te])
                metrics={"train_groups":len(groups)-2,"holdout_groups":2,"contextual_mae_scaled":(pr-Y[te]).abs().mean(0).tolist(),"method_mean_mae_scaled":(baseline-Y[te]).abs().mean(0).tolist(),"scope":"retrospective chronological groups; not independent or generation-heldout"}
            m=fit(list(range(len(rows))));trained+=100
            weights={k:v.detach().tolist() for k,v in m.state_dict().items()}
        need(all(torch.isfinite(v).all().item() for v in m.state_dict().values()),"WEIGHTS")
        for rate in (BASE,HALF):
            x=context(hist,p["parent"],p["corpus"],rate,p.get("novel_training_hashes"),diagnostic)
            with torch.no_grad():y=m(torch.tensor([x],dtype=torch.float32))[0].tolist()
            out[str(rate)]={"features":x,"predicted_relative_losses":[y[0]/10,y[1]/10],"predicted_active_seconds":math.expm1(min(10.,max(0.,y[2]))),"status":"SHADOW_ONLY","observed_target_rows":sum(r["parent"]==p["parent"] and r["lr"]==rate for r in rows)}
    else:
        for rate in (BASE,HALF):
            out[str(rate)]={"features":context(hist,p["parent"],p["corpus"],rate,p.get("novel_training_hashes"),diagnostic),"predicted_relative_losses":None,"predicted_active_seconds":None,"status":"UNKNOWN_INSUFFICIENT_ROWS"}
    # Freeze a simple method-conditioned historical mean before each outcome.
    # Same active-span scope, no implied generation-generalization.
    for rate in (BASE,HALF):
        samples=[r for r in rows if r["lr"]==rate]
        x=out[str(rate)]
        x["mean_baseline_relative_losses"]=[st.mean(r["relative_losses"][i] for r in samples) for i in range(2)] if samples else None
        x["mean_baseline_log_active_seconds"]=st.mean(r["y"][2] for r in samples) if samples else None
        x["mean_baseline_rows"]=len(samples)
    return t.seal({"schema":"janus.phylogenesis.r311e.forecast","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"prior_state_seal":prior["seal"],"features":list(FEATURES),"dataset_sha256":fp,"training_rows":len(rows),"groups":len(groups),"generation_count":len({x["parent"] for x in rows}),"biographies":bios,"forecasts":out,"diagnostic_validation":metrics,"weights":weights,"optimizer_updates":trained,"fit_wall_ns":time.monotonic_ns()-start,"scope":"actual bounded candidate signed loss/active seconds; historical context reconstruction and public diagnostic only; no capability labels or policy authority","authority":False,"gs_delta":0})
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
            rate=source.get("executed_lr",BASE)
            need(rate in (BASE,HALF),"TRANSFER_RATE")
            transfer={"status":"UNVERIFIED_METHOD_TRANSFER_PROBE","source_run":source["run"],"source_receipt_sha256":source["receipt_sha256"],"source_parent":source["parent"],"target_parent":p["parent"],"target_rejection_receipt_sha256":target_all[-1]["receipt_sha256"] if target_all and target_all[-1]["candidate_status"]=="REJECTED" else None,"novel_training_hashes":p.get("novel_training_hashes"),"previous_target_bounded_observations":len(hist),"target_probe_max":2,"steps":24,"learning_rate":rate,"authority":False,"claim_ceiling":"bounded candidate only; no replicated transfer or capability dependency"}
            return {"status":"TRANSFER_PROBE","hold":False,"lr":rate,"transfer":transfer}
    used_half=sum(e.get("executed_lr")==HALF for e in hist)
    # At most one new half-rate feasibility trial, justified by an observed
    # matched positive alternative on the exact target parent. Never call this replication.
    eligible=[c for c in prior.get("curiosity_history",[]) if c["parent"]==p["parent"] and c["status"]=="MATCHED_LOCAL_METHOD_PAIR" and c["alternative_lr"]==HALF and c["alternative"]["gate_pass"] is True and c["delta_candidate_utility"]>0]
    if eligible and used_half==0 and p.get("novel_training_hashes") and p["last_native_status"]=="REJECTED":
        c=eligible[-1]
        return {"status":"TARGET_EVIDENCE_BOUNDED_HALF_PROBE","hold":False,"lr":HALF,"source_pair":c["seal"],"source_run":c["run"],"authority":False}
    # If no evidence-qualified candidate, hold automatic gradient updates.
    return {"status":"HOLD_DESCENDANT_METHOD_EVIDENCE","hold":True,"lr":None,"target_observations":len(hist),"positive_half_pairs":len(eligible),"authority":False}

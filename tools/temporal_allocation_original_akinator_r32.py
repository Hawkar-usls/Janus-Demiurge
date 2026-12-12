"""Original inherited AKINATOR on a real live allocation plan, not a fabricated task."""
import argparse,hashlib,json,math,sys,zipfile,time,itertools,statistics,os
from pathlib import Path
from types import SimpleNamespace
from tools.dormammu_akinator_r1e import digest_params,SYSTEM,ARCHIVE
from janus_model.extensions import nimb_akinator_custody as custody
from janus_model.extensions import temporal_address as t

def positional_samples(trials):
    keys=("EVAL","CLOCK","CORPUS")
    if not trials or any(set(v["order"])!=set(keys) or set(v["scores"])!=set(keys) for v in trials):
        raise ValueError("INQUIRY_SCORE_SCOPE")
    # Remove per-prompt common logit offsets and per-evidence semantic means.
    centered=[{k:v["scores"][k]-statistics.mean(v["scores"].values()) for k in keys} for v in trials]
    means={k:statistics.mean(v[k] for v in centered) for k in keys}
    return [(i,centered[j][k]-means[k]) for j,v in enumerate(trials) for i,k in enumerate(v["order"])]

def inherit_calibrator(a,adapter):
    import torch
    from pathlib import Path
    state=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
    entries=[];samples=[]
    if state.exists():
        s=json.loads(state.read_bytes())
        assert s["seal"]==hashlib.sha256(custody.canonical({k:v for k,v in s.items() if k!="seal"})).hexdigest()
        for event in s["history"]:
            if int(event["run"])>=int(a.run):continue
            path=state.parent/"temporal-akinator-r32"/(event["run"]+"-"+event["attempt"]+".json")
            if not path.exists():continue
            q=json.loads(path.read_bytes())
            assert t.verified(q) and q["authority"] is False
            assert q["run"]==event["run"] and q["attempt"]==event["attempt"] and q["feedback_sha256"]==hashlib.sha256(custody.canonical(event)).hexdigest() and q["plan_sha256"]==event["plan_sha256"]
            if q["adapter_sha256"]!=adapter:continue
            samples.extend(positional_samples(q["trials"]))
            entries.append({"run":q["run"],"sha256":q["sha256"]})
    start=time.monotonic_ns()
    bias=torch.nn.Parameter(torch.zeros(3,dtype=torch.float64))
    if samples:
        x=torch.tensor([i for i,_ in samples]);y=torch.tensor([v for _,v in samples],dtype=torch.float64)
        opt=torch.optim.SGD([bias],lr=.1)
        for _ in range(120):
            opt.zero_grad()
            centered=bias-bias.mean()
            loss=(centered[x]-y).square().mean()
            loss.backward();opt.step()
    values=(bias.detach()-bias.detach().mean()).tolist()
    return {"prior_receipts":entries,"training_samples":len(samples),"letter_offsets":dict(zip("ABC",values)),"training_ns":time.monotonic_ns()-start,"weights_changed":any(abs(x)>1e-9 for x in values),"scope":"three learned nuisance-position offsets; original LoRA frozen; no semantic correctness label"}

def consensus(trials,cal):
    keys=("EVAL","CLOCK","CORPUS")
    bias=cal["letter_offsets"]
    corrected=[]
    for v in trials:
        s={k:v["scores"][k]-bias["ABC"[i]] for i,k in enumerate(v["order"])}
        corrected.append({k:s[k]-statistics.mean(s.values()) for k in keys})
    def rank(seq):
        mean={k:statistics.mean(v[k] for v in seq) for k in keys}
        ranked=sorted(keys,key=mean.get,reverse=True)
        return ranked[0],mean[ranked[0]]-mean[ranked[1]],mean
    winner,margin,averages=rank(corrected)
    leave=[rank(corrected[:i]+corrected[i+1:]) for i in range(len(corrected))]
    stable=all(v[0]==winner and v[1]>=.5 for v in leave) and margin>=.5
    raw=[v["selected"] for v in trials]
    old=raw[0] if raw[0] is not None and len(set(raw))==1 else None
    raw_samples=positional_samples(trials)
    adjusted=[v-bias["ABC"[i]] for i,v in raw_samples]
    return (winner if stable else None),{"raw_unanimous":old,"raw_votes":raw,"corrected_votes":[rank([v])[0] for v in corrected],"aggregated_scores":averages,"margin":margin,"leave_one_out_winners":[v[0] for v in leave],"leave_one_out_min_margin":min(v[1] for v in leave),"historical_calibration_receipts":len(cal["prior_receipts"]),"current_raw_position_residual_rmse":math.sqrt(statistics.mean(v*v for _,v in raw_samples)),"current_calibrated_position_residual_rmse":math.sqrt(statistics.mean(v*v for v in adjusted)),"scope":"permutation-robust aggregation; not independent evidence of question utility"}

def main(a):
    import torch
    source=Path(a.original).resolve();sys.path.insert(0,str(source/"tools"))
    import akinator_semantic_inquiry as original
    original.pin(source,"f88ea4356a2d6f5ca92c473990d0d3b8029a14d4")
    root=Path(a.archive);manifest=custody.verify(root);original.pin(root,ARCHIVE)
    assert custody.read(root/"manifest.json")==custody.canonical(manifest)+bytes([10])
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    plans=list(Path(a.evidence).rglob("temporal-allocation-r32/plan.json"))
    feedback=list(Path(a.evidence).rglob("temporal-allocation-r32/feedback.json"))
    ego=list(Path(a.evidence).rglob("temporal-allocation-r32/ego.json"))
    assert len(plans)==len(feedback)==len(ego)==1
    p=json.loads(plans[0].read_bytes())
    # Older already queued native revisions may not have a pre-answer receipt.
    # Do not manufacture one retrospectively.
    pre_paths=[Path(a.preanswer)] if a.preanswer else list(Path(a.evidence).rglob("temporal-allocation-r32/epistemic-preanswer.json"))
    assert len(pre_paths)<=1
    pre=json.loads(pre_paths[0].read_bytes()) if pre_paths else None
    if pre is not None:
        assert t.verified(pre) and pre["run"]==a.run and pre["attempt"]==a.attempt and pre["parent"]==p["parent"] and pre["plan_sha256"]==t.digest(p) and pre["authority"] is False
    f=json.loads(feedback[0].read_bytes());e=json.loads(ego[0].read_bytes())
    def h(x):return hashlib.sha256(custody.canonical(x)).hexdigest()
    assert p["run"]==f["run"]==a.run and p["attempt"]==f["attempt"]==a.attempt and h(p)==f["plan_sha256"]
    assert e["results"]["CONTINUAL_LEARNING"]["receipt_sha256"]==h(f) and e["authority"] is False
    for row in manifest["generations"]:
        target=out/row["generation"];target.mkdir()
        with zipfile.ZipFile(root/(row["generation"]+".zip")) as z:
            for name in ("report.json","adapter/candidate/adapter_model.safetensors","adapter/candidate/adapter_config.json"):
                dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    tk,m,_,sha=original.load(SimpleNamespace(brain=a.brain,model=a.model,r14=str(out/"r14")),False)
    assert sha()==manifest["generations"][0]["historical_reported_training_hash"]
    m.load_adapter(str(out/"r15/adapter/candidate"),adapter_name="r15",is_trainable=False)
    assert digest_params(m,"r15")==manifest["generations"][1]["historical_reported_training_hash"]
    for param in m.parameters():param.requires_grad_(False)
    m.eval();m.set_adapter("r15")
    before=digest_params(m,"r15")
    calibration=inherit_calibrator(a,before)
    # Only the frozen plan, not the actual outcome, is presented to the inquiry model.
    # This is a post-run inquiry for the next native cycle, not a pre-run exam.
    context=("JANUS native training allocation recommended "+p["recommended"]+
             ". The registry source is "+("unchanged" if p["same_source"] else "changed")+
             ". The candidate utility predictor has only "+str(p["rows"])+" historical observations. "
             "Which evidence should be requested next to determine whether the planned learning brings protected improvement per unit of compute time?")
    menu=[("EVAL","Compare adaptive and protected anchor evaluation losses and actual promotion status."),
          ("CLOCK","Inspect actual operation duration, including which intervals are unobserved."),
          ("CORPUS","Inspect source digest and which records were previously used.")]
    # Only admitted advisory forecasts may appear in the original model prompt.
    # Unknown values must remain unknown rather than be substituted by zero.
    estimates=pre["predictions"] if pre else {}
    if estimates:
        context+=" Prior evidence value classes: "+", ".join(k+"="+estimates[k].get("epistemic_state","UNKNOWN") for k,_ in menu)+". UNKNOWN is not zero benefit. These advisory classes do not override evidence selection."
    # Read only earlier durable dispositions, never the current answer.
    # This supplies provenance of deferred inquiry, not a semantic label or
    # an instruction to resolve a particular option.
    previous_selective=None
    archive=Path("janus_model/state/counterfactual-r311i/observations")
    candidates=[v for v in archive.glob("*/*/selective-curiosity.json") if v.parent.parent.name.isdecimal() and v.parent.name.isdecimal() and int(v.parent.parent.name)<int(a.run)]
    candidates.sort(key=lambda v:(int(v.parent.parent.name),int(v.parent.name)),reverse=True)
    for v in candidates[:16]:
        q=json.loads(v.read_bytes())
        assert t.verified(q) and q["run"]==v.parent.parent.name and q["attempt"]==v.parent.name and q["authority"] is False
        if q["parent"]!=p["parent"]:continue
        w=json.loads((v.parent/"anticipatory-execution.json").read_bytes())
        adm=json.loads((v.parent/"method-admission.json").read_bytes())
        cf=json.loads((v.parent/"counterfactual-plan.json").read_bytes())
        assert all(t.verified(z) for z in (w,adm,cf)) and w["admission_sha256"]==adm["sha256"] and cf["witness_sha256"]==w["sha256"]
        assert cf["selective_review"]==q and q["witness_sha256"]==w["sha256"] and q["admission_sha256"]==adm["sha256"] and q["selected"] in ("REALIZE","RESEARCH","DEFER")
        previous_selective={"run":q["run"],"attempt":q["attempt"],"sha256":q["sha256"],"selected":q["selected"],"reason":q["reason"],"scope":"prior operational disposition only; no measured information value"}
        context+=" Previous same-generation research disposition: "+q["selected"]+". Information value remains unmeasured. Identify missing evidence."
        break
    trials=[];start=time.monotonic_ns()
    for order in itertools.permutations(range(3)):
        choices=[menu[i] for i in order]
        prompt=context+"\n"+"\n".join(letter+". "+v for letter,(_,v) in zip("ABC",choices))+"\nAnswer only A, B, or C."
        ids=original.prefix(tk,SYSTEM,prompt,original.IDS[0]);assert ids.shape[1]<512
        suffixes=[tk(c,add_special_tokens=False,return_tensors="pt").input_ids for c in "ABC"];assert all(x.shape==(1,1) for x in suffixes)
        with torch.inference_mode():
            lp=m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].log_softmax(-1)
        scores={key:float(lp[x.item()]) for (key,_),x in zip(choices,suffixes)}
        assert all(math.isfinite(v) for v in scores.values())
        rank=sorted(scores,key=scores.get,reverse=True)
        trials.append({"order":[k for k,_ in choices],"scores":scores,"selected":rank[0] if scores[rank[0]]>scores[rank[1]] else None,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest()})
    assert digest_params(m,"r15")==before
    selected,robustness=consensus(trials,calibration)
    # Resolve only from already authenticated live feedback. No arbitrary commands.
    answers={"EVAL":{"status":f["candidate_status"],"relative_losses":f["relative_losses"]},
             "CLOCK":{"operation_seconds":f["operation_seconds"],"steps":f["steps"],"wall_duration":None},
             "CORPUS":{"source_digest":p["corpus"],"same_source":p["same_source"]}}
    elapsed=time.monotonic_ns()-start
    resource_accounting=None
    stamp=os.environ.get("JANUS_EPISTEMIC_JOB_START_NS")
    if stamp:
        from tools.temporal_epistemic_economy_r38 import inquiry_cost
        resource_accounting=inquiry_cost(a.run,a.attempt,len(trials),int(stamp),elapsed,calibration["training_ns"])
    result=t.seal({"schema":"janus.akinator.temporal_allocation.r32.live.v1","run":a.run,"attempt":a.attempt,"plan_sha256":h(p),"feedback_sha256":h(f),"ego_review_sha256":e["review_sha256"],"adapter_sha256":before,"archive_commit":ARCHIVE,"trials":trials,"preanswer_prediction":pre,"previous_selective_disposition":previous_selective,"position_calibration":calibration,"permutation_robustness":robustness,"selected":selected,"answer":answers.get(selected),"elapsed_ns":elapsed,"resource_accounting":resource_accounting,"scope":"actual native cycle; original restored adapter; inherited learned position correction and six-permutation aggregation after run; no independent question-utility attestation","authority":False,"gs_delta":0})
    (out/"inquiry.json").write_bytes(custody.canonical(result)+b"\n")
    print("R32_ORIGINAL_AKINATOR",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("original","brain","model","archive","evidence","out","run","attempt"):p.add_argument("--"+k,required=True)
    p.add_argument("--preanswer")
    main(p.parse_args())

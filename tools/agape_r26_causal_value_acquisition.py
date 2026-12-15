"""AGAPE R2.6: paired acquisition of verified historical repair knowledge.
Actual original ModuleIntegrator and MonkeyPatcher, controlled callback workloads.
No production mutation, fabricated outcome labels, or claim of cross-family generalization.
"""
import argparse,copy,hashlib,importlib.util,json,logging,math,os,random,sys,tempfile,time
from pathlib import Path
from janus_model.extensions import temporal_address as nimb
PIN="86683bcc75ec7fa8d153628316f08ea5dc1f7734"
PARENT="b6b7200e43fddf1da589d9ede584d055bde64493d7bbe0f8e0501f09c1d4e6b6"
BEETLE="fe7005d58f78fc0bb7c5b6e3a4add29fd4767ded"
SEEDS=(11,23,37)
EPOCHS=36
SPLITS={"train":(260601,64),"validation":(260602,32),"test":(260603,64)}
def require(x,m):
    if not x:raise ValueError(m)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def read(path):return json.loads(path.read_bytes())
def write(path,x):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(canonical(x)+b"\n")
def import_exact(name,path,expected=None):
    raw=path.read_bytes()
    if expected:require(blob(raw)==expected,"SOURCE_BLOB:"+name)
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def sources(a):
    root=a.inputs;old=root/"legacy";meta=root/"registry"
    ag=import_exact("original_agape",root/"agape_r1.py")
    weight=root/"agape"/"restored_weights.json"
    raw=weight.read_bytes();require(sha(raw)==PARENT,"AGAPE_PARENT")
    m=json.loads(raw);require(set(("w","b","o","c"))<=set(m),"AGAPE_SCHEMA")
    hist=(meta/"data/MONKEY_PATCHER_R2_5_CAUSAL_MEMORY_R24_48424630536.json").read_bytes()
    require(blob(hist)==PIN,"HISTORY_BLOB")
    obj=json.loads(hist);h=obj["history"]
    require(sha(json.dumps(h,sort_keys=True).encode())==obj["history_python_sorted_json_sha256"],"HISTORY_HASH")
    require(obj["causal_transfer"]["conditional_effect"]==1 and obj["causal_transfer"]["rollback_exact"],"HISTORY_SCOPE")
    monkey=import_exact("janus_reviewed_monkey",old/"janus_genesis/monkey_patcher.py")
    integ=import_exact("janus_reviewed_integrator",old/"janus_genesis/module_integrator.py",monkey.INTEGRATOR_BLOB)
    trend=import_exact("janus_reviewed_trend",old/"restored/metric_trend_forecaster.py","62e81e319ab4a17bd4d98b873373f20e211a2472")
    # Execute original BEETLE triage on actual historical discovery bytes. No unverified source as label.
    from tools import beetle_runtime_consumer as beetle
    packet_raw=(root/"beetle.json").read_bytes();require(blob(packet_raw)==BEETLE,"BEETLE_BLOB")
    packet=json.loads(packet_raw)
    triage=beetle.triage(packet,{"batch_id":packet["batch_id"],"sequence":108,"sha256":sha(packet_raw)},sha(Path(beetle.__file__).read_bytes()))
    legacy=[]
    for i in (1,2,3):
        p=meta/f"data/JANUS-LEGACY-PC-RECOVERY-R1-BATCH-{i:03d}-2026-12-10.json"
        j=read(p);require(j["schema"]=="janus.legacy.pc_file_inventory.v1","LEGACY_SCHEMA")
        legacy.append({"batch":i,"candidate_count":j["candidate_count"],"sha256":sha(p.read_bytes()),"training_eligible":False})
    return ag,m,h,hist,monkey,integ,trend,old,{"beetle_routes":len(triage["research_routes"]),"beetle_triage_sha256":sha(canonical(triage)),"legacy_inventory":legacy,
        "legacy_source_bytes_acquired":False,"beetle_discoveries_used_as_labels":False}
def cases(split):
    seed,n=SPLITS[split];rng=random.Random(seed);items=[]
    # Stratified controlled callback workloads, not fabricated outcomes.
    for i in range(n):
        items.append({"id":f"{split}-{i:03d}","append":bool(i%2),"fault":bool((i//2)%2),"probe_value":rng.randrange(1,10**8),"value":rng.randrange(10**8,2*10**8)})
    rng.shuffle(items);return items
def observe(ctx,case,mode,probe=False):
    ag,m,h,hist,monkey,integ,trend,old,_=ctx
    tick=time.perf_counter_ns();value=case["probe_value"] if probe else case["value"]
    with tempfile.TemporaryDirectory() as d:
        target=integ.ModuleIntegrator(root_dir=d);other=integ.ModuleIntegrator(root_dir=d)
        receiver=monkey.MonkeyPatcher(target);original=type(target).update;seen=[];errors=[]
        class Late:
            def __init__(self):pass
            def update(self):seen.append(["late",value])
        class First:
            def __init__(self):pass
            def update(self):
                seen.append(["first",value])
                if case["append"] and "Late" not in target.modules:
                    target.register_module_class("Late",Late);target._init_module("Late")
        class Second:
            def __init__(self):pass
            def update(self):
                seen.append(["second",value])
                if case["fault"]:raise ValueError("controlled callback failure")
        for cls in (First,Second):target.register_module_class(cls.__name__,cls);target._init_module(cls.__name__)
        def run():
            for t in range(2):
                try:target.update()
                except RuntimeError as e:errors.append([t,type(e).__name__])
        if mode=="acquire":
            receiver.load_state(copy.deepcopy(h))
            require(receiver.propose_membership_transfer(target_blob=monkey.INTEGRATOR_BLOB,forecaster_factory=trend.MetricTrendForecaster)["status"]=="HYPOTHESIS_ONLY","EXPERIENCE_HOLD")
            with receiver.reviewed_integrator_probation(target,source_bytes=(old/"janus_genesis/module_integrator.py").read_bytes(),forecaster_factory=trend.MetricTrendForecaster):
                require(other.update.__func__ is original,"ISOLATION");run()
        else:
            # No acquired history or irrelevant inventory-only knowledge: original guard refuses transfer.
            require(receiver.propose_membership_transfer(target_blob=monkey.INTEGRATOR_BLOB,forecaster_factory=trend.MetricTrendForecaster)["status"]=="HOLD_NO_SOURCE_EXPERIENCE","COLD_GUARD")
            run()
        expected=[["first",value],["second",value]]*2+([["late",value]] if case["append"] else [])
        fail=target.integration_history["Second"]["fail"]
        ok=seen==expected and not errors and fail==(2 if case["fault"] else 0)
        require(target.update.__func__ is original and other.update.__func__ is original and "update" not in vars(target),"ROLLBACK")
    return {"success":bool(ok),"errors":errors,"callbacks":len(seen),"recorded_failures":fail,"trace_sha256":sha(canonical(seen)),
        "rollback_exact":True,"operation_ns":time.perf_counter_ns()-tick,"acquired_bytes":len(hist) if mode=="acquire" else 0}
def diagnose(ctx,case):
    # Prior isolated probe uses a different payload from the actual task. Never reads test outcomes.
    p=observe(ctx,case,"none",probe=True)
    desc=f"ModuleIntegrator preflight runtime_errors={len(p['errors'])} callbacks={p['callbacks']} recorded_callback_failures={p['recorded_failures']}"
    return {"id":case["id"],"description":desc,"probe":p}
def evaluate_pair(ctx,case):
    base=observe(ctx,case,"none");acq=observe(ctx,case,"acquire")
    # sham arm reads no history; original patch remains unavailable.
    sham=observe(ctx,case,"sham")
    require(sham["success"]==base["success"] and sham["trace_sha256"]==base["trace_sha256"],"SHAM")
    return {"id":case["id"],"baseline":base,"acquired":acq,"sham":sham,
        "utility":int(acq["success"])-int(base["success"])}
def select(scores,n):
    return sorted(scores,key=lambda k:(-scores[k],k))[:n]
def policy(rows,ids,bytes_per):
    sel=set(ids);require(sel<={r["id"] for r in rows},"POLICY_IDS")
    successes=sum(r["acquired" if r["id"] in sel else "baseline"]["success"] for r in rows)
    baseline=sum(r["baseline"]["success"] for r in rows)
    return {"successes":successes,"n":len(rows),"success_rate":successes/len(rows),"net_successes":successes-baseline,
        "acquisitions":len(ids),"logical_acquired_bytes":len(ids)*bytes_per,
        "measured_arm_operation_ns":sum(r["acquired" if r["id"] in sel else "baseline"]["operation_ns"] for r in rows),
        "protected_losses":sum(r["id"] in sel and r["baseline"]["success"] and not r["acquired"]["success"] for r in rows)}
def brier(scores,rows):
    return sum((scores[r["id"]]-float(r["utility"]>0))**2 for r in rows)/len(rows)
def fit(a):
    ctx=sources(a);ag,parent,h,hist,*_=ctx;out=a.out;out.mkdir(parents=True,exist_ok=True)
    old_hash=sha(canonical(parent))
    training=[];validation=[]
    for split,dst in (("train",training),("validation",validation)):
        for c in cases(split):
            d=diagnose(ctx,c);dst.append({**d,**evaluate_pair(ctx,c)})
    require({r["utility"] for r in training}=={0,1},"TRAIN_SUPPORT")
    # Original AGAPE architecture and update routine, cloned weights; protected prior route unchanged.
    candidates=[];weights={}
    for seed in SEEDS:
        m=copy.deepcopy(parent);rng=random.Random(seed)
        for epoch in range(EPOCHS):
            order=training[:];rng.shuffle(order)
            for row in order:ag.update(m,ag.features(row["description"]),float(row["utility"]>0),.08)
        require(sha(canonical(m))!=old_hash,"NO_WEIGHT_UPDATE")
        vs={r["id"]:ag.forward(m,ag.features(r["description"]))[1] for r in validation}
        metric=policy(validation,select(vs,len(validation)//2),len(hist))
        weights[str(seed)]=m;candidates.append({"seed":seed,"validation_policy":metric,"validation_brier":brier(vs,validation),"tensor_sha256":sha(canonical(m)),"updates":len(training)*EPOCHS})
    winner=min(candidates,key=lambda r:(-r["validation_policy"]["successes"],r["validation_brier"],r["seed"]))
    selected=weights[str(winner["seed"])]
    # Before any heldout task outcomes are executed: distinct-payload diagnostic only.
    test=[diagnose(ctx,c) for c in cases("test")]
    predictions={d["id"]:ag.forward(selected,ag.features(d["description"]))[1] for d in test}
    frozen={d["id"]:ag.forward(parent,ag.features(d["description"]))[1] for d in test}
    rule={d["id"]:float(len(d["probe"]["errors"])) for d in test}
    rng=random.Random(260604);random_scores={d["id"]:rng.random() for d in sorted(test,key=lambda x:x["id"])}
    budget=len(test)//2
    choices={k:select(v,budget) for k,v in (("learned",predictions),("frozen",frozen),("rule",rule),("random",random_scores))}
    require(sha(canonical(parent))==old_hash,"PARENT_MUTATED")
    checkpoint={"schema":"janus.agape.r26.protected_value_candidate.v1","parent_file_sha256":PARENT,"parent_parameter_sha256":old_hash,
        "winner":winner["seed"],"candidates":candidates,"weights":weights,"production_admitted":False,"gs":None}
    write(out/"weights.json",checkpoint)
    contract={"schema":"janus.agape.r26.forecast.v1","run_id":os.environ["GITHUB_RUN_ID"],"change_sha":os.environ["GITHUB_SHA"],
        "source_history_sha256":sha(hist),"weights_file_sha256":sha((out/"weights.json").read_bytes()),"budget":budget,
        "cost_per_acquisition_bytes":len(hist),"predictions":predictions,"frozen_scores":frozen,"rule_scores":rule,"random_scores":random_scores,"choices":choices,
        "test_diagnostics":test,"test_cases_sha256":sha(canonical(cases("test"))),"training_outcomes_sha256":sha(canonical(training)),
        "validation_outcomes_sha256":sha(canonical(validation)),"source_inventory":ctx[-1],"test_actual_task_executed":False,
        "forecast_calibrated_on_independent_families":False,"native_tachyon_connected":False,"provider_calls":0}
    write(out/"training.json",training);write(out/"validation.json",validation);write(out/"forecast.json",contract)
    # Original NIMB prospective commitment: exact forecast artifact digest before test.
    l=nimb.Ledger();g=l.append("GENESIS","agape-parent",{"parents":[],"checkpoint_sha256":PARENT,"evidence_sha256":sha(hist),"outcome":"OBSERVED"})
    l.append("FORECAST","r26-forecast",{"anchor":g["id"],"target":"r26-realized","predicted_sha256":nimb.digest({k:int(p>=.5) for k,p in predictions.items()}),"confidence_ppm":500000})
    write(out/"journal.json",l.document())
    print("R26_PRE "+json.dumps({"train_pairs":len(training),"validation_pairs":len(validation),"candidate_seeds":len(candidates),"winner":winner,"test_budget":budget,"forecast_sha256":sha((out/"forecast.json").read_bytes())}),flush=True)
def exam(a):
    ctx=sources(a);ag,parent,h,hist,*_=ctx;src=a.pre;out=a.out;out.mkdir(parents=True,exist_ok=True)
    f=read(src/"forecast.json");w=read(src/"weights.json");l=nimb.load(src/"journal.json")
    require(f["run_id"]==os.environ["GITHUB_RUN_ID"] and not f["test_actual_task_executed"] and sha(hist)==f["source_history_sha256"] and sha((src/"weights.json").read_bytes())==f["weights_file_sha256"],"FORECAST_BINDING")
    require(f["test_cases_sha256"]==sha(canonical(cases("test"))) and w["parent_parameter_sha256"]==sha(canonical(parent)),"PARENT")
    m=w["weights"][str(w["winner"])]
    require(sha(canonical(m))==next(r["tensor_sha256"] for r in w["candidates"] if r["seed"]==w["winner"]),"WEIGHTS")
    require(all(ag.forward(m,ag.features(d["description"]))[1]==f["predictions"][d["id"]] for d in f["test_diagnostics"]),"FORECAST_REPLAY")
    budget=f["budget"];require(budget==32 and all(len(v)==budget and len(set(v))==budget for v in f["choices"].values()),"BUDGET")
    for mode,scores in (("learned",f["predictions"]),("frozen",f["frozen_scores"]),("rule",f["rule_scores"]),("random",f["random_scores"])):
        require(f["choices"][mode]==select(scores,budget),"SELECTION_REPLAY")
    rows=[evaluate_pair(ctx,c) for c in cases("test")]
    policies={k:policy(rows,v,len(hist)) for k,v in f["choices"].items()}
    policies["none"]=policy(rows,[],len(hist));policies["always"]=policy(rows,[r["id"] for r in rows],len(hist))
    truth={r["id"]:int(r["utility"]>0) for r in rows}
    gen=l.events[0];fc=l.events[1]
    observed=l.append("ADVANCE","r26-realized",{"parents":[gen["id"]],"checkpoint_sha256":sha(canonical(m)),"evidence_sha256":nimb.digest(truth),"outcome":"OBSERVED"})
    resolve=l.append("RESOLVE","r26-resolution",{"forecast":fc["id"],"observed_state":observed["id"]})
    write(out/"journal.json",l.document());require(nimb.load(out/"journal.json",l.tip).tip==l.tip,"NIMB_REPLAY")
    learned=policies["learned"];gain=learned["net_successes"]>0
    qualified=gain and learned["protected_losses"]==0 and all(learned["successes"]>policies[k]["successes"] for k in ("random","rule","frozen"))
    require(sha(canonical(parent))==w["parent_parameter_sha256"],"PARENT_MUTATED")
    report={"schema":"janus.agape.r26.causal_value.result.v1","run_id":f["run_id"],"change_sha":f["change_sha"],
        "forecast_sha256":sha((src/"forecast.json").read_bytes()),"weights_file_sha256":f["weights_file_sha256"],
        "pairs":len(rows),"positive_paired_effects":sum(r["utility"]>0 for r in rows),"negative_paired_effects":sum(r["utility"]<0 for r in rows),
        "policy_metrics":policies,"brier_learned":brier(f["predictions"],rows),"brier_frozen":brier(f["frozen_scores"],rows),
        "neural_weights_updated":True,"parent_unchanged":True,"forecast_resolve_status":resolve["value"]["status"],"nimb_tip":l.tip,
        "causal_acquisition_gain_in_controlled_workload":gain,"qualified_over_all_budget_matched_controls":qualified,
        "source_inventory":f["source_inventory"],"provider_calls":0,"gs":None,"production_admitted":False,"independent_custody":False,
        "limitations":["One original software failure family; controlled callback fixtures, not production traffic or independent task families.",
           "Original BEETLE discovery triage separate from causal label acquisition; historical MonkeyPatcher history is the intervention.",
           "SIMPTOMAT diagnostic adapter uses actual earlier probe; native synthetic-only SIMPTOMAT model not used on real software tasks.",
           "Original AGAPE model clone trained with original update; prior protected route unchanged, no production admission.",
           "Original metric trend used inside MonkeyPatcher; full native TACHYON/AIFC/AUTODIDACT/KEY-ROWAN/SAMURAI/SNAP not independently integrated.",
           "Equal logical bytes and acquisition counts, not equal CPU wall time; no network-provider calls."]}
    sys.path.insert(0,str(a.inputs/"ego"/"research/ego"));from critic import review
    report["ego_shadow"]=review(f["change_sha"],{"CONTINUAL_LEARNING":{"verdict":"PASS" if qualified else "FAIL","receipt_sha256":sha(canonical(report)),"change_sha":f["change_sha"]}})
    write(out/"rows.json",rows);write(out/"report.json",report)
    print("R26_RESULT "+json.dumps(report),flush=True)
def main():
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","RUNNER")
    logging.disable(logging.CRITICAL)
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("fit","exam"));p.add_argument("--inputs",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--pre",type=Path)
    a=p.parse_args();(fit if a.mode=="fit" else exam)(a)
if __name__=="__main__":main()

"""R3.1 frozen four-action allocation pilot on actual registry records and native weights."""
import json, math, os, statistics as st, sys, time, subprocess
from pathlib import Path
from tools import tachyon_temporal_causal_r3 as r
OUT=Path("runtime/temporal-allocation-r31")
r.OUT=OUT
PRIOR_RUN=48948940893
POLICY="42d01ef8a9e25c1349f02f7939323e1372ba44448af35dc54a225760e4c11230"
REPORT="d8d33042adb8708a391e58d4f5ef5c7728853d187ed73507abbbf7734772a63c"
ACTIONS=("ACQUIRE","TRAIN","REFLECT","KEEP")
SEEDS=(53111,53112)
STEPS=24
def freeze():
    p=r.only("runtime/prior","policy.json");report=r.only("runtime/prior","report.json");e=r.only("runtime/prior","exam.json")
    r.require(r.sha(r.canon(p))==POLICY and r.sha(r.canon(report))==REPORT and e["policy_sha256"]==POLICY and e["report_sha256"]==REPORT,"PRIOR_BINDING")
    r.require(e["status"]=="REAL_PAIRED_PILOT__INDEPENDENT_REPLICATION_HOLD" and len(report["shards"])==2,"PRIOR_SCOPE")
    state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_bytes())
    r.require(state["checkpoint_sha256"]==p["parent"],"PARENT_CHANGED_HOLD")
    previous={k:[t["arms"][k] for s in report["shards"] for t in s["trials"]] for k in ("A","L")}
    forecasts={}
    for k,arm in (("TRAIN","A"),("REFLECT","L")):
        values=previous[arm]
        forecasts[k]={"mean_candidate_utility":st.mean(x["utility"] for x in values),"mean_training_seconds":st.mean(x["training_seconds"] for x in values),"mean_utility_per_training_second":st.mean(x["utility_per_training_second"] for x in values),"gate_passes":sum(x["gate"]["promote"] for x in values),"observations":len(values)}
    forecasts["ACQUIRE"]={"mean_candidate_utility":None,"mean_training_seconds":None,"mean_utility_per_training_second":None,"reason":"NO_PAIRED_ACQUISITION_HISTORY"}
    forecasts["KEEP"]={"mean_candidate_utility":0.,"mean_training_seconds":0.,"mean_utility_per_training_second":None,"reason":"NO_UPDATES"}
    # Compare only evidence-supported actions. Exploration is separate from exploitation.
    eligible=[k for k in ("TRAIN","REFLECT") if forecasts[k]["gate_passes"]==4 and forecasts[k]["mean_candidate_utility"]>0]
    chosen=max(eligible,key=lambda k:forecasts[k]["mean_utility_per_training_second"]) if eligible else "KEEP"
    old_train=[s["ids"][0] for s in report["shards"]]
    blocked=set(p["excluded_hashes"])
    for s in report["shards"]:
        for ids in s["ids"]:blocked.update(ids)
    questions=[{"action":"ACQUIRE","question":"Does retrieving previously unused registry records improve heldout loss versus reusing previous training records at the same update count and learning rate?","contrast":"ACQUIRE vs REFLECT"},
        {"action":"REFLECT","question":"Does the inherited conservative learning rate improve candidate utility on old knowledge?","contrast":"REFLECT vs TRAIN"},
        {"action":"KEEP","question":"Does any action pass the original native dual protection gate with measurable benefit?","contrast":"all training arms vs unchanged parent"}]
    policy={"schema":"janus.temporal.allocation.r31.policy","parent":p["parent"],"contract":p["contract"],"prior_run":PRIOR_RUN,"prior_report":REPORT,"forecasts":forecasts,"selected":chosen,"exploration":"ACQUIRE","production":"KEEP","old_train":old_train,"excluded_hashes":sorted(blocked),"excluded_paths":p["excluded_paths"],"questions":questions,"seeds":list(SEEDS),"steps":STEPS,"run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"]}
    r.write("policy.json",policy)
    print("R31_FREEZE",json.dumps({"selected":chosen,"forecasts":forecasts,"questions":len(questions),"seal":r.sha(r.canon(policy))}),flush=True)
def probe():
    import copy,torch
    from janus_model import corpus,train_registry as n
    from janus_model.extensions.native_continuity import batch_digest
    p=r.read("policy.json")
    r.require(p["run"]==os.environ["GITHUB_RUN_ID"] and p["commit"]==os.environ["GITHUB_SHA"],"POLICY_SCOPE")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    parent,_=n.load_checkpoint("janus_model/checkpoints/promoted.pt",expected_sha256=p["parent"])
    contract=n.contract_identity(Path(n.DEFAULT_ANCHOR))
    r.require(contract["contract_sha256"]==p["contract"],"CONTRACT")
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    reg=Path("runtime/meta-registry")
    blocked=set(p["excluded_hashes"]);paths=set(p["excluded_paths"])
    old=[set(v) for v in p["old_train"]]
    data=[[bytearray(),bytearray(),bytearray()] for _ in range(2)]
    ids=[[[],[],[]] for _ in range(2)]
    caps=(200000,200000,100000)
    t0=time.monotonic_ns()
    for path in corpus.iter_source_files(reg):
        if path.is_symlink() or not 0<path.stat().st_size<=100000:continue
        raw=path.read_bytes();h=r.sha(raw);rel=path.relative_to(reg).as_posix()
        if h in old[0] or h in old[1]:
            shard=0 if h in old[0] else 1;idx=0
        else:
            if h in blocked or rel in paths:continue
            shard=int(h[8:10],16)%2;idx=1+int(int(h[:8],16)%5==0)
        if h in ids[shard][idx]:continue
        clean=corpus.scrub(raw.decode("utf-8",errors="replace")).encode()
        if not clean or len(data[shard][idx])+len(clean)+1>caps[idx]:continue
        data[shard][idx].extend(clean+b"\n");ids[shard][idx].append(h);blocked.add(h)
        if all(len(data[s][i])>=caps[i]*.8 for s in range(2) for i in range(3)):break
    retrieval=(time.monotonic_ns()-t0)/1e9
    sizes=[[len(v) for v in s] for s in data]
    if not all(sizes[s][i]>=(50000,50000,10000)[i] and len(ids[s][i])>=2 for s in range(2) for i in range(3)):
        r.write("report.json",{"status":"HOLD_CORPUS_COVERAGE","policy_sha256":r.sha(r.canon(p)),"sizes":sizes,"gs_delta":0})
        print("R31_HOLD",sizes,flush=True);return
    result=[]
    for shard in range(2):
        # Equalize training byte budget so the intervention is corpus choice rather than size.
        budget=min(len(data[shard][0]),len(data[shard][1]))
        data[shard][0]=data[shard][0][:budget];data[shard][1]=data[shard][1][:budget]
        streams=[]
        for i,b in enumerate(data[shard]):
            path=OUT/f"data-{shard}-{i}.txt";path.write_bytes(b);streams.append(n.tokens(path))
        known,fresh,hold=streams
        @torch.no_grad()
        def evaluate(model):
            return [n.eval_loss(model,v,n.EVAL_BATCHES,n.EVAL_BATCH_SIZE,int(contract[k]["seed"])) for k,v in (("adaptive",hold),("anchor",anchor))]
        base=evaluate(parent);trials=[]
        for j,seed in enumerate(SEEDS):
            arms={};order=list(ACTIONS[:3]);shift=(shard+j)%3;order=order[shift:]+order[:shift]
            for action in order:
                n.seed_everything(seed);model=copy.deepcopy(parent).train()
                opt=torch.optim.AdamW(model.parameters(),lr=.0003 if action=="TRAIN" else .00003,weight_decay=.01)
                gen=torch.Generator().manual_seed(seed+1)
                batch=[];stream=fresh if action=="ACQUIRE" else known
                t0=time.monotonic_ns()
                for i in range(STEPS):
                    x,y=n.batch_from(stream,12,model.config.context_length,gen)
                    batch.append(batch_digest(x,y));logits,loss=model(x,y)
                    n.maat_guarded_step(model,opt,logits,loss,i+1)
                sec=(time.monotonic_ns()-t0)/1e9
                r.require(sec>0 and math.isfinite(sec),"CLOCK")
                t0=time.monotonic_ns();ev=evaluate(model);eval_sec=(time.monotonic_ns()-t0)/1e9
                gate=n.promotion_gate(candidate_loss=ev[0],incumbent_loss=base[0],candidate_anchor_loss=ev[1],incumbent_anchor_loss=base[1])
                delta=[a/b-1 for a,b in zip(ev,base)]
                u=max(0.,-min(delta)) if gate["promote"] else 0.
                arms[action]={"losses":ev,"delta":delta,"gate":gate,"training_seconds":sec,"evaluation_seconds":eval_sec,"utility":u,"steps":STEPS,"batch_sha256":r.sha(r.canon(batch))}
            r.require(arms["TRAIN"]["batch_sha256"]==arms["REFLECT"]["batch_sha256"],"METHOD_BATCH_PAIR")
            arms["KEEP"]={"losses":base,"delta":[0.,0.],"utility":0.,"training_seconds":0.,"evaluation_seconds":0.,"steps":0,"gate":None}
            trials.append({"seed":seed,"arms":arms,"order":order})
        result.append({"shard":shard,"ids":ids[shard],"bytes":[len(v) for v in data[shard]],"corpus_sha256":[r.sha(bytes(v)) for v in data[shard]],"base":base,"trials":trials})
    r.write("report.json",{"status":"REAL_FOUR_ACTION_PILOT","policy_sha256":r.sha(r.canon(p)),"registry":subprocess.check_output(["git","-C",str(reg),"rev-parse","HEAD"],text=True).strip(),"shared_registry_scan_seconds":retrieval,"shards":result,"gs_delta":0})
def examine():
    p=r.read("policy.json");report=r.read("report.json")
    r.require(report["policy_sha256"]==r.sha(r.canon(p)),"POLICY_BINDING")
    if report["status"]!="REAL_FOUR_ACTION_PILOT":
        r.write("exam.json",report);print("R31_RESULT",json.dumps(report),flush=True);return
    seen=set(p["excluded_hashes"]);trials=[]
    r.require(len(report["shards"])==2,"SHARDS")
    for s in report["shards"]:
        i=s["shard"];old,new,hold=s["ids"]
        r.require(set(old)<=set(p["old_train"][i]) and s["bytes"][0]==s["bytes"][1],"OLD_SCOPE")
        for group in (new,hold):
            r.require(len(group)==len(set(group)) and not seen.intersection(group),"HOLDOUT_OR_REPLAY")
            seen.update(group)
        r.require([t["seed"] for t in s["trials"]]==list(SEEDS),"SEEDS")
        for t in s["trials"]:
            a=t["arms"];r.require(set(a)==set(ACTIONS) and a["TRAIN"]["batch_sha256"]==a["REFLECT"]["batch_sha256"],"PAIR")
            for k,v in a.items():
                r.require(v["delta"]==[x/b-1 for x,b in zip(v["losses"],s["base"])],"LOSS_DELTA")
                if k=="KEEP":
                    r.require(v["steps"]==v["utility"]==v["training_seconds"]==0,"KEEP");continue
                g=v["gate"];r.require(g["promote"]==bool(g["adaptive_ok"] and g["anchor_ok"] and g["adaptive_nonregression"] and g["anchor_nonregression"] and g["meaningful_improvement"]),"GATE")
                r.require(v["steps"]==STEPS and v["training_seconds"]>0 and v["utility"]==(max(0.,-min(v["delta"])) if g["promote"] else 0.),"UTILITY")
            trials.append(a)
    summary={}
    for k in ACTIONS:
        rows=[t[k] for t in trials];u=sum(x["utility"] for x in rows);sec=sum(x["training_seconds"] for x in rows);ev=sum(x["evaluation_seconds"] for x in rows)
        summary[k]={"gate_passes":sum(bool(x["gate"] and x["gate"]["promote"]) for x in rows),"total_candidate_utility":u,"training_seconds":sec,"evaluation_seconds":ev,"utility_per_training_second":u/sec if sec else None,"utility_per_training_and_eval_second":u/(sec+ev) if sec+ev else None}
    # Shared scan not separately attributable; conservative charge-all sensitivity for ACQUIRE.
    a=summary["ACQUIRE"];a["utility_per_second_charge_full_shared_scan"]=a["total_candidate_utility"]/(a["training_seconds"]+a["evaluation_seconds"]+report["shared_registry_scan_seconds"])
    choice=p["selected"]
    output={"schema":"janus.temporal.allocation.r31.exam","status":"FOUR_ACTION_REAL_PILOT__FRESH_REPLICATION_HOLD","selected_before_data":choice,"unknown_action_before_data":"ACQUIRE","trials":len(trials),"summary":summary,"shared_registry_scan_seconds":report["shared_registry_scan_seconds"],"policy_sha256":r.sha(r.canon(p)),"report_sha256":r.sha(r.canon(report)),"mean_per_trial_regret_vs_best_candidate_utility":st.mean(max(v["utility"] for v in t.values())-t[choice]["utility"] for t in trials),"acquire_beats_reflect":sum(t["ACQUIRE"]["utility"]>t["REFLECT"]["utility"] for t in trials),"reflect_beats_train":sum(t["REFLECT"]["utility"]>t["TRAIN"]["utility"] for t in trials),"production":"KEEP","gs_delta":0,"claim_ceiling":"registry acquisition proxy, reflection via inherited learning-rate policy, two corpus shards, candidate loss utility only; no independent EGO attestation, no trained allocation network, no native weight promotion"}
    r.write("exam.json",output);print("R31_RESULT",json.dumps(output,sort_keys=True),flush=True)
if __name__=="__main__":
    {"freeze":freeze,"probe":probe,"examine":examine}[sys.argv[1]]()

"""R3: frozen inherited method choice, paired actual native updates and clock costs.
Shadow candidates only; no checkpoint writes, no external intelligence.
"""
import hashlib,json,math,os,statistics as st,sys,time
from pathlib import Path
OUT=Path("runtime/temporal-causal-r3")
HISTORY=Path("demiurge/conductor/evidence/RIVER_R46_48876940728.json")
HISTORY_BLOB="4516efba553333968af6bde4fbdb1539e63df8d0"
STEPS=24
SEEDS=(53101,53102)
ARMS={"A":.0003,"L":.00003}
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def require(ok,reason):
    if not ok:raise ValueError(reason)
def write(name,x):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_bytes(canon(x))
def read(name):return json.loads((OUT/name).read_bytes())
def only(root,name):
    a=list(Path(root).rglob(name));require(len(a)==1,"MISSING_OR_AMBIGUOUS:"+name)
    return json.loads(a[0].read_bytes())
def freeze():
    raw=HISTORY.read_bytes()
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==HISTORY_BLOB,"HISTORY_BLOB")
    old=json.loads(raw)
    prior=only("runtime/prior","policy.json")
    report=only("runtime/prior","report.json")
    require(report["schema"]=="janus.river.r46" and report["policy"]==sha(canon(prior)) and old["parent"]==prior["parent"] and len(report["shards"])==2,"R46_BINDING")
    for i,s in enumerate(report["shards"]):
        require(s["summary"]==old["shards"][i],"R46_SUMMARY")
    state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_bytes())
    require(state["checkpoint_sha256"]==old["parent"],"PARENT_CHANGED_HOLD")
    # Prior outcomes only. Select least worst relative loss change, not an approved method.
    score={k:st.mean(max(s[k]["delta"][:2]) for s in old["shards"]) for k in ARMS}
    choice=min(score,key=score.get)
    excluded=set(prior["exclude_hash"])
    for s in report["shards"]:
        for group in s["ids"]:excluded.update(group)
    p={"schema":"janus.temporal.causal.r3.policy","prior_run":old["run"],"prior_history_blob":HISTORY_BLOB,"prior_report_sha256":sha(canon(report)),"parent":old["parent"],"contract":prior["contract"],"scores":score,"exploration_arm":choice,"production_decision":"KEEP","steps":STEPS,"seeds":list(SEEDS),"excluded_hashes":sorted(excluded),"excluded_paths":prior["exclude_path"],"run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"scope":"fixed optimizer update budget; measure elapsed time independently; no equal-wall-time claim"}
    write("policy.json",p)
    print("R3_FREEZE",json.dumps({"choice":choice,"scores":score,"excluded":len(excluded),"seal":sha(canon(p))}),flush=True)
def probe():
    import copy,torch
    from janus_model import corpus,train_registry as n
    from janus_model.extensions.native_continuity import batch_digest
    p=read("policy.json")
    require(p["run"]==os.environ["GITHUB_RUN_ID"] and p["commit"]==os.environ["GITHUB_SHA"],"POLICY_RUN")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    parent,_=n.load_checkpoint("janus_model/checkpoints/promoted.pt",expected_sha256=p["parent"])
    contract=n.contract_identity(Path(n.DEFAULT_ANCHOR))
    require(contract["contract_sha256"]==p["contract"],"CONTRACT")
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    reg=Path("runtime/meta-registry")
    blocked=set(p["excluded_hashes"]);paths=set(p["excluded_paths"])
    buckets=[[bytearray(),bytearray()] for _ in range(2)]
    ids=[[[],[]] for _ in range(2)]
    caps=(400000,100000)
    for path in corpus.iter_source_files(reg):
        rel=path.relative_to(reg).as_posix()
        if rel in paths or path.is_symlink() or not 0<path.stat().st_size<=100000:continue
        raw=path.read_bytes();h=sha(raw)
        if h in blocked:continue
        shard=int(h[8:10],16)%2;idx=int(int(h[:8],16)%5==0)
        clean=corpus.scrub(raw.decode("utf-8",errors="replace")).encode()
        if not clean or len(buckets[shard][idx])+len(clean)+1>caps[idx]:continue
        buckets[shard][idx].extend(clean+b"\n");ids[shard][idx].append(h);blocked.add(h)
        if all(len(buckets[s][i])>=caps[i]*.8 for s in range(2) for i in range(2)):break
    if not all(len(buckets[s][i])>=(50000,10000)[i] and len(ids[s][i])>=2 for s in range(2) for i in range(2)):
        write("report.json",{"status":"HOLD_FRESH_CORPUS_TOO_SMALL","policy_sha256":sha(canon(p)),"sizes":[[len(x) for x in s] for s in buckets],"gs_delta":0})
        return
    results=[]
    for shard in range(2):
        streams=[]
        for i,b in enumerate(buckets[shard]):
            path=OUT/f"corpus-{shard}-{i}.txt";path.write_bytes(b);streams.append(n.tokens(path))
        train,hold=streams
        @torch.no_grad()
        def evaluate(model):
            return [n.eval_loss(model,stream,n.EVAL_BATCHES,n.EVAL_BATCH_SIZE,int(contract[key]["seed"])) for key,stream in (("adaptive",hold),("anchor",anchor))]
        base=evaluate(parent);trials=[]
        for j,seed in enumerate(SEEDS):
            arms={};reference=None
            # Counterbalance order to reduce warmup bias. Exact matched batch sequence.
            for k in (("A","L") if (j+shard)%2==0 else ("L","A")):
                n.seed_everything(seed);model=copy.deepcopy(parent).train()
                opt=torch.optim.AdamW(model.parameters(),lr=ARMS[k],weight_decay=.01)
                gen=torch.Generator().manual_seed(seed+1)
                hashes=[];losses=[];t0=time.monotonic_ns()
                for i in range(STEPS):
                    x,y=n.batch_from(train,12,model.config.context_length,gen)
                    hashes.append(batch_digest(x,y))
                    logits,loss=model(x,y)
                    losses.append(n.maat_guarded_step(model,opt,logits,loss,i+1))
                seconds=(time.monotonic_ns()-t0)/1e9
                require(seconds>0 and math.isfinite(seconds),"CLOCK")
                if reference is None:reference=hashes
                require(reference==hashes,"PAIRED_BATCHES")
                ev=evaluate(model)
                gate=n.promotion_gate(candidate_loss=ev[0],incumbent_loss=base[0],candidate_anchor_loss=ev[1],incumbent_anchor_loss=base[1])
                delta=[a/b-1 for a,b in zip(ev,base)]
                # A candidate's utility is zero unless both native protection gates pass.
                utility=max(0.,-min(delta)) if gate["promote"] else 0.
                arms[k]={"losses":ev,"delta":delta,"gate":gate,"training_seconds":seconds,"training_steps":STEPS,"utility":utility,"utility_per_training_second":utility/seconds,"batch_sha256":sha(canon(hashes))}
            trials.append({"seed":seed,"arms":arms})
        results.append({"shard":shard,"ids":ids[shard],"corpus_sha256":[sha(bytes(x)) for x in buckets[shard]],"base":base,"trials":trials})
    write("report.json",{"status":"PAIRED_REAL_SHADOW_EXAM","policy_sha256":sha(canon(p)),"shards":results,"production_authority":False,"gs_delta":0})
    print("R3_PROBE",json.dumps([{"shard":s["shard"],"trials":len(s["trials"]),"gates":{k:sum(t["arms"][k]["gate"]["promote"] for t in s["trials"]) for k in ARMS}} for s in results]),flush=True)
def examine():
    p=read("policy.json");r=read("report.json")
    require(r["policy_sha256"]==sha(canon(p)),"POLICY_BINDING")
    if r["status"]!="PAIRED_REAL_SHADOW_EXAM":
        write("exam.json",r);print("R3_RESULT",json.dumps(r),flush=True);return
    seen=set(p["excluded_hashes"]);trials=[];selected=p["exploration_arm"]
    require(len(r["shards"])==2,"SHARD_COUNT")
    for s in r["shards"]:
        for ids in s["ids"]:
            require(len(ids)==len(set(ids)) and not seen.intersection(ids),"CORPUS_REUSE")
            seen.update(ids)
        require([t["seed"] for t in s["trials"]]==list(SEEDS),"SEED_SCOPE")
        for t in s["trials"]:
            a=t["arms"];require(set(a)==set(ARMS) and a["A"]["batch_sha256"]==a["L"]["batch_sha256"],"PAIR_SCOPE")
            for k,v in a.items():
                require(v["training_steps"]==STEPS and v["training_seconds"]>0 and v["delta"]==[x/b-1 for x,b in zip(v["losses"],s["base"])],"METRIC_BINDING")
                # independently re-evaluate existing gate fields; does not attest evaluator independence.
                require(v["gate"]["promote"]==bool(v["gate"]["adaptive_ok"] and v["gate"]["anchor_ok"] and v["gate"]["meaningful_improvement"] and v["gate"]["adaptive_nonregression"] and v["gate"]["anchor_nonregression"]),"GATE_BINDING")
                u=max(0.,-min(v["delta"])) if v["gate"]["promote"] else 0.
                require(v["utility"]==u and v["utility_per_training_second"]==u/v["training_seconds"],"UTILITY_BINDING")
            trials.append(a)
    summary={k:{"native_gate_passes":sum(t[k]["gate"]["promote"] for t in trials),"mean_relative_adaptive_change":st.mean(t[k]["delta"][0] for t in trials),"mean_relative_anchor_change":st.mean(t[k]["delta"][1] for t in trials),"total_training_seconds":sum(t[k]["training_seconds"] for t in trials),"total_candidate_utility":sum(t[k]["utility"] for t in trials),"mean_utility_per_second":st.mean(t[k]["utility_per_training_second"] for t in trials)} for k in ARMS}
    result={"schema":"janus.temporal.causal.r3.exam","status":"REAL_PAIRED_PILOT__INDEPENDENT_REPLICATION_HOLD","policy_sha256":sha(canon(p)),"report_sha256":sha(canon(r)),"selected_before_experiment":selected,"paired_trials":len(trials),"matched_steps_per_arm":STEPS,"summary":summary,"keep_control":{"training_seconds":0,"candidate_utility":0,"utility_per_second":None},"selected_beats_A_pairs":sum(t[selected]["utility_per_training_second"]>t["A"]["utility_per_training_second"] for t in trials),"production_decision":"KEEP","production_authority":False,"gs_delta":0,"claim_ceiling":"actual matched optimizer updates, not equal elapsed budget; observed candidate utility proxy, not proof of transferable skill; only two corpus shards; EGO independent admission pending"}
    write("exam.json",result);print("R3_RESULT",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    {"freeze":freeze,"probe":probe,"examine":examine}[sys.argv[1]]()

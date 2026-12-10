"""GRAF protected assimilation: matched full vs LoRA x projection.
Original GRAF admission and Mass Entity R1.4 LoRA functions; research only.
"""
import copy, hashlib, importlib.util, json, os, math, sys, struct
from pathlib import Path
import torch
from janus_model import train_registry as native
from janus_model.eval_contract import DEFAULT_ANCHOR, EVAL_BATCHES, EVAL_BATCH_SIZE, contract_identity
from janus_model.extensions.temporal_address import seal, verified
from tools import graf_causal_nutrition_r13a as graf

OUT=Path("runtime/assimilation")
SRC=OUT/"sealed"
ARMS=("lora-root-predictive-protected","lora-inherited-guarded-protected","lora-inherited-predictive-protected")
SEEDS=(13701,13702,13703)
STEPS=96
BATCH=4
RANK=8
LR=.0003
PARENT=Path("janus_model/checkpoints/promoted.pt")
ANCESTOR=Path("inputs/ancestor/research/nimb_graf_assimilation/48549235535-1")
OLD=Path("inputs/old-sealed")
ADAPTER="13601-lora-predictive-protected-adapter.json"
ANCESTOR_MANIFEST="c53ae9a2bad8132867e9718e01296ab5dda647a4496c4e474ace3189083cf8bb"
ANCESTOR_TENSOR="953cadf200b5c926229af8ff2651f06bc08db696101f78af572953f080a886db"
def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f: json.dump(x,f,sort_keys=True,allow_nan=False);f.write("\n")
def stream(raw): return torch.tensor(list(raw),dtype=torch.long)
def original():
    p=Path("inputs/plasticity/tools/mass_entity_r14_protected_plasticity.py")
    spec=importlib.util.spec_from_file_location("original_plasticity",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def setup():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    graf.policy()
def ancestor():
    manifest=read(ANCESTOR/"manifest.json")
    req(verified(manifest) and manifest["sha256"]==ANCESTOR_MANIFEST and manifest["parent"]==graf.PIN and not manifest["production_promoted"],"ANCESTOR_MANIFEST")
    for n in ("contract.json","result.json",ADAPTER):
        req(sha(ANCESTOR/n)==manifest["files"][n],"ANCESTOR_BYTES")
    c=read(ANCESTOR/"contract.json");r=read(ANCESTOR/"result.json")
    req(verified(c) and verified(r) and r["plan"]==c["sha256"],"ANCESTOR_RECEIPT")
    row=next(x for x in r["rows"] if x["seed"]==13601 and x["arm"]=="lora-predictive-protected")
    req(row["research_gate_pass"] and row["restored"] and row["tensor_sha256"]==ANCESTOR_TENSOR and row["adapter_sha256"]==manifest["files"][ADAPTER],"ANCESTOR_ADMISSION")
    return c,row
def inherited(root,m):
    c,row=ancestor();a=read(ANCESTOR/ADAPTER)
    req(a["parent"]==graf.PIN and a["rank"]==RANK,"ANCESTOR_ADAPTER")
    def build():
        model=copy.deepcopy(root);params=m.attach(model,RANK)
        req(set(params)==set(a["parameters"]),"ANCESTOR_KEYS")
        with torch.no_grad():
            for k,v in params.items():
                z=torch.tensor(a["parameters"][k],dtype=v.dtype)
                req(z.shape==v.shape and bool(torch.isfinite(z).all()),"ANCESTOR_SHAPE");v.copy_(z)
        return model,params
    # Independently attach for verification: never deepcopy parametrized module classes.
    merged,_=build();m.merge(merged)
    req(m.tensorhash(merged)==ANCESTOR_TENSOR,"ANCESTOR_RECONSTRUCTION")
    return build()
def prepare():
    setup()
    p=graf.plan()
    req(p["eligible"] and p["topic"]!="retrocausality","GRAF_NEW_TOPIC_REQUIRED")
    prior,_=ancestor()
    for n,h in prior["files"].items():
        if n.startswith("domain-"):
            req(sha(OLD/n)==h,"OLD_DOMAIN_BYTES")
    old_train=[(OLD/n).read_bytes() for n in sorted(prior["files"]) if n.startswith("domain-train-")]
    old_test=[(OLD/n).read_bytes() for n in sorted(prior["files"]) if n.startswith("domain-test-")]
    req(old_train and old_test,"OLD_DOMAIN_REQUIRED")
    SRC.mkdir(parents=True,exist_ok=False)
    base=graf.files()["control_train"].read_text(encoding="utf-8").encode()
    full=graf.files()["knowledge_train"].read_text(encoding="utf-8").encode()
    hold=graf.files()["holdout"].read_text(encoding="utf-8").encode()
    # Original content spans are normalized byte positions plus BOS.
    train=[];test=[]
    for a,b in p["content_spans"]:
        data=full[a-1:b-1];cut=len(data)*3//4
        if cut<256 or len(data)-cut<256:continue
        # Reject exact duplicate heldout windows in any training input.
        suffix=data[cut:]
        if any(suffix[i:i+128] in base for i in range(0,len(suffix)-127,64)):continue
        if any(data[i:i+128] in old for old in old_train+old_test for i in range(0,len(data)-127,64)):continue
        train.append(data[:cut]);test.append(suffix)
    req(train and test,"NO_NONOVERLAPPING_DOMAIN_SPLIT")
    # Keep document boundaries in sampling. No heldout bytes in source training.
    for i,raw in enumerate(train):(SRC/f"domain-train-{i}.bin").write_bytes(raw)
    for i,raw in enumerate(test):(SRC/f"domain-test-{i}.bin").write_bytes(raw)
    for raw in test:
        req(not any(raw[i:i+128] in tr for tr in train for i in range(0,len(raw)-127,64)),"DOMAIN_LEAK")
    for i,raw in enumerate(old_train):
        # Fixed old training-source replay; old test remains exam-only.
        (SRC/f"old-train-{i}.bin").write_bytes(raw)
    for i,raw in enumerate(old_test):
        req(not any(raw[j:j+128] in tr for tr in train for j in range(0,len(raw)-127,64)),"OLD_TEST_LEAK")
        (SRC/f"old-test-{i}.bin").write_bytes(raw)
    # Reserve training-source development windows; final evaluation remains untouched.
    req(len(base)>65536,"REPLAY_SIZE")
    (SRC/"replay.bin").write_bytes(base[:-16384])
    (SRC/"replay-dev.bin").write_bytes(base[-16384:])
    (SRC/"general.bin").write_bytes(hold)
    (SRC/"anchor.bin").write_bytes(Path(DEFAULT_ANCHOR).read_bytes())
    contract=seal({"schema":"janus.graf.cumulative_plasticity.r13","run_id":os.environ["GITHUB_RUN_ID"],
      "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],
      "parent":graf.PIN,"graf_precommit":p["sha256"],"source_commit":p["source_commit"],
      "files":{f.name:sha(f) for f in sorted(SRC.glob("*.bin"))},
      "arms":list(ARMS),"seeds":list(SEEDS),"steps":STEPS,"batch":BATCH,"rank":RANK,"lr":LR,
      "eval_contract":contract_identity(Path(DEFAULT_ANCHOR))["contract_sha256"],
      "hypothesis":"inherited adapter can acquire distinct source material without degrading old domain or root protected metrics",
      "ancestor_manifest":ANCESTOR_MANIFEST,"ancestor_tensor":ANCESTOR_TENSOR,"ancestor_run":"48549235535","new_topic":p["topic"],
      "tachyon_status":"FROZEN_HISTORICAL_MLP_AND_BASELINE_SELECTION_PER_TARGET",
      "historical_archive":"aaf95d934a2b2f3ad5eda201988f032c5fe94ece",
      "samurai_status":"R14_PROJECTION_MECHANISM_NOT_ORIGINAL_ORGAN_ATTESTATION",
      "selection":"predeclared primary lora-inherited-predictive-protected; no production promotion; no post-hoc winner",
      "control_policy":"root predictive vs inherited guarded vs inherited predictive; same old/general replay draws and new examples; old-domain replay every other block; no final holdout feedback",
      "domain_limit":"within admitted documents byte intervals, exact window overlap screening, not independent document novelty",
      "paid_calls":0,"authority_delta":0})
    write(SRC/"contract.json",contract)
    print("ASSIMILATION_PLAN",json.dumps(contract),flush=True)
def contract():
    p=read(SRC/"contract.json")
    req(verified(p) and p["run_id"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and p["head"]==os.environ["GITHUB_SHA"],"PLAN")
    req(p["arms"]==list(ARMS) and p["seeds"]==list(SEEDS) and p["steps"]==STEPS and p["parent"]==graf.PIN,"PLAN_CONFIG")
    req(all(sha(SRC/n)==h for n,h in p["files"].items()),"DATA_HASH")
    return p
def dot(a,b): return sum((x*y).sum() for x,y in zip(a,b))
def trace_bytes(t):return struct.pack("<"+"q"*t.numel(),*t.reshape(-1).tolist())
def development(model,replay,domains):
    return [native.eval_loss(model,replay,4,4,2711),sum(native.eval_loss(model,d,4,4,2712+i) for i,d in enumerate(domains))/len(domains)]
def forecast_features(arm,block,lr,ratio,cap,state,initial,last):
    return [0.,0.,1.]+[block/12,lr/.0003,ratio/3,cap/.015,(state[0]-initial[0])*10,(state[1]-initial[1])*10,*last]
HISTORY=Path("inputs/history/research/nimb_graf_assimilation/48547802568-1")
def fit_tachyon():
    import numpy as np
    from tachyon_engine import TachyonEngine
    manifest=read(HISTORY/"manifest.json")
    req(verified(manifest) and manifest["sha256"]=="380e8c98433e180ed9afbae766973207242dc7eda66348c23a7e6229bae8e965" and manifest["parent"]==graf.PIN,"HISTORY_MANIFEST")
    for name in ("tachyon-observations.json","tachyon-fit-boundary.json","tachyon-weights.json","result.json"):
        req(sha(HISTORY/name)==manifest["files"][name],"HISTORY_BYTES")
    rows=read(HISTORY/"tachyon-observations.json")
    req(len(rows)==108 and [r["seed"] for r in rows[:72]]==[13501]*36+[13502]*36 and all(r["seed"]==13503 for r in rows[72:]),"HISTORY_SPLIT")
    engine=TachyonEngine.__new__(TachyonEngine)
    engine.dataset=[(np.asarray(r["features"],dtype=float),np.asarray(r["outcome"],dtype=float)) for r in rows[:72]]
    engine.model_path=str(OUT/"shadow-local.pkl");engine.model=None;engine.trained=False
    req(engine.train() is True,"TACHYON_TRAIN")
    weights=[{"coefs":[v.tolist() for v in e.coefs_],"intercepts":[v.tolist() for v in e.intercepts_]} for e in engine.model.estimators_]
    write(SRC/"tachyon-weights.json",{"source_sha256":sha(Path("tachyon_engine.py")),"training_blocks":72,"weights":weights})
    Path(engine.model_path).unlink()
    def candidates(r):
        return {"mlp":[float(v) for v in engine.model.predict(np.asarray([r["features"]],dtype=float))[0]],"zero":[0.,0.],"previous":r["previous_delta_baseline"]}
    validation=rows[72:]
    errors={k:[sum(abs(candidates(r)[k][j]-r["outcome"][j]) for r in validation)/36 for j in range(2)] for k in ("mlp","zero","previous")}
    selected=[min(errors,key=lambda k:errors[k][j]) for j in range(2)]
    # one-sided empirical residual guard, not a calibrated confidence interval.
    residual=sorted(r["outcome"][0]-candidates(r)[selected[0]][0] for r in validation)
    margin=max(0.,residual[math.ceil(.9*len(residual))-1])
    b=seal({"history_manifest":manifest["sha256"],"historical_fit":72,"historical_selection":36,"selected":selected,"historical_mae":errors,"risk_margin":margin,"weights_sha256":sha(SRC/"tachyon-weights.json"),"new_test_outcomes_seen":False})
    write(SRC/"tachyon-fit-boundary.json",b)
    return engine,b
def train():
    setup();p=contract();m=original()
    sys.path.insert(0,str(Path("inputs/swarm/tools").resolve()))
    from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
    swarm=KenshiSpiralSwarmRuntime()
    swarm.register_agent("GRAF_SOURCE","MEMORY_PROVIDER",lineage_id="JANUS:GRAF",local_state={"plan":p["sha256"]})
    swarm.register_agent("ASSIMILATOR","NEURAL_CANDIDATE",lineage_id="JANUS:DEMIURGE",local_state={"production_admitted":False})
    event=swarm.handoff("GRAF_SOURCE",["ASSIMILATOR"],{"kind":"TRAINING_EXAMPLES","source_commit":p["source_commit"],"files":{n:h for n,h in p["files"].items() if n.startswith("domain-train-")}})
    base,_=native.load_checkpoint(PARENT,expected_sha256=p["parent"])
    parent_hash=m.tensorhash(base);replay=stream((SRC/"replay.bin").read_bytes())
    old_streams=[stream(f.read_bytes()) for f in sorted(SRC.glob("old-train-*.bin"))]
    domain=[stream(f.read_bytes()) for f in sorted(SRC.glob("domain-train-*.bin"))]
    rows=[];observations=[]
    replay_dev=stream((SRC/"replay-dev.bin").read_bytes())
    engine,boundary=fit_tachyon()
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            lora=True;protected=True
            from_ancestor=arm!="lora-root-predictive-protected"
            if from_ancestor:
                model,params_by_name=inherited(base,m);params=list(params_by_name.values())
            else:
                model=copy.deepcopy(base);params=list(m.attach(model,RANK).values())
            adaptive=True;guarded=True;predictive=arm!="lora-inherited-guarded-protected"
            lr=.00015;ratio=.75;cap=.015
            opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
            g=torch.Generator().manual_seed(seed+1);torch.manual_seed(seed+2)
            h=hashlib.sha256();conflicts=gp=up=clipped=0
            initial=development(model,replay_dev,domain);state=initial[:];last=[0.,0.]
            old_initial=development(model,replay_dev,old_streams)[1]
            policy_trace=[];predicted=None;features=None;rollbacks=forecast_brakes=accepted_blocks=0
            for i in range(STEPS):
                if i%8==0:
                    import numpy as np
                    def forecast():
                        ft=forecast_features(arm,i//8,lr,ratio,cap,state,initial,last)
                        raw=[float(v) for v in engine.model.predict(np.asarray([ft],dtype=float))[0]]
                        req(all(math.isfinite(v) for v in raw),"FORECAST_FINITE")
                        options={"mlp":raw,"zero":[0.,0.],"previous":last}
                        return ft,[options[k][j] for j,k in enumerate(boundary["selected"])]
                    features,predicted=forecast()
                    # Only this experimental arm uses predictions; no production authority.
                    if predictive and (predicted[0]+boundary["risk_margin"]>.05 or predicted[1]>=0):
                        lr=max(.000015,lr*.8);ratio=min(3.,ratio*1.15);cap=max(.003,cap*.85)
                        opt.param_groups[0]["lr"]=lr;forecast_brakes+=1
                        features,predicted=forecast()
                    snap=[v.detach().clone() for v in params]
                    opt_snap=copy.deepcopy(opt.state_dict())
                    model.train()
                x,y=native.batch_from(domain[i%len(domain)],BATCH,model.config.context_length,g)
                rx,ry=native.batch_from(old_streams[(i//8)%len(old_streams)] if (i//8)%2 else replay,BATCH,model.config.context_length,g)
                for t in (x,y,rx,ry):h.update(trace_bytes(t))
                _,dl=model(x,y);gd=list(torch.autograd.grad(dl,params))
                _,rl=model(rx,ry);gr=list(torch.autograd.grad(rl,params))
                req(all(bool(torch.isfinite(v).all()) for v in gd+gr),"FINITE")
                ip=float(dot(gd,gr));rr=float(dot(gr,gr))
                if ip<0:conflicts+=1
                if protected and ip<0 and rr>1e-20:
                    gd=[u-ip/rr*v for u,v in zip(gd,gr)];gp+=1
                old=[v.detach().clone() for v in params]
                opt.zero_grad(set_to_none=True)
                for v,d,r in zip(params,gd,gr):v.grad=(d+ratio*r).detach()
                norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
                req(math.isfinite(norm) and norm>0,"GRAD")
                opt.step()
                with torch.no_grad():
                    dd=float(dot([v-o for v,o in zip(params,old)],gr))
                    if protected and dd>0 and rr>1e-20:
                        for v,r in zip(params,gr):v.sub_(dd/rr*r)
                        up+=1
                    if adaptive:
                        delta=[v-o for v,o in zip(params,old)]
                        size=math.sqrt(float(dot(delta,delta)))
                        if size>cap:
                            for v,o,d in zip(params,old,delta):v.copy_(o+d*(cap/size))
                            clipped+=1
                        actual=[v-o for v,o in zip(params,old)]
                        req(math.sqrt(float(dot(actual,actual)))<=cap+1e-6,"TRUST_RADIUS")
                    if protected:req(float(dot([v-o for v,o in zip(params,old)],gr))<=1e-6*max(1.,abs(dd)),"PROJECTION")
                if (i+1)%8==0:
                    current=development(model,replay_dev,domain)
                    outcome=[(current[j]-state[j])*100 for j in range(2)]
                    old_now=development(model,replay_dev,old_streams)[1]
                    rejected=guarded and (current[0]>initial[0]*1.0005 or old_now>old_initial*1.0005)
                    # Record actual attempted block before rollback; matched data cursor advances.
                    obs={"seed":seed,"arm":arm,"block":i//8,"features":features,"outcome":outcome,"prediction":predicted,"previous_delta_baseline":last[:],"lr":lr,"replay_weight":ratio,"trust_radius":cap,"rolled_back":rejected,"old_train_dev_nll":old_now}
                    observations.append(obs);policy_trace.append(obs)
                    if rejected:
                        with torch.no_grad():
                            for v,o in zip(params,snap):v.copy_(o)
                        opt.load_state_dict(opt_snap);rollbacks+=1
                        restored_state=development(model,replay_dev,domain)
                        req(all(abs(x-y)<1e-7 for x,y in zip(restored_state,state)),"BLOCK_ROLLBACK")
                        current=restored_state
                        lr=max(.000015,lr*.65);ratio=min(3.,ratio*1.4);cap=max(.003,cap*.8)
                        opt.param_groups[0]["lr"]=lr
                    else:accepted_blocks+=1
                    if adaptive and not rejected:
                        if current[0]>initial[0]*1.0005 or outcome[0]>.02:
                            lr=max(.000015,lr*.65);ratio=min(3.,ratio*1.4);cap=max(.003,cap*.8)
                        elif current[1]>=state[1] and current[0]<=initial[0]:
                            lr=min(.0003,lr*1.15);ratio=max(.5,ratio*.9);cap=min(.015,cap*1.1)
                        else:
                            lr=min(.0003,lr*1.03)
                        opt.param_groups[0]["lr"]=lr
                    state=current;last=outcome
            count=sum(v.numel() for v in params)
            if lora:
                adapter={k:v.detach().tolist() for k,v in model.named_parameters() if v.requires_grad}
                write(SRC/f"{seed}-{arm}-adapter.json",{"parent":p["parent"],"rank":RANK,"parameters":adapter,"inherited_ancestor":ANCESTOR_TENSOR if from_ancestor else None})
                m.merge(model)
            model.eval()
            req(m.tensorhash(base)==parent_hash,"PARENT_MUTATION")
            f=SRC/f"{seed}-{arm}.pt"
            native.save_checkpoint(f,model,{"research_only":True,"plan":p["sha256"],"seed":seed,"arm":arm})
            row={"seed":seed,"arm":arm,"steps":STEPS,"trainable":count,"gradient_evaluations":2*STEPS,"batch_trace_sha256":h.hexdigest(),"weight_sha256":sha(f),"tensor_sha256":m.tensorhash(model),"conflicts":conflicts,"gradient_projections":gp,"update_projections":up,"trust_clips":clipped,"rollbacks":rollbacks,"accepted_blocks":accepted_blocks,"forecast_brakes":forecast_brakes,"inherited_ancestor":ANCESTOR_TENSOR if from_ancestor else None,"policy_trace":policy_trace}
            if lora:row["adapter_sha256"]=sha(SRC/f"{seed}-{arm}-adapter.json")
            rows.append(row);print("ASSIMILATION_ARM",json.dumps(row),flush=True)
    for seed in SEEDS:req(len({r["batch_trace_sha256"] for r in rows if r["seed"]==seed})==1,"MATCHED_BATCHES")
    swarm.commit_turn("ASSIMILATOR",{"candidate_count":len(rows),"production_admitted":False},trigger_event_ids=[event.event_id],promoted=False,outcome="RESEARCH_CANDIDATES_FROZEN")
    swarm.save(SRC/"swarm.json")
    req(len(observations)==108 and all(r["prediction"] is not None for r in observations),"TACHYON_SPLIT")
    write(SRC/"tachyon-observations.json",observations)
    write(SRC/"training.json",seal({"plan":p["sha256"],"rows":rows,"swarm_sha256":sha(SRC/"swarm.json"),"parent_unchanged":sha(PARENT)==p["parent"],"final_exam_performed":False}))
def exam():
    setup();p=contract();m=original();s=read(SRC/"training.json")
    req(verified(s) and s["plan"]==p["sha256"] and s["parent_unchanged"] and not s["final_exam_performed"] and s["swarm_sha256"]==sha(SRC/"swarm.json"),"TRAIN_BINDING")
    req({(r["seed"],r["arm"]) for r in s["rows"]}=={(seed,arm) for seed in SEEDS for arm in ARMS} and len(s["rows"])==len(SEEDS)*len(ARMS),"ARM_COUNT")
    base,_=native.load_checkpoint(PARENT,expected_sha256=p["parent"])
    c=contract_identity(Path(DEFAULT_ANCHOR))
    req(c["contract_sha256"]==p["eval_contract"],"EVAL_CONTRACT")
    general=stream((SRC/"general.bin").read_bytes());anchor=native.tokens(DEFAULT_ANCHOR)
    domains=[stream(f.read_bytes()) for f in sorted(SRC.glob("domain-test-*.bin"))]
    old_domains=[stream(f.read_bytes()) for f in sorted(SRC.glob("old-test-*.bin"))]
    ancestor_model,_=inherited(base,m);m.merge(ancestor_model)
    def metrics(model):
        return {"general":native.eval_loss(model,general,EVAL_BATCHES,EVAL_BATCH_SIZE,int(c["adaptive"]["seed"])),
          "anchor":native.eval_loss(model,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,int(c["anchor"]["seed"])),
          "domain":sum(native.eval_loss(model,d,24,4,4417+i) for i,d in enumerate(domains))/len(domains),
          "old_domain":sum(native.eval_loss(model,d,24,4,4417+i) for i,d in enumerate(old_domains))/len(old_domains)}
    # Functional probes use actual protected holdout continuations, not semantic competence.
    bank=m.bank((SRC/"general.bin").read_bytes(),14901,32);before_probe=m.probe(base,bank)
    before=metrics(base);previous=metrics(ancestor_model);previous_probe=m.probe(ancestor_model,bank);rows=[]
    req(previous["old_domain"]<before["old_domain"],"ANCESTOR_OLD_DOMAIN_GAIN")
    for r in s["rows"]:
        f=SRC/f'{r["seed"]}-{r["arm"]}.pt'
        model,_=native.load_checkpoint(f,expected_sha256=r["weight_sha256"])
        req(m.tensorhash(model)==r["tensor_sha256"],"RESTORE_WEIGHTS")
        if r["arm"].startswith("lora"):
            af=SRC/f'{r["seed"]}-{r["arm"]}-adapter.json';a=read(af)
            req(sha(af)==r["adapter_sha256"] and a["parent"]==p["parent"] and a["rank"]==RANK,"ADAPTER")
            restored=copy.deepcopy(base);params=m.attach(restored,RANK)
            req(set(params)==set(a["parameters"]),"ADAPTER_KEYS")
            with torch.no_grad():
                for k,v in params.items():
                    z=torch.tensor(a["parameters"][k],dtype=v.dtype);req(z.shape==v.shape and bool(torch.isfinite(z).all()),"ADAPTER_SHAPE");v.copy_(z)
            m.merge(restored);req(m.tensorhash(restored)==r["tensor_sha256"],"ADAPTER_RECONSTRUCTION")
        after=metrics(model);pr=m.probe(model,bank)
        lost=sum(x["correct"] and not y["correct"] for x,y in zip(before_probe,pr))
        gate=native.promotion_gate(candidate_loss=after["general"],incumbent_loss=before["general"],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=before["anchor"])
        parent_lost=sum(x["correct"] and not y["correct"] for x,y in zip(previous_probe,pr))
        parent_gate=native.promotion_gate(candidate_loss=after["general"],incumbent_loss=previous["general"],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=previous["anchor"])
        cumulative=after["old_domain"]<=previous["old_domain"]*1.0005 and after["domain"]<=previous["domain"]*.9995 and parent_lost==0
        passed=gate["promote"] and parent_gate["adaptive_nonregression"] and parent_gate["anchor_nonregression"] and cumulative and lost==0
        rows.append({**r,"before":before,"ancestor_before":previous,"after":after,"native_gate":gate,"parent_gate":parent_gate,"parent_protected_lost":parent_lost,"cumulative_gate":cumulative,"protected_before":sum(x["correct"] for x in before_probe),"protected_lost":lost,"research_gate_pass":passed,"restored":True})
    primary=[r for r in rows if r["arm"]=="lora-inherited-predictive-protected"]
    obs=read(SRC/"tachyon-observations.json")
    boundary=read(SRC/"tachyon-fit-boundary.json")
    req(verified(boundary) and boundary["historical_fit"]==72 and boundary["weights_sha256"]==sha(SRC/"tachyon-weights.json") and len(obs)==108,"TACHYON_BOUNDARY")
    # Compare frozen policy on new attempted blocks, not outcomes reused to choose predictor.
    test=[r for r in obs if r["arm"]=="lora-inherited-guarded-protected"]
    req(len(test)==36 and all(r["seed"] in SEEDS and r["prediction"] is not None for r in test),"TACHYON_TEST")
    def mae(key):
        return [sum(abs((r[key][j] if key else 0.)-r["outcome"][j]) for r in test)/len(test) for j in range(2)]
    prediction={"historical_fit":72,"historical_selection":36,"new_guarded_test_blocks":36,"selected":boundary["selected"],"historical_mae":boundary["historical_mae"],"risk_margin":boundary["risk_margin"],"selected_mae":mae("prediction"),"zero_mae":mae(None),"previous_mae":mae("previous_delta_baseline"),"calibrated":False,"experimental_only":True}
    prediction["beats_both_baselines"]=all(prediction["selected_mae"][j]<min(prediction["zero_mae"][j],prediction["previous_mae"][j]) for j in range(2))
    report=seal({"schema":"janus.graf.cumulative_plasticity.result.v1","run_id":p["run_id"],"plan":p["sha256"],"training_sha256":sha(SRC/"training.json"),"rows":rows,"primary_pass_all_seeds":all(r["research_gate_pass"] for r in primary),"tachyon_predictive":prediction,"independent_runner_restore":True,"production_promoted":False,"gs_delta":0,"original_ego_snap_attested":False,"original_autodidact_samurai_attested":False,"tachyon_calibrated":False,"paid_calls":0})
    write(OUT/"result.json",report);print("CUMULATIVE_RESULT",json.dumps({**report,"rows":[{k:v for k,v in r.items() if k!="policy_trace"} for r in rows]}),flush=True)
if __name__=="__main__":
    {"prepare":prepare,"train":train,"exam":exam}[sys.argv[1]]()

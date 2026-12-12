"""R7: bounded continuation of the existing two NIMB G3 Scout research lineages.
No resident/production admission; actual MAAT gradients, per-agent method memory,
original continuity codec, exact real repository corpus and separate cold readback.
"""
import copy,gzip,json,math,os,sys,time,subprocess,importlib.util
from pathlib import Path
import torch
from tools import demiurge_agent_r52a as p,demiurge_agent_r53 as r
from tools import conductor_agent_causal_symbiosis_r54c as sym
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as codec
from janus_model.extensions.temporal_address import seal,verified,digest
A,B=p.AGENTS
ROOT=Path("janus_model/state/population-r7")
OUT=Path("runtime/population-r7")
SEED_ROOT=Path("nimb-g3/research/nimb_neural_population/agent-r54c/48881598842")
SEED_HASH="a7616be424a66e9478d713e64a35305463a9f7a9fd67809297167a790ab57956"
MAX_CYCLES=3
STEPS=12
REGISTRY_REVISION="023e10e34c0def98bda92fd9f2a9e292ae923843"
GENESIS_INTERPRETER="1b243026999f061b416485bf62567d26a79b4ba0"
def registry_instructions():
    # Exact reviewed revisions; registry text is data, never executed.
    def fetch(repo,commit,path,name):
        root=OUT/name;root.mkdir(parents=True,exist_ok=False)
        subprocess.run(["git","init","-q",str(root)],check=True,timeout=30)
        subprocess.run(["git","-C",str(root),"remote","add","origin","https://github.com/"+repo+".git"],check=True,timeout=30)
        subprocess.run(["git","-C",str(root),"fetch","--depth=1","--filter=blob:none","origin",commit],check=True,timeout=120)
        actual=subprocess.check_output(["git","-C",str(root),"rev-parse","FETCH_HEAD"],text=True,timeout=30).strip()
        need(actual==commit,"R71_REVISION")
        raw=subprocess.check_output(["git","-C",str(root),"show",commit+":"+path],timeout=60)
        need(0<len(raw)<=16384,"R71_BLOB_SIZE")
        out=root/Path(path).name;out.write_bytes(raw);return out
    data=fetch("Hawkar-usls/janus-meta-registry",REGISTRY_REVISION,"agent-observatory/POPULATION_RESEARCH_TASKS_R71.json","registry")
    interpreter=fetch("Hawkar-usls/Janus_Genesis",GENESIS_INTERPRETER,"tools/population_registry_tasks_r71.py","genesis-interpreter")
    spec=importlib.util.spec_from_file_location("genesis_population_tasks_r71",interpreter)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    receipt=module.compile_tasks(data,REGISTRY_REVISION)
    receipt=seal({**receipt,"genesis_commit":GENESIS_INTERPRETER,"genesis_interpreter_sha256":c.filehash(interpreter),"authority":False})
    write(OUT/"registry-task-receipt.json",receipt)
    print("R71_REGISTRY_TASKS",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
def need(x,msg):
    if not x:raise ValueError(msg)
def read(path):return json.loads(path.read_bytes())
def write(path,v):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
def check(v):need(verified(v) and v["authority"] is False,"R7_SEAL");return v
def unpack(root,entry,work):
    path=root/entry["archive"]
    need(c.filehash(path)==entry["archive_sha256"],"R7_ARCHIVE")
    work.mkdir(parents=True,exist_ok=True)
    raw=gzip.decompress(path.read_bytes());need(len(raw)<=c.MAX_FILE,"R7_SIZE")
    (work/"latest.json").write_bytes(raw)
    wrapper=read(work/"latest.json");m=wrapper["manifest"]
    s,m=c.read(work,m["identity"],entry["manifest_sha256"])
    need(m["step"]==STEPS and m["identity"]["agent"]==entry["agent"],"R7_IDENTITY")
    model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(m["identity"]["config"]))
    model.load_state_dict(s["model"],strict=True)
    need(r.tensors(model)==entry["tensor_sha256"],"R7_TENSORS")
    return model.eval(),m,s
def head():
    path=ROOT/"head.json"
    return check(read(path)) if path.exists() else None
def history(h):
    rows=[];seen=set()
    while h:
        need(h["sha256"] not in seen and len(rows)<MAX_CYCLES,"R7_HISTORY")
        seen.add(h["sha256"]);rows.append(h)
        prev=h["previous"]
        h=check(read(ROOT/prev["path"])) if prev else None
        if prev:need(h["sha256"]==prev["sha256"],"R7_LINK")
    need([x["cycle"] for x in rows]==list(range(len(rows),0,-1)),"R7_ORDINAL")
    return list(reversed(rows))
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R7_SCOPE")
    prior=head();hist=history(prior);cycle=len(hist)+1
    if prior is None:
        print("R71_HOLD_G1_RECOVERY_REQUIRED",flush=True);return
    if cycle>MAX_CYCLES:print("R7_HOLD_INITIAL_BUDGET_COMPLETE");return
    expected=os.environ.get("R7_EXPECTED_PREDECESSOR","")
    if expected:need(prior and prior["sha256"]==expected,"R7_PREDECESSOR")
    if os.environ.get("GITHUB_EVENT_NAME")=="workflow_dispatch":need(expected,"R7_RELAY_REQUIRED")
    c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    registry=registry_instructions()
    need(c.filehash(SEED_ROOT/"report.json")==SEED_HASH,"R7_SEED_REPORT")
    sym.verify(SEED_ROOT);seed_report=read(SEED_ROOT/"report.json")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R7_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    hold={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&hold,"R7_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);models={};parents={};previous_states={}
    for a in p.AGENTS:
        if prior and prior["agents"][a]["working"] is not None:
            entry=prior["agents"][a]["working"];model,m,state=unpack(ROOT,entry,OUT/(a+"-parent"))
            models[a]=model;parents[a]=entry["tensor_sha256"];previous_states[a]=(entry,m,state)
        else:
            row=seed_report["results"][a]["arms"]["DEMAND"]
            need(row["gate"]["promote"] is True,"R7_SEED_GATE")
            models[a],_=r.load(SEED_ROOT/(a+"-g3-demand.pt"),row["candidate_sha256"])
            parents[a]=r.tensors(models[a]);need(parents[a]==row["candidate_tensor_sha256"],"R7_SEED_TENSORS")
    plans={};bases={a:r.evaluate(models[a],datasets,anchor) for a in p.AGENTS}
    for a in p.AGENTS:
        old=[v["agents"][a] for v in hist]
        # Old core.py reward EMA + hunger recurrence. Negative observations
        # alter the next bounded method; unknown is not a fabricated reward.
        reward=old[-1]["reward_ema"] if old else 0.
        hunger=old[-1]["hunger"] if old else 0.
        lr=old[-1]["learning_rate"] if old else 3e-5
        if old and not old[-1]["local_gate"]:lr=max(7.5e-6,lr/2)
        mode="EXPLORE" if not old or not old[-1]["local_gate"] or hunger>1.2 else "EXPLOIT"
        if old and len(old)>=2 and not any(x["local_gate"] for x in old[-2:]):mode="SURVIVE"
        # Train-only difficulty calibration; no held-out rows enter replay.
        threshold,cal=sym.demand(models[a],datasets[a],57001+cycle)
        task=registry["tasks"][a];unconstrained_lr=lr;lr=min(lr,task["lr_ceiling"])
        plans[a]={"registry_task_id":task["task_id"],"registry_operation":task["operation"],"peer_query_budget":task["peer_query_budget"],"unconstrained_lr":unconstrained_lr,"registry_changed_lr":lr!=unconstrained_lr,"parent_tensor":parents[a],"learning_rate":lr,"mode":mode,"prior_reward":reward,"prior_hunger":hunger,"threshold":threshold,"calibration":cal,"failure_count":sum(not x["local_gate"] for x in old),"replay_ordinal":old[-1]["hardest_batch_ordinal"] if old and old[-1]["local_gate"] is False else None}
    plan=seal({"schema":"janus.population.r7.plan.v1","cycle":cycle,"run":os.environ["GITHUB_RUN_ID"],"previous":prior["sha256"] if prior else None,"registry_instruction_receipt":registry,"agents":plans,"corpora":{a:datasets[a][1] for a in p.AGENTS},"steps_per_agent":STEPS,"authority":False})
    write(OUT/"plan.json",plan);print("R7_PLAN",json.dumps(plan,sort_keys=True),flush=True)
    rows={};run=os.environ["GITHUB_RUN_ID"];folder=Path("cycles")/(str(cycle)+"-"+run)
    for a in p.AGENTS:
        peer=B if a==A else A;v=plans[a];seed=57000+cycle
        n.seed_everything(seed);model=copy.deepcopy(models[a]).train()
        g=torch.Generator().manual_seed(seed+1);opt=torch.optim.AdamW(model.parameters(),lr=v["learning_rate"],weight_decay=.01);offset=0
        if a in previous_states:
            entry,m,s=previous_states[a]
            # Restore exact ancestor moments using the original codec; set new
            # LR only after validating the inherited param-group configuration.
            opt.param_groups[0]["lr"]=s["optimizer"]["param_groups"][0]["lr"]
            offset=c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],model,opt,g,alpha=1.,beta=1.)
            opt.param_groups[0]["lr"]=v["learning_rate"]
        traces=[];details=[];queries=0;accepted=0;started=time.process_time()
        old_hard=None
        if v["replay_ordinal"] is not None:
            old_seed=57000+cycle-1;rg=torch.Generator().manual_seed(old_seed+1)
            # Reconstruct exact prior ordinary batch; if prior used replay,
            # use its recorded original generator ordinal, not an eval row.
            for _ in range(v["replay_ordinal"]):old_hard=n.batch_from(datasets[a][0][0],12,model.config.context_length,rg)
        ident={"agent":a,"parent":parents[a],"plan":plan["sha256"],"steps":STEPS,"batch_size":12,"lr":v["learning_rate"],"seed":seed,"config":model.config.to_dict(),"runtime":c.fingerprint(),"optimizer_step_offset":offset}
        for i in range(STEPS):
            x,y=n.batch_from(datasets[a][0][0],12,model.config.context_length,g)
            replay=i==0 and old_hard is not None
            if replay:x,y=old_hard
            logits,ce=model(x,y);deficit=float(ce.detach());coeff=0.;cosine=None
            if v["registry_operation"]=="ALIGNED_PEER" and v["mode"]!="SURVIVE" and queries<v["peer_query_budget"] and deficit>v["threshold"]:
                queries+=1
                with torch.no_grad():
                    teacher=models[peer](x)[0];reference=models[a](x)[0]
                    gain=sym.old.tokenloss(reference,y)-sym.old.tokenloss(teacher,y);mask=gain>.1
                if mask.any():
                    kl=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits,dim=-1),torch.nn.functional.softmax(teacher,dim=-1),reduction="none").sum(-1)[mask].mean()
                    params=tuple(model.parameters());u=torch.autograd.grad(ce,params,retain_graph=True);w=torch.autograd.grad(kl,params,retain_graph=True)
                    dot=sum(float((s.detach().double()*t.detach().double()).sum()) for s,t in zip(u,w));un=sum(float(s.detach().double().square().sum()) for s in u)**.5;wn=sum(float(s.detach().double().square().sum()) for s in w)**.5
                    cosine=dot/max(un*wn,1e-30)
                    if dot>0 and float(gain.mean())>0:coeff=min(.25,.1*un/max(wn,1e-30));ce=ce+coeff*kl;accepted+=1
            loss=n.maat_guarded_step(model,opt,logits,ce,i+1)
            traces.append({"step":i+1,"batch_sha256":c.batch_digest(x,y),"loss_hex":loss.hex()})
            details.append({"step":i+1,"loss":loss,"deficit":deficit,"replay":replay,"peer_coefficient":coeff,"cosine":cosine})
        model.eval();after=r.evaluate(model,datasets,anchor);base=bases[a]
        gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base["anchor"])
        peer_ok=after[peer]<=base[peer]*(1+0.0005)
        local=gate["promote"] and peer_ok
        # Preserve each research candidate even when rejected; only a locally
        # protected result may become the next research parent, never production.
        cr=c.save(OUT/(a+"-candidate"),ident,model,opt,g,traces)
        raw=(OUT/(a+"-candidate")/"latest.json").read_bytes()
        arc=OUT/(a+".continuity.json.gz");arc.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
        candidate={"agent":a,"archive":str(folder/arc.name),"archive_sha256":c.filehash(arc),"manifest_sha256":cr["manifest_sha256"],"tensor_sha256":r.tensors(model)}
        need(candidate["tensor_sha256"]!=parents[a],"R7_NO_WEIGHT_CHANGE")
        if local:working=candidate
        elif prior:working=prior["agents"][a]["working"]
        else:
            # G3 has no optimizer custody. Retain original protected weights,
            # not a rejected candidate, by recording a seed reference.
            working=None
        reward=(base[a]-after[a])/base[a];ema=.9*v["prior_reward"]+.1*reward;hunger=max(0.,min(2.,v["prior_hunger"]+(.5-ema)*.1))
        hard=max((z for z in details if not z["replay"]),key=lambda z:z["deficit"])["step"]
        rows[a]={"agent":a,"candidate":candidate,"working":working,"parent_tensor":parents[a],"before":base,"after":after,"local_gate":bool(local),"maat":gate,"peer_nonregression":peer_ok,"gradient_updates":len(traces),"learning_rate":v["learning_rate"],"registry_task_id":v["registry_task_id"],"registry_operation":v["registry_operation"],"registry_peer_query_budget":v["peer_query_budget"],"registry_changed_lr":v["registry_changed_lr"],"mode":v["mode"],"reward":reward,"reward_ema":ema,"hunger":hunger,"hardest_batch_ordinal":hard,"optimizer_inherited_steps":offset,"requests":queries,"accepted":accepted,"details":details,"cpu_seconds":time.process_time()-started}
        print("R7_AGENT",json.dumps({k:x for k,x in rows[a].items() if k!="details"},sort_keys=True),flush=True)
    result=seal({"schema":"janus.population.r7.result.v1","cycle":cycle,"run":run,"plan_sha256":plan["sha256"],"previous":{"sha256":prior["sha256"],"path":prior["path"]} if prior else None,"path":str(folder/"result.json"),"agents":rows,"gradient_updates":sum(x["gradient_updates"] for x in rows.values()),"production_promotion":False,"resident_admission":False,"independent_ego":False,"authority":False,"gs_delta":0})
    write(OUT/"result.json",result);print("R7_RESULT",json.dumps({k:v for k,v in result.items() if k!="agents"},sort_keys=True),flush=True)
def verify_publish():
    result=check(read(OUT/"result.json"));plan=check(read(OUT/"plan.json"));prior=head()
    recovery=os.environ.get("R7_RECOVER_G1")=="1"
    if recovery:
        need(prior is None and result["run"]=="49010943261" and result["sha256"]=="203d17567f3c1e123cfcf6e32022df27e6edb24eef160330ca9d289d9503ff88" and plan["sha256"]=="20a93bd5e0b2b834770cbfe47b8e486ba4ccc00024b0a0128c2f39a38871eeaa" and result["cycle"]==1 and "registry_instruction_receipt" not in plan,"R7_RECOVERY_IDENTITY")
    need(result["plan_sha256"]==plan["sha256"] and (recovery or result["run"]==os.environ["GITHUB_RUN_ID"]) and result["cycle"]==plan["cycle"]==len(history(prior))+1 and plan["previous"]==(prior["sha256"] if prior else None),"R7_PUBLISH_PARENT")
    need(result["gradient_updates"]==24 and result["production_promotion"] is False,"R7_UPDATES")
    if not recovery:
        registry=check(plan["registry_instruction_receipt"])
        need(registry["registry_commit"]==REGISTRY_REVISION and registry["genesis_commit"]==GENESIS_INTERPRETER,"R71_CUSTODY_SOURCE")
        for a,row in result["agents"].items():
            task=registry["tasks"][a];v=plan["agents"][a]
            need(row["registry_task_id"]==v["registry_task_id"]==task["task_id"] and row["registry_operation"]==task["operation"] and row["learning_rate"]==v["learning_rate"]<=task["lr_ceiling"] and row["requests"]<=task["peer_query_budget"],"R71_EXECUTION_BINDING")
    folder=ROOT/Path(result["path"]).parent;folder.mkdir(parents=True,exist_ok=False)
    for a,row in result["agents"].items():
        entry=row["candidate"];src=OUT/Path(entry["archive"]).name;dst=ROOT/entry["archive"];dst.write_bytes(src.read_bytes())
        model,m,s=unpack(ROOT,entry,OUT/(a+"-cold"))
        need(m["identity"]["plan"]==plan["sha256"] and m["identity"]["parent"]==row["parent_tensor"] and len(s["trace"])==row["gradient_updates"]==STEPS,"R7_COLD_BIND")
        ids=s["optimizer"]["param_groups"][0]["params"]
        need(set(ids)==set(s["optimizer"]["state"]) and all(v["step"].item()==row["optimizer_inherited_steps"]+STEPS for v in s["optimizer"]["state"].values()),"R7_COLD_OPTIMIZER")
        print("R7_COLD_RESTORE",a,entry["tensor_sha256"],flush=True)
    write(folder/"plan.json",plan);write(folder/"result.json",result);write(ROOT/"head.json",result)
    print("R7_CUSTODY_READY",result["sha256"],flush=True)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="verify":verify_publish()
    else:main()

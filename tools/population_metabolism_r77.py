"""R7.7A: learned shadow value on previously discovered, exact registry JSON.
No arbitrary execution, new authority, working-weight update or capability claim.
"""
import copy,hashlib,importlib.util,json,math,os,statistics,subprocess,time
from pathlib import Path
import torch
from tools import population_knowledge_r74 as q,demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
TARGET=q.TARGET
R75="eb3ecb26a13f709b77f934e247a8898f73c2a65e828f7462778cf707290c5596"
R76="9b89bfb396cc9a5193f4b8ee5e1f4477c8928c5f6ac2c15d5285fe9be7f0e50c"
HABITAT="373de170445292678e9620729252b7d03a4e6649dbd5714892000c50861aa5be"
GENESIS="2632bf906476900444762e3afebbe69773aba961"
OUT=Path("runtime/r77")
DEST=Path("janus_model/state/population-r77")/TARGET
SEED=57701
STEPS=8
LR=1.5e-5
PREFIXES={p.AGENTS[0]:("JANUS-HRAIN-","JANUS-JSON-","JANUS-THEORY-OF-BECOMING-","JANUS-AGAPE-SIMPTOMAT-"),p.AGENTS[1]:("JANUS-AGAPE-","JANUS-MASS-ENTITY-","JANUS-OSIRIS-","JANUS-R84-H38N2-")}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def feat(a,cos,loss):return [float(a==p.AGENTS[0]),cos,loss]
def fit(train,seed):
    x=torch.tensor([v["x"] for v in train],dtype=torch.float64);y=torch.tensor([v["y"] for v in train],dtype=torch.float64)
    xm=x.mean(0);xs=x.std(0,unbiased=False).clamp_min(1e-5);ym=y.mean();ys=y.std(unbiased=False).clamp_min(1e-6)
    torch.manual_seed(seed);model=torch.nn.Linear(3,1).double();opt=torch.optim.AdamW(model.parameters(),lr=.03,weight_decay=.02)
    for _ in range(40):
        loss=((model((x-xm)/xs).flatten()-(y-ym)/ys)**2).mean()
        need(torch.isfinite(loss).item(),"R77_FIT");opt.zero_grad();loss.backward();opt.step()
    def predict(v):
        with torch.no_grad():return float(model((torch.tensor(v,dtype=torch.float64)-xm)/xs).item()*ys.item()+ym.item())
    return predict,{"weights":{k:v.tolist() for k,v in model.state_dict().items()},"xm":xm.tolist(),"xs":xs.tolist(),"ym":ym.item(),"ys":ys.item(),"steps":40}
def split(raw,sha):
    obj=json.loads(raw)
    if not isinstance(obj,dict):return None
    # Split actual top-level fields; reject sensitive or operational material.
    import re
    keys=[k for k in obj if not re.search(r"(?i)(secret|credential|password|token|private|api.key|personal|wallet|account|contact|command|shell|environment)",k)]
    keys=sorted(keys,key=lambda k:hashlib.sha256((sha+k).encode()).hexdigest())
    if len(keys)<4:return None
    cut=max(1,len(keys)//3);held=keys[:cut];train=keys[cut:]
    encode=lambda ks:json.dumps({k:obj[k] for k in ks},sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    a,b=encode(train),encode(held)
    if min(len(a.encode()),len(b.encode()))<256:return None
    return train,held,a,b
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R77_SCOPE")
    if (DEST/"result.json").exists():print("R77_HOLD_ALREADY_OBSERVED");return
    current=pop.head();need(current["sha256"]==TARGET,"R77_PARENT")
    hist=pop.check(pop.read(Path("janus_model/state/population-r75")/TARGET/"result.json"))
    access=pop.check(pop.read(Path("janus_model/state/population-r76")/HABITAT/"result.json"))
    need(hist["sha256"]==R75 and hist["document_effect_labels"]==24 and access["sha256"]==R76 and access["parent"]==TARGET,"R77_EVIDENCE")
    rows=[]
    for group in hist["groups"].values():
        for v in group["labels"]:
            rows.append({"agent":group["agent"],"doc":v["doc"],"x":feat(group["agent"],v["gradient_cosine"],v["probe_train_loss"]),"y":v["common_held_gain"],"risk":v["protected_risk"]})
    need(len(rows)==24 and len(set(v["doc"] for v in rows))==6,"R77_LABELS")
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    models=[];states=[];cv=[]
    for doc in range(6):
        train=[v for v in rows if v["doc"]!=doc];test=[v for v in rows if v["doc"]==doc]
        predict,state=fit(train,57710+doc);models.append(predict);states.append(state)
        for v in test:
            baseline=statistics.mean(z["y"] for z in train if z["agent"]==v["agent"])
            est=predict(v["x"]);cv.append({"agent":v["agent"],"doc":doc,"actual":v["y"],"prediction":est,"mean":baseline,"neural_abs":abs(est-v["y"]),"mean_abs":abs(baseline-v["y"])})
    errors={k:statistics.mean(v[k+"_abs"] for v in cv) for k in ("neural","mean")}
    need(subprocess.check_output(["git","-C","genesis-r76","rev-parse","HEAD"],text=True).strip()==GENESIS,"R77_GENESIS")
    path=Path("genesis-r76/tools/population_registry_habitat_r76.py");spec=importlib.util.spec_from_file_location("habitat_r77",path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    hab=mod.RegistryHabitat("registry-r76");need(hab.census()==access["catalog"],"R77_CATALOG")
    datasets={a:p.build(a) for a in p.AGENTS};pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R77_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};pools={};banks={};forecasts={}
    for a in p.AGENTS:
        entry=current["agents"][a]["working"];model,m,state=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"));parents[a]=(model,entry,m,state)
        need(entry["tensor_sha256"]==access["agents"][a]["working_tensor"],"R77_WORKING")
        ctx=model.config.context_length;g=torch.Generator().manual_seed(SEED+1);start=time.process_time()
        own=q.batch(datasets[a][0][0],4,ctx,g);_,u=q.grad(model,own);own_cpu=time.process_time()-start
        items=[];seen=set()
        for row in access["agents"][a]["read_probes"]:
            name=Path(row["path"]).name
            if not name.startswith(PREFIXES[a]) or row["path"].count("/")>1 or row["source_sha256"] in seen:continue
            start=time.process_time()
            obj=hab.objects[row["path"]];need(obj["sha256"]==row["source_sha256"] and obj["git_blob_sha"]==row["git_blob_sha"],"R77_SOURCE")
            raw=hab.read(row["path"],65536);parts=split(raw,row["source_sha256"])
            if parts is None:continue
            tk,hk,tt,ht=parts;i=len(items)
            tp=OUT/f"{a}-{i}-train.txt";hp=OUT/f"{a}-{i}-held.txt";train=q.tokens(tt,tp);held=q.tokens(ht,hp)
            if min(train.numel(),held.numel())<=ctx+2:continue
            xy=q.batch(train,4,ctx,torch.Generator().manual_seed(SEED+100+i));loss,v=q.grad(model,xy);cos=float(torch.dot(u,v))/max(float(u.norm()*v.norm()),1e-30)
            fv=feat(a,cos,loss);est=[fn(fv) for fn in models];need(all(math.isfinite(z) for z in est),"R77_FORECAST")
            meta={"path":row["path"],"source_sha256":row["source_sha256"],"train_fields":tk,"held_fields":hk,"train_sha256":pop.c.filehash(tp),"held_sha256":pop.c.filehash(hp),"cosine":cos,"probe_loss":loss,"predicted_gain":statistics.mean(est),"ensemble_spread":statistics.stdev(est),"probe_cpu_seconds":time.process_time()-start}
            items.append((meta,train,held));seen.add(row["source_sha256"])
            if len(items)==4:break
        need(len(items)==4,"R77_ELIGIBLE_POOL")
        rank=max(range(4),key=lambda i:items[i][0]["predicted_gain"]-items[i][0]["ensemble_spread"])
        pools[a]=items;forecasts[a]={"shadow_choice":rank,"own_probe_cpu_seconds":own_cpu,"documents":[v[0] for v in items]}
        bank=[]
        for step in range(STEPS):
            common=q.batch(datasets[a][0][0],8,ctx,g);extra=q.batch(datasets[a][0][0],4,ctx,g)
            bank.append([(torch.cat((common[0],x)),torch.cat((common[1],y))) for x,y in [extra]+[q.batch(v[1],4,ctx,torch.Generator().manual_seed(SEED+200+step)) for v in items]])
        banks[a]=bank
    plan=seal({"schema":"janus.population.metabolism.r77.plan.v1","run":os.environ["GITHUB_RUN_ID"],"parent":TARGET,"r75":R75,"r76":R76,"historical_rows":rows,"cv":cv,"cv_mae":errors,"fold_models":states,"forecasts":forecasts,"predictor_updates":240,"risk_nonzero_labels":sum(v["risk"]>0 for v in rows),"selection_authority":False,"batch_hashes":{a:[[pop.c.batch_digest(*xy) for xy in row] for row in bank] for a,bank in banks.items()},"authority":False})
    pop.write(OUT/"plan.json",plan);print("R77_PLAN",plan["sha256"],json.dumps(errors),flush=True)
    results={}
    for a in p.AGENTS:
        model,entry,m,state=parents[a];held=[v[2] for v in pools[a]];base=q.assess(model,datasets,anchor,held);peer=next(k for k in p.AGENTS if k!=a);arms=[]
        for arm in range(5):
            n.seed_everything(SEED);candidate=copy.deepcopy(model).train();opt=torch.optim.AdamW(candidate.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01);g=torch.Generator().manual_seed(SEED)
            offset=pop.c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],candidate,opt,g,alpha=1.,beta=1.);need(offset==36,"R77_OFFSET");opt.param_groups[0]["lr"]=LR
            trace=[];start=time.process_time()
            for i,row in enumerate(banks[a],1):
                x,y=row[arm];logits,loss=candidate(x,y);val=n.maat_guarded_step(candidate,opt,logits,loss,i);trace.append({"step":i,"batch":pop.c.batch_digest(x,y),"loss_hex":val.hex()})
            cpu=time.process_time()-start;after=q.assess(candidate,datasets,anchor,held);old=base["protected"];new=after["protected"]
            gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
            risk=max(0.,*(new[k]/old[k]-1 for k in (a,peer,"anchor")))
            need(all(z["step"].item()==44 for z in opt.state.values()),"R77_STEPS")
            arms.append({"document":arm-1 if arm else None,"after":after,"risk":risk,"local_gate":bool(gate["promote"] and new[peer]<=old[peer]*1.0005),"train_cpu_seconds":cpu,"trace":trace,"gradient_updates":len(trace),"tensor_sha256":r.tensors(candidate)})
        labels=[];control=arms[0]
        for i,v in enumerate(arms[1:]):
            gain=statistics.mean((x-y)/z for x,y,z in zip(control["after"]["registry_held"],v["after"]["registry_held"],base["registry_held"]));cost=v["train_cpu_seconds"]/max(control["train_cpu_seconds"],1e-9)
            labels.append({"doc":i,"actual_gain":gain,"risk":v["risk"],"value":gain/(cost+1e-6)-v["risk"],"local_gate":v["local_gate"]})
        chosen=forecasts[a]["shadow_choice"];screen=forecasts[a]["own_probe_cpu_seconds"]+sum(v[0]["probe_cpu_seconds"] for v in pools[a])
        cost=(arms[chosen+1]["train_cpu_seconds"]+screen)/max(control["train_cpu_seconds"],1e-9)
        results[a]={"base":base,"arms":arms,"labels":labels,"shadow_choice":chosen,"shadow_value_with_screening":labels[chosen]["actual_gain"]/(cost+1e-6)-labels[chosen]["risk"],"uniform_random_expected_value":statistics.mean(v["value"] for v in labels),"best_posthoc":max(range(4),key=lambda i:labels[i]["value"])}
        print("R77_AGENT",a,json.dumps({k:v for k,v in results[a].items() if k not in ("base","arms")}),flush=True)
    result=seal({"schema":"janus.population.metabolism.r77.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"parent":TARGET,"agents":results,"predictor_updates":240,"agent_updates":sum(v["gradient_updates"] for a in results.values() for v in a["arms"]),"document_labels":8,"scope":"R76 previously retrieved candidates, deterministic engineering path gate, held fields within documents, 1 new seed, learned gain only, zero risk labels cannot calibrate risk; no candidate custody or working update","production_promotion":False,"independent_ego":False,"authority":False,"gs_delta":0})
    need(result["agent_updates"]==80 and pop.head()["sha256"]==TARGET,"R77_RESULT")
    DEST.mkdir(parents=True,exist_ok=False);pop.write(DEST/"plan.json",plan);pop.write(DEST/"result.json",result);print("R77_RESULT",result["sha256"],flush=True)
if __name__=="__main__":main()

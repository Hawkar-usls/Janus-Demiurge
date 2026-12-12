"""R7.5A full document intervention factorial with real parent/optimizer.
Creates causal local-loss labels, not independent capability or promotion evidence.
"""
import copy,importlib.util,json,math,os,statistics,subprocess,time
from pathlib import Path
import torch
from tools import population_knowledge_r74 as q,demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
TARGET=q.TARGET
PREVIOUS="4d874d2f813ee07962e3b92d9f9cd8adc1c36cc6f6e1cfeb47b80213fa18c70e"
OUT=Path("runtime/r75")
DEST=Path("janus_model/state/population-r75")/TARGET
SEEDS=(57501,57502)
STEPS=8
LR=1.5e-5
def need(x,msg):
    if not x:raise ValueError(msg)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R75_SCOPE")
    if (DEST/"result.json").exists():print("R75_HOLD_ALREADY_OBSERVED");return
    if not (q.DEST/"result.json").is_file():print("R75_HOLD_R74_CUSTODY_REQUIRED");return
    previous=pop.check(pop.read(q.DEST/"result.json"))
    need(previous["sha256"]==PREVIOUS and previous["gradient_updates"]==72,"R75_PREDECESSOR")
    oldplan=pop.check(pop.read(q.DEST/"plan.json"));need(oldplan["sha256"]==previous["plan_sha256"],"R75_PLAN")
    current=pop.head();need(current["sha256"]==TARGET and current["cycle"]==3,"R75_PARENT")
    need(subprocess.check_output(["git","-C","genesis-r74","rev-parse","HEAD"],text=True).strip()==q.GENESIS,"R75_GENESIS")
    compiler=Path("genesis-r74/tools/population_knowledge_r74.py");spec=importlib.util.spec_from_file_location("genesis_knowledge",compiler);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    pool=mod.compile_pool(Path("registry-r74"));pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    tr=[];he=[]
    for i,v in enumerate(pool):
        a=OUT/f"doc-{i}-train.txt";b=OUT/f"doc-{i}-held.txt"
        tr.append(q.tokens(v["train"],a));he.append(q.tokens(v["held"],b))
        old=oldplan["sources"][i]
        need(v["source_sha256"]==old["source_sha256"] and pop.c.filehash(a)==old["train_sha256"] and pop.c.filehash(b)==old["held_sha256"],"R75_SOURCE")
    datasets={a:p.build(a) for a in p.AGENTS};pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R75_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);models={};parents={};banks={};probes={}
    for a in p.AGENTS:
        entry=current["agents"][a]["working"];model,m,state=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"));models[a]=model;parents[a]=(entry,m,state)
        for seed in SEEDS:
            key=a+":"+str(seed);ctx=model.config.context_length;g=torch.Generator().manual_seed(seed+1)
            probe_start=time.process_time();own=q.batch(datasets[a][0][0],4,ctx,g);_,u=q.grad(model,own);own_cost=time.process_time()-probe_start
            scores=[]
            for i,stream in enumerate(tr):
                start=time.process_time();xy=q.batch(stream,4,ctx,torch.Generator().manual_seed(seed+100+i));loss,v=q.grad(model,xy)
                score=float(torch.dot(u,v))/max(float(u.norm()*v.norm()),1e-30)
                need(math.isfinite(score) and math.isfinite(loss),"R75_PROBE")
                scores.append({"doc":i,"cosine":score,"train_loss":loss,"cpu_seconds":time.process_time()-start,"batch":pop.c.batch_digest(*xy)})
            probes[key]={"own_cpu_seconds":own_cost,"documents":scores,"ranked_index":max(range(6),key=lambda i:scores[i]["cosine"])}
            bank=[]
            for step in range(STEPS):
                common=q.batch(datasets[a][0][0],8,ctx,g);extra=q.batch(datasets[a][0][0],4,ctx,g)
                replacements=[extra]+[q.batch(t,4,ctx,torch.Generator().manual_seed(seed+200+step)) for t in tr]
                bank.append([(torch.cat((common[0],x)),torch.cat((common[1],y))) for x,y in replacements])
            banks[key]=bank
    plan=seal({"schema":"janus.population.causal_value.r75.plan.v1","run":os.environ["GITHUB_RUN_ID"],"parent":TARGET,"previous_result":PREVIOUS,"sources":oldplan["sources"],"seeds":list(SEEDS),"steps":STEPS,"lr":LR,"sequence_dose":[8,4],"probes":probes,"batch_hashes":{k:[[pop.c.batch_digest(*xy) for xy in row] for row in v] for k,v in banks.items()},"scope":"all six source interventions, same own control per agent and seed; no holdout used for selection","authority":False})
    pop.write(OUT/"plan.json",plan);print("R75_PLAN",plan["sha256"],flush=True)
    groups={}
    for a in p.AGENTS:
        base=q.assess(models[a],datasets,anchor,he);peer=next(k for k in p.AGENTS if k!=a)
        for seed in SEEDS:
            key=a+":"+str(seed);rows=[]
            for arm in range(7):
                n.seed_everything(seed);model=copy.deepcopy(models[a]).train()
                entry,m,state=parents[a];opt=torch.optim.AdamW(model.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
                g=torch.Generator().manual_seed(seed);offset=pop.c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],model,opt,g,alpha=1.,beta=1.)
                opt.param_groups[0]["lr"]=LR;need(offset==36,"R75_OFFSET")
                trace=[];start=time.process_time()
                for i,row in enumerate(banks[key],1):
                    x,y=row[arm];logits,loss=model(x,y);v=n.maat_guarded_step(model,opt,logits,loss,i)
                    trace.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":v.hex()})
                train_cpu=time.process_time()-start;start=time.process_time();after=q.assess(model,datasets,anchor,he);eval_cpu=time.process_time()-start
                old=base["protected"];new=after["protected"];gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
                peer_ok=new[peer]<=old[peer]*1.0005
                risk=max(0.,*(new[k]/old[k]-1 for k in (a,peer,"anchor")))
                need(all(z["step"].item()==44 for z in opt.state.values()),"R75_STEP_COUNT")
                rows.append({"document":arm-1 if arm else None,"after":after,"maat":gate,"local_gate":bool(gate["promote"] and peer_ok),"risk":risk,"train_cpu_seconds":train_cpu,"eval_cpu_seconds":eval_cpu,"optimizer_inherited_steps":offset,"gradient_updates":len(trace),"trace":trace,"tensor_sha256":r.tensors(model)})
            control=rows[0];labels=[]
            for i,v in enumerate(rows[1:]):
                probe=probes[key]["documents"][i];gain=[(x-y)/z for x,y,z in zip(control["after"]["registry_held"],v["after"]["registry_held"],base["registry_held"])]
                cost=v["train_cpu_seconds"]/max(control["train_cpu_seconds"],1e-9)
                screening=probes[key]["own_cpu_seconds"]+sum(z["cpu_seconds"] for z in probes[key]["documents"])
                labels.append({"doc":i,"source_sha256":pool[i]["source_sha256"],"gradient_cosine":probe["cosine"],"probe_train_loss":probe["train_loss"],"own_held_gain":gain[i],"common_held_gain":statistics.mean(gain),"protected_risk":v["risk"],"local_gate":v["local_gate"],"relative_training_cost":cost,"single_document_probe_cpu_seconds":probe["cpu_seconds"],"full_ranking_cpu_seconds":screening,"value_without_screening":statistics.mean(gain)/(max(cost,1e-9)+1e-6)-v["risk"]})
            chosen=probes[key]["ranked_index"];selected=labels[chosen]
            totalcost=(rows[chosen+1]["train_cpu_seconds"]+selected["full_ranking_cpu_seconds"])/max(control["train_cpu_seconds"],1e-9)
            groups[key]={"agent":a,"seed":seed,"base":base,"rows":rows,"labels":labels,"ranked_index":chosen,"ranked_value_with_screening":selected["common_held_gain"]/(totalcost+1e-6)-selected["protected_risk"],"uniform_random_expected_value":statistics.mean(z["value_without_screening"] for z in labels)}
            print("R75_GROUP",key,json.dumps({"labels":labels,"ranked":chosen,"ranked_value_with_screening":groups[key]["ranked_value_with_screening"],"uniform_random_expected_value":groups[key]["uniform_random_expected_value"]},sort_keys=True),flush=True)
    result=seal({"schema":"janus.population.causal_value.r75.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"parent":TARGET,"previous_result":PREVIOUS,"groups":groups,"gradient_updates":sum(v["gradient_updates"] for g in groups.values() for v in g["rows"]),"ranking_gradient_probes":28,"document_effect_labels":sum(len(g["labels"]) for g in groups.values()),"scope":"held field NLL proxy, full factorial on fixed six documents and two new seeds, exact working parent and moments, no independent capability or causal generalization beyond tested intervention, no candidate weight custody; only metrics and traces durable","production_promotion":False,"independent_ego":False,"authority":False,"gs_delta":0})
    need(result["gradient_updates"]==224 and result["document_effect_labels"]==24 and pop.head()["sha256"]==TARGET,"R75_RESULT")
    DEST.mkdir(parents=True,exist_ok=False);pop.write(DEST/"plan.json",plan);pop.write(DEST/"result.json",result)
    print("R75_RESULT",result["sha256"],flush=True)
if __name__=="__main__":main()

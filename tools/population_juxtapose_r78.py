"""R7.8A original ESSENCE mode gate + population adaptation of bounded search.
Real historical JSON, real matched gradients, no CNF proof or policy authority.
"""
import copy,hashlib,importlib.util,json,math,os,statistics,subprocess,time
from pathlib import Path
import torch
from tools import population_metabolism_r77 as h,population_knowledge_r74 as q,demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from tools import essence_v36_juxtapose_exact as jux
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
TARGET=q.TARGET
R77="9c1202c77fac61eee05d086f3ce7caacb2bfac665ff3b7af24fafa7c41a49313"
OUT=Path("runtime/r78")
DEST=Path("janus_model/state/population-r78")/TARGET
SEEDS=(57801,57802)
STEPS=8
LR=1.5e-5
DOCS={
"data/JANUS-PIPPI-WARM-INSTINCTIVE-JUXTAPOSE-V3-2026-08-28.json":"a72936f598c15b4470875928f51008c260bbdab5",
"data/JANUS-KEYMASTER-JUXTAPOSE-PIVOT-SLIME-M2R-TOPA-CALIBRATION-2026-08-28-v1.0.json":"7b1f45b1b575cc16460b13362b9fab039f6188a1",
"data/JANUS-FIRST-FUTURE-BREAK-TRANCEPTION-JUXTAPOSE-FROZEN-LAWS-2026-08-31-v1.0.json":"2981b7eff0999948199b8fd1f43b962f69fdbb12",
"reports/2026-11-14/ESSENCE-V36-JUXTAPOSE-EXACT-INTEGRATION.json":"09d15111f3a8058fa4136f3e98184b33d4aaebb2"}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R78_SCOPE")
    if (DEST/"result.json").exists():print("R78_HOLD_ALREADY_OBSERVED");return
    current=pop.head();need(current["sha256"]==TARGET,"R78_PARENT")
    hist=pop.check(pop.read(Path("janus_model/state/population-r75")/TARGET/"result.json"))
    prev=pop.check(pop.read(Path("janus_model/state/population-r77")/TARGET/"result.json"))
    prior_plan=pop.check(pop.read(Path("janus_model/state/population-r77")/TARGET/"plan.json"))
    access=pop.check(pop.read(Path("janus_model/state/population-r76")/h.HABITAT/"result.json"))
    need(hist["sha256"]==h.R75 and prev["sha256"]==R77 and prev["plan_sha256"]==prior_plan["sha256"] and access["sha256"]==h.R76,"R78_EVIDENCE")
    need(prev["agent_updates"]==80 and hist["document_effect_labels"]==24,"R78_HISTORY")
    # Use actual canonical PIPPI gate. No independent exact capability epochs
    # have been earned by the population. Never manufacture mode authority.
    authority=0.;epochs=0;mode=jux.search_mode(authority,epochs)
    need(mode=="COLD_JUXTAPOSE_FULL","R78_MODE")
    need(jux.SOURCE_CODE["git_blob_sha1"]=="0b2325d8207440a12413edc05351c1bae269dd2f","R78_ORIGIN")
    module=Path("tools/essence_v36_juxtapose_exact.py")
    need(subprocess.check_output(["git","hash-object",str(module)],text=True).strip()=="043c098932782c50936b0afd9b5ee92cb7ab89ca","R78_ESSENCE_PIN")
    rows=[]
    for group in hist["groups"].values():
        for v in group["labels"]:
            rows.append({"agent":group["agent"],"doc":v["source_sha256"],"x":h.feat(group["agent"],v["gradient_cosine"],v["probe_train_loss"]),"y":v["common_held_gain"],"risk":v["protected_risk"]})
    for a,v in prev["agents"].items():
        for label in v["labels"]:
            d=prior_plan["forecasts"][a]["documents"][label["doc"]]
            rows.append({"agent":a,"doc":d["source_sha256"],"x":h.feat(a,d["cosine"],d["probe_loss"]),"y":label["actual_gain"],"risk":label["risk"]})
    need(len(rows)==32 and len({v["doc"] for v in rows})==14,"R78_HISTORY_LABELS")
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    # Group by exact source identity; retain the R77 mean baseline.
    ids=sorted({v["doc"] for v in rows});models=[];states=[];cv=[]
    for fold in range(6):
        excluded=set(ids[fold::6]);train=[v for v in rows if v["doc"] not in excluded];test=[v for v in rows if v["doc"] in excluded]
        predict,state=h.fit(train,57810+fold);models.append(predict);states.append(state)
        for v in test:
            naive=statistics.mean(z["y"] for z in train if z["agent"]==v["agent"])
            est=predict(v["x"]);cv.append({"doc":v["doc"],"agent":v["agent"],"actual":v["y"],"prediction":est,"mean":naive,"neural_abs":abs(est-v["y"]),"mean_abs":abs(naive-v["y"])})
    errors={k:statistics.mean(v[k+"_abs"] for v in cv) for k in ("neural","mean")}
    need(subprocess.check_output(["git","-C","genesis-r76","rev-parse","HEAD"],text=True).strip()==h.GENESIS,"R78_GENESIS")
    path=Path("genesis-r76/tools/population_registry_habitat_r76.py")
    spec=importlib.util.spec_from_file_location("habitat_r78",path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    hab=mod.RegistryHabitat("registry-r76");need(hab.census()==access["catalog"],"R78_CATALOG")
    discovered=hab.search(("juxtapose",),extension=".json",limit=256)
    found={o["path"]:o for o in discovered};need(set(DOCS)<=set(found),"R78_DISCOVERY")
    items=[];seen={v["doc"] for v in rows}
    for i,(name,blob) in enumerate(DOCS.items()):
        o=found[name];need(o["git_blob_sha"]==blob and o["sha256"] not in seen,"R78_SOURCE")
        start=time.process_time();raw=hab.read(name,65536);parts=h.split(raw,o["sha256"]);need(parts is not None,"R78_SPLIT")
        tk,hk,tt,ht=parts;tp=OUT/f"{i}-train.txt";hp=OUT/f"{i}-held.txt"
        tr=q.tokens(tt,tp);he=q.tokens(ht,hp)
        items.append(({"path":name,"blob":blob,"source_sha256":o["sha256"],"train_fields":tk,"held_fields":hk,"train_sha256":pop.c.filehash(tp),"held_sha256":pop.c.filehash(hp),"prepare_cpu_seconds":time.process_time()-start},tr,he))
    datasets={a:p.build(a) for a in p.AGENTS};pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R78_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);held=[v[2] for v in items];parents={};banks={};forecasts={}
    for a in p.AGENTS:
        entry=current["agents"][a]["working"];model,m,state=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"));parents[a]=(model,entry,m,state)
        for seed in SEEDS:
            key=a+":"+str(seed);ctx=model.config.context_length;g=torch.Generator().manual_seed(seed+1);start=time.process_time()
            own=q.batch(datasets[a][0][0],4,ctx,g);_,u=q.grad(model,own);own_cpu=time.process_time()-start
            docs=[]
            for i,(meta,tr,he) in enumerate(items):
                start=time.process_time();xy=q.batch(tr,4,ctx,torch.Generator().manual_seed(seed+100+i));loss,v=q.grad(model,xy);cos=float(torch.dot(u,v))/max(float(u.norm()*v.norm()),1e-30)
                est=[fn(h.feat(a,cos,loss)) for fn in models];need(all(math.isfinite(z) for z in est),"R78_FORECAST")
                docs.append({"doc":i,"cosine":cos,"probe_loss":loss,"mean":statistics.mean(est),"spread":statistics.stdev(est),"probe_cpu_seconds":time.process_time()-start})
            ranked=sorted(range(4),key=lambda i:-(docs[i]["mean"]-docs[i]["spread"]))
            # WARM diversifies ends; HOT uses order. Both remain shadow only.
            warm=[ranked[0],ranked[-1],ranked[1],ranked[-2]]
            forecasts[key]={"mode":mode,"cold_order":list(range(4)),"warm_shadow_order":warm,"hot_shadow_order":ranked,"documents":docs,"own_probe_cpu_seconds":own_cpu}
            bank=[]
            for step in range(STEPS):
                common=q.batch(datasets[a][0][0],8,ctx,g);extra=q.batch(datasets[a][0][0],4,ctx,g)
                bank.append([(torch.cat((common[0],x)),torch.cat((common[1],y))) for x,y in [extra]+[q.batch(v[1],4,ctx,torch.Generator().manual_seed(seed+200+step)) for v in items]])
            banks[key]=bank
    plan=seal({"schema":"janus.population.juxtapose.r78.plan.v1","run":os.environ["GITHUB_RUN_ID"],"parent":TARGET,"r77":R77,"historical_rows":rows,"cv":cv,"cv_mae":errors,"fold_models":states,"predictor_updates":240,"mode":mode,"authority_score":authority,"independent_exact_epochs":epochs,"essence_source":jux.SOURCE_CODE,"essence_module_sha256":pop.c.filehash(module),"catalog":access["catalog"],"discovered_count":len(discovered),"eligible_sources":[v[0] for v in items],"seeds":list(SEEDS),"forecasts":forecasts,"batch_hashes":{k:[[pop.c.batch_digest(*xy) for xy in row] for row in bank] for k,bank in banks.items()},"selection_authority":False,"authority":False})
    pop.write(OUT/"plan.json",plan);print("R78_PLAN",plan["sha256"],mode,json.dumps(errors),flush=True)
    results={}
    for a in p.AGENTS:
        model,entry,m,state=parents[a];base=q.assess(model,datasets,anchor,held);peer=next(k for k in p.AGENTS if k!=a)
        for seed in SEEDS:
            key=a+":"+str(seed);arms=[]
            for arm in range(5):
                n.seed_everything(seed);candidate=copy.deepcopy(model).train();opt=torch.optim.AdamW(candidate.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01);g=torch.Generator().manual_seed(seed)
                offset=pop.c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],candidate,opt,g,alpha=1.,beta=1.);need(offset==36,"R78_OFFSET");opt.param_groups[0]["lr"]=LR
                trace=[];start=time.process_time()
                for i,row in enumerate(banks[key],1):
                    x,y=row[arm];logits,loss=candidate(x,y);val=n.maat_guarded_step(candidate,opt,logits,loss,i);trace.append({"step":i,"batch":pop.c.batch_digest(x,y),"loss_hex":val.hex()})
                cpu=time.process_time()-start;start=time.process_time();after=q.assess(candidate,datasets,anchor,held);eval_cpu=time.process_time()-start;old=base["protected"];new=after["protected"]
                gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
                risk=max(0.,*(new[k]/old[k]-1 for k in (a,peer,"anchor")))
                need(all(z["step"].item()==44 for z in opt.state.values()),"R78_STEPS")
                arms.append({"document":arm-1 if arm else None,"after":after,"risk":risk,"local_gate":bool(gate["promote"] and new[peer]<=old[peer]*1.0005),"train_cpu_seconds":cpu,"eval_cpu_seconds":eval_cpu,"trace":trace,"gradient_updates":len(trace),"tensor_sha256":r.tensors(candidate)})
            labels=[];control=arms[0]
            for i,v in enumerate(arms[1:]):
                gain=statistics.mean((x-y)/z for x,y,z in zip(control["after"]["registry_held"],v["after"]["registry_held"],base["registry_held"]))
                cost=(v["train_cpu_seconds"]+items[i][0]["prepare_cpu_seconds"])/max(control["train_cpu_seconds"],1e-9)
                labels.append({"doc":i,"actual_gain":gain,"risk":v["risk"],"value":gain/(cost+1e-6)-v["risk"],"local_gate":v["local_gate"]})
            # Only protected positive witnesses count. Exhaustive scope is this
            # four-document cohort, not the full catalog or mathematical proof.
            acceptable=[z for z in labels if z["local_gate"] and z["actual_gain"]>0]
            best=max(acceptable,key=lambda z:z["value"])["doc"] if acceptable else None
            shadow={}
            for name in ("warm_shadow_order","hot_shadow_order"):
                order=forecasts[key][name];first=next((i for i in order if any(z["doc"]==i for z in acceptable)),None)
                used=len(order) if first is None else order.index(first)+1
                screen=forecasts[key]["own_probe_cpu_seconds"]+sum(z["probe_cpu_seconds"] for z in forecasts[key]["documents"])
                cpu=screen+sum(arms[i+1]["train_cpu_seconds"]+arms[i+1]["eval_cpu_seconds"]+items[i][0]["prepare_cpu_seconds"] for i in order[:used])
                shadow[name]={"first_verified":first,"checks":used,"full_best":best,"regret":None if first is None or best is None else labels[best]["value"]-labels[first]["value"],"counterfactual_cpu_seconds":cpu,"executed_mode":False}
            results[key]={"agent":a,"seed":seed,"base":base,"arms":arms,"labels":labels,"cold_coverage":1.0,"best_protected":best,"shadow":shadow}
            print("R78_GROUP",key,json.dumps({"labels":labels,"best_protected":best,"shadow":shadow}),flush=True)
    # M2R-inspired Welford aggregates of actual, non-synthetic episodes.
    memory={}
    for key,group in results.items():
        a=group["agent"]
        for v in group["labels"]:
            k=a+":"+items[v["doc"]][0]["source_sha256"];z=memory.setdefault(k,{"count":0,"mean_gain":0.,"M2":0.})
            z["count"]+=1;delta=v["actual_gain"]-z["mean_gain"];z["mean_gain"]+=delta/z["count"];z["M2"]+=delta*(v["actual_gain"]-z["mean_gain"])
    result=seal({"schema":"janus.population.juxtapose.r78.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"parent":TARGET,"mode":mode,"groups":results,"m2r_inspired_memory":memory,"predictor_updates":240,"agent_updates":sum(v["gradient_updates"] for a in results.values() for v in a["arms"]),"document_labels":16,"scope":"bounded COLD cohort, original ESSENCE mode function only, shadow WARM/HOT orders, held-field NLL not exact CNF proof or independent skill, no weight archives or working promotion","production_promotion":False,"independent_ego":False,"authority":False,"gs_delta":0})
    need(result["agent_updates"]==160 and len(results)==4 and pop.head()["sha256"]==TARGET,"R78_RESULT")
    DEST.mkdir(parents=True,exist_ok=False);pop.write(DEST/"plan.json",plan);pop.write(DEST/"result.json",result);print("R78_RESULT",result["sha256"],flush=True)
if __name__=="__main__":main()

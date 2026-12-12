"""SPAWNCH R7.9: bounded distributed FULL-model COLD JUXTAPOSE stress.
Actual G3 descendants, not historical resident identity or production admission.
Each CPU worker runs four independent paired cohorts of five candidates.
"""
import concurrent.futures as cf,copy,hashlib,json,math,multiprocessing as mp,os,resource,statistics,subprocess,sys,time
from pathlib import Path
import torch
from tools import population_juxtapose_r78 as j,population_metabolism_r77 as h,population_knowledge_r74 as q,demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from tools import essence_v36_juxtapose_exact as exact
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
TARGET=q.TARGET
R78="b092a0fa036b8576cc9d78a113d5a9e2c103f955bd1413075bbfe96d429d27cc"
OUT=Path("runtime/r79")
STEPS=8
LR=1.5e-5
def need(ok,msg):
    if not ok:raise ValueError(msg)
def memory_available():
    return int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))
def guard(deadline):
    need(time.monotonic()<deadline,"R79_CPU_WALL_BUDGET")
    need(memory_available()>2*1024*1024,"R79_HOST_MEMORY_RESERVE")
    need(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<1536*1024,"R79_WORKER_RSS_GUARD")
def worker(shard,slot,workers,source):
    pop.c.configure()
    sys.path.insert(0,str(Path("spawnch-r79/tools").resolve()))
    from spawnch_poroelastic_r11 import current_rss
    start=time.monotonic();deadline=start+480
    folder=OUT/f"worker-{slot}";folder.mkdir(parents=True,exist_ok=False);p.OUT=folder
    head=pop.head();need(head["sha256"]==TARGET,"R79_PARENT")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R79_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    tr=[n.tokens(OUT/f"doc-{i}-train.txt") for i in range(4)]
    he=[n.tokens(OUT/f"doc-{i}-held.txt") for i in range(4)]
    a=p.AGENTS[slot%2];peer=next(k for k in p.AGENTS if k!=a)
    entry=head["agents"][a]["working"];root=folder/"parent"
    model,m,state=pop.unpack(pop.ROOT,entry,root)
    need(sum(v.numel() for v in model.parameters())==446208,"R79_PARAMETER_COUNT")
    base=q.assess(model,datasets,anchor,he)
    groups=[]
    for cohort in range(4):
        if time.monotonic()+30>=deadline or memory_available()<=2*1024*1024:break
        seed=579000+shard*1000+slot*100+cohort
        g=torch.Generator().manual_seed(seed+1);bank=[]
        for i in range(STEPS):
            common=q.batch(datasets[a][0][0],8,model.config.context_length,g)
            extra=q.batch(datasets[a][0][0],4,model.config.context_length,g)
            repl=[extra]+[q.batch(t,4,model.config.context_length,torch.Generator().manual_seed(seed+200+i)) for t in tr]
            bank.append([(torch.cat((common[0],x)),torch.cat((common[1],y))) for x,y in repl])
        rows=[]
        for arm in range(5):
            guard(deadline);n.seed_everything(seed)
            child=copy.deepcopy(model).train()
            opt=torch.optim.AdamW(child.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            rng=torch.Generator().manual_seed(seed)
            offset=pop.c.inherit_optimizer(root,m["identity"],m["sha256"],child,opt,rng,alpha=1.,beta=1.)
            need(offset==36,"R79_INHERIT");opt.param_groups[0]["lr"]=LR
            trace=[];wall_start=time.time_ns();cpu=time.process_time()
            for step,row in enumerate(bank,1):
                guard(deadline)
                x,y=row[arm];ts=time.time_ns();logits,loss=child(x,y)
                val=n.maat_guarded_step(child,opt,logits,loss,step);te=time.time_ns()
                trace.append({"step":step,"batch":pop.c.batch_digest(x,y),"loss_hex":val.hex(),"start_ns":ts,"end_ns":te})
            wall_end=time.time_ns();train_cpu=time.process_time()-cpu
            after=q.assess(child,datasets,anchor,he);old=base["protected"];new=after["protected"]
            gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
            risk=max(0.,*(new[k]/old[k]-1 for k in (a,peer,"anchor")))
            need(all(z["step"].item()==44 for z in opt.state.values()),"R79_OPTIMIZER")
            tensor=r.tensors(child);need(tensor!=entry["tensor_sha256"],"R79_UNCHANGED")
            identity=f"{os.environ['GITHUB_RUN_ID']}:{shard}:{slot}:{cohort}:{arm}"
            rows.append({"id":identity,"document":None if arm==0 else arm-1,"tensor":tensor,"parent":entry["tensor_sha256"],"offset":offset,"updates":len(trace),"trace":trace,"train_cpu_seconds":train_cpu,"train_start_ns":wall_start,"train_end_ns":wall_end,"after":after,"risk":risk,"local_gate":bool(gate["promote"] and new[peer]<=old[peer]*1.0005),"rss_kib":current_rss()})
            del child,opt
        labels=[]
        for i,row in enumerate(rows[1:]):
            gain=statistics.mean((x-y)/z for x,y,z in zip(rows[0]["after"]["registry_held"],row["after"]["registry_held"],base["registry_held"]))
            labels.append({"doc":i,"gain":gain,"risk":row["risk"],"gate":row["local_gate"]})
        groups.append({"agent":a,"seed":seed,"cohort":cohort,"rows":rows,"labels":labels})
        print("R79_COHORT",shard,slot,cohort,len(rows),flush=True)
    return {"slot":slot,"pid":os.getpid(),"agent":a,"groups":groups,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"elapsed_seconds":time.monotonic()-start}
def main(shard):
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R79_SCOPE")
    need(0<=shard<16,"R79_SHARD")
    need(exact.search_mode(0.,0)=="COLD_JUXTAPOSE_FULL","R79_MODE")
    prior=pop.check(pop.read(j.DEST/"result.json"));plan=pop.check(pop.read(j.DEST/"plan.json"))
    need(prior["sha256"]==R78 and prior["plan_sha256"]==plan["sha256"] and pop.head()["sha256"]==TARGET,"R79_PREDECESSOR")
    OUT.mkdir(parents=True,exist_ok=False)
    source=[]
    for i,meta in enumerate(plan["eligible_sources"]):
        path=Path("registry-r79")/meta["path"];raw=path.read_bytes()
        need(hashlib.sha256(raw).hexdigest()==meta["source_sha256"],"R79_SOURCE_HASH")
        parts=h.split(raw,meta["source_sha256"]);need(parts is not None,"R79_SPLIT")
        tk,hk,tt,ht=parts
        tp=OUT/f"doc-{i}-train.txt";hp=OUT/f"doc-{i}-held.txt"
        q.tokens(tt,tp);q.tokens(ht,hp)
        need(pop.c.filehash(tp)==meta["train_sha256"] and pop.c.filehash(hp)==meta["held_sha256"],"R79_SPLIT_HASH")
        source.append(meta["source_sha256"])
    need(len(source)==4,"R79_SOURCE_COUNT")
    cpus=len(os.sched_getaffinity(0));available=memory_available()
    workers=min(4,cpus,max(1,(available-2*1024*1024)//(1536*1024)))
    need(available>4*1024*1024 and workers>=2,"R79_RESOURCE_HOLD")
    print("R79_CAPACITY",shard,cpus,available,workers,flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(worker,shard,s,workers,source) for s in range(workers)]
        records=[f.result() for f in futures]
    rows=[v for w in records for g in w["groups"] for v in g["rows"]]
    ids=[v["id"] for v in rows];need(len(ids)==len(set(ids)) and len({v["tensor"] for v in rows})==len(rows),"R79_UNIQUE")
    result=seal({"schema":"janus.population.spawnch.r79.shard.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":1,"shard":shard,"machine_id_sha256":hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest(),"runner":os.environ.get("RUNNER_NAME"),"source_commit":os.environ["GITHUB_SHA"],"parent":TARGET,"r78":R78,"sources":source,"cpu_affinity":cpus,"initial_available_kib":available,"workers":workers,"records":records,"candidates":len(rows),"updates":sum(v["updates"] for v in rows),"full_model_parameters":446208,"mode":"COLD_JUXTAPOSE_FULL","authority":False,"production_promotion":False,"gs_delta":0})
    pop.write(OUT/"shard.json",result);print("R79_SHARD",shard,len(rows),result["updates"],result["sha256"],flush=True)
if __name__=="__main__":main(int(sys.argv[1]))

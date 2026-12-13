"""Inherited CHAMPION LEAGUE R2: two isolated workers versus serial control.
Development only. Original R1 remains immutable. No production authority.
"""
import concurrent.futures,gzip,json,math,os,random,shutil,subprocess,sys,time
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified,digest

PROTOCOL="https://github.com/Hawkar-usls/janus-meta-registry/blob/57a3d343ccce96aaa61076f4f182bf6056be2b4c/data/JANUS-CHAMPION-LEAGUE-ASYNC-R2-NATIVE-SCOUT-PILOT-PROTOCOL-2026-12-13.json"
SOURCE=Path("demiurge/conductor/state/CHAMPION_LEAGUE_BIDIRECTIONAL_R1/f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9")
SEAL="770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708"
DEST=Path("demiurge/conductor/state/CHAMPION_LEAGUE_ASYNC_R2")/SEAL
WORK=Path("runtime/champion-league-async-r2")
AGENTS=("CHAMPION","SCOUT_GENESIS_17","SCOUT_HRAIN_02")
ARMS=("OWN","SELECTIVE_DONOR")
STEPS=2
LR=7.5e-6
DOSE=.05
def need(ok,msg):
    if not ok:raise ValueError(msg)
def checked(path):
    d=json.loads(path.read_bytes());need(verified(d) and d["authority"] is False,"SEAL");return d
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as f:json.dump(seal(obj),f,sort_keys=True,allow_nan=False)
def sources():
    d=checked(SOURCE/"result.json");p=checked(SOURCE/"plan.json")
    need(d["sha256"]==SEAL and d["plan"]==p["sha256"] and d["actual_updates"]==36
         and d["production_promotion"] is False and set(d["rows"])==set(AGENTS),"R1_BIND")
    return d,p
def ready():
    return (SOURCE/"result.json").is_file() and not DEST.exists() and sources()[0]["run"]!=os.environ.get("GITHUB_RUN_ID")
def prepare(root):
    import torch
    from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r,conductor_candidate_continuity_r12 as custody,conductor_organic_g3_champion_r1 as g3
    from janus_model import train_registry as n
    pop.c.configure()
    d,prior=sources()
    need(pop.c.filehash(p.PARENT)==d["champion"],"PRODUCTION_PARENT_CHANGED")
    root.mkdir(parents=True,exist_ok=False);p.OUT=root
    datasets={a:p.build(a) for a in p.AGENTS}
    need(all(datasets[a][1]==prior["corpora"][a] for a in p.AGENTS),"CORPUS_BIND")
    g3row=g3.read(g3.ROOT/"3/result.json")
    need(g3row["sha256"]==d["g3"],"G3_BIND")
    models={};states={};baseline={};references={};banks={};frozen={}
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    for a in AGENTS:
        row=d["rows"][a]["SELECTIVE_DONOR"];folder=root/(a+"-parent")
        need(row["retention"] is True and row["updates"]==4,"R1_RESEARCH_PARENT")
        m,manifest,s,offset=custody.restore(SOURCE,row["archive"],a,row["tensor"],folder,prior["parents"][a],prior["sha256"])
        need(offset==row["optimizer_steps"] and s["trace"]==row["trace"],"R1_TRACE")
        now=pop.c.fingerprint();runtime=manifest["identity"]["runtime"]
        need(all(runtime[k]==now[k] for k in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")),"RUNTIME_BIND")
        models[a]=m.eval();states[a]=(manifest,s,offset,folder)
        baseline[a]=r.evaluate(m,datasets,anchor)
        references[a]=g3row["agents"][a]["original_reference"] if a in p.AGENTS else prior["baseline"][a]
    for a in AGENTS:
        m=models[a];gen=torch.Generator();gen.set_state(states[a][1]["batch_rng"]);bank=[]
        with torch.no_grad():
            for i in range(STEPS):
                domain=a if a in p.AGENTS else p.AGENTS[i]
                donor="CHAMPION" if a in p.AGENTS else domain
                x,y=n.batch_from(datasets[domain][0][0],12,m.config.context_length,gen)
                batch=pop.c.batch_digest(x,y)
                need(batch not in {q["batch"] for q in prior["bank"][a]["draws"]} and batch not in {q["batch"] for q in bank},"BATCH_REPLAY")
                logits,loss=m(x,y);teacher=models[donor](x)[0].detach()
                need(logits.shape==teacher.shape and torch.isfinite(teacher).all().item(),"DONOR_SHAPE")
                from tools.conductor_champion_league_bidirectional_r1 import ce
                mask=(ce(logits,y)-ce(teacher,y))>.1
                bank.append({"x":x,"y":y,"teacher":teacher,"mask":mask,"batch":batch,"donor":donor,"domain":domain})
        banks[a]=(bank,gen.get_state().clone())
        frozen[a]=[{"batch":q["batch"],"donor":q["donor"],"domain":q["domain"],"positive_tokens":int(q["mask"].sum())} for q in bank]
    plan={"schema":"janus.champion_league.async.r2.plan","protocol":PROTOCOL,"source":SEAL,
          "champion":d["champion"],"parents":{a:d["rows"][a]["SELECTIVE_DONOR"]["tensor"] for a in AGENTS},
          "archives":{a:d["rows"][a]["SELECTIVE_DONOR"]["archive"]["sha256"] for a in AGENTS},
          "baseline":baseline,"references":references,"batches":frozen,"steps":STEPS,"arms":list(ARMS),"lr":LR,"dose":DOSE,
          "authority":False}
    return plan,models,states,banks,datasets,anchor
def plan_worker():
    plan,*_=prepare(WORK/"plan-preparation");write(DEST/"plan.json",plan)
def worker(mode,a):
    import torch
    from torch.nn import functional as F
    from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r,conductor_candidate_continuity_r12 as custody
    from tools.conductor_champion_league_bidirectional_r1 import target
    from janus_model import train_registry as n
    begin=time.monotonic_ns();cpu=time.process_time()
    root=WORK/mode/a
    plan,models,states,banks,datasets,anchor=prepare(root)
    fixed=checked(DEST/"plan.json")
    need(seal(plan)==fixed,"FROZEN_PLAN_MISMATCH")
    manifest,s,offset,folder=states[a];bank,batch_rng=banks[a];rows={}
    for arm in ARMS:
        import copy
        child=copy.deepcopy(models[a]).train()
        opt=torch.optim.AdamW(child.parameters(),lr=s["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
        gen=torch.Generator()
        restored=pop.c.restore(folder,manifest["identity"],manifest["sha256"],child,opt,gen)
        need(restored==s["trace"] and custody.exact_state(dict(child.state_dict()),s["model"])
             and custody.exact_state(opt.state_dict(),s["optimizer"]) and random.getstate()==s["python_rng"]
             and torch.equal(torch.get_rng_state(),s["torch_rng"]) and torch.equal(gen.get_state(),s["batch_rng"]),"EXACT_PARENT")
        gen.set_state(batch_rng);opt.param_groups[0]["lr"]=LR
        trace=[];donor_steps=0
        op=digest({"plan":fixed["sha256"],"recipient":a,"arm":arm,"parent":fixed["parents"][a]})
        for i,q in enumerate(bank,1):
            x,y=q["x"],q["y"];logits,loss=child(x,y);obj=loss
            if arm=="SELECTIVE_DONOR" and q["mask"].any():
                kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(q["teacher"],dim=-1),reduction="none").sum(-1)[q["mask"]].mean()
                params=tuple(child.parameters())
                u=torch.autograd.grad(loss,params,retain_graph=True);v=torch.autograd.grad(kl,params,retain_graph=True)
                dot=sum(float((aa.detach().double()*bb.detach().double()).sum()) for aa,bb in zip(u,v))
                need(math.isfinite(dot),"ALIGNMENT")
                if dot>0:obj=loss+DOSE*kl;donor_steps+=1
            val=n.maat_guarded_step(child,opt,logits,obj,i)
            trace.append({"step":i,"batch_sha256":q["batch"],"loss_hex":val.hex()})
        py=random.getstate();trng=torch.get_rng_state().clone();brng=gen.get_state().clone()
        after=r.evaluate(child.eval(),datasets,anchor);tensor=r.tensors(child)
        random.setstate(py);torch.set_rng_state(trng);gen.set_state(brng)
        need(tensor!=fixed["parents"][a] and all(z["step"].item()==offset+STEPS for z in opt.state.values()),"UPDATES")
        need(all(math.isfinite(v) and v>0 for v in after.values()),"FINITE_EVAL")
        retention=all(after[k]<=fixed["baseline"][a][k]*1.0005 and after[k]<=fixed["references"][a][k]*1.0005 for k in after)
        ident={"agent":a,"parent":fixed["parents"][a],"plan":fixed["sha256"],"steps":STEPS,"config":child.config.to_dict(),
               "runtime":pop.c.fingerprint(),"optimizer_step_offset":offset,"method":"CHAMPION_LEAGUE_ASYNC_R2","operation":op}
        w=root/arm
        rc=pop.c.save(w,ident,child,opt,gen,trace);s2,_=pop.c.read(w,ident,rc["manifest_sha256"])
        need(custody.exact_state(s2["model"],dict(child.state_dict())) and custody.exact_state(s2["optimizer"],opt.state_dict())
             and s2["python_rng"]==py and torch.equal(s2["torch_rng"],trng) and torch.equal(s2["batch_rng"],brng) and s2["trace"]==trace,"CANDIDATE_READBACK")
        archive=gzip.compress((w/"latest.json").read_bytes(),compresslevel=6,mtime=0);need(len(archive)<=8*1024*1024,"ARCHIVE_BOUND")
        with (root/(arm+".json.gz")).open("xb") as f:f.write(archive)
        rows[arm]={"operation":op,"tensor":tensor,"after":after,"target_loss":target(a,after),"retention":retention,
                   "donor_steps":donor_steps,"updates":STEPS,"optimizer_steps":offset+STEPS,"trace":trace,
                   "archive":{"sha256":pop.c.filehash(root/(arm+".json.gz")),"manifest":rc["manifest_sha256"]}}
    write(root/"result.json",{"agent":a,"rows":rows,"plan":fixed["sha256"],"authority":False,
         "cpu_seconds":time.process_time()-cpu,"start_ns":begin,"end_ns":time.monotonic_ns()})
def invoke(*args):
    subprocess.run([sys.executable,"-m","tools.conductor_champion_league_async_r2",*args],check=True,timeout=180,
                   env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    if not ready():return
    DEST.mkdir(parents=True,exist_ok=False);WORK.mkdir(parents=True,exist_ok=False)
    write(DEST/"reservation.json",{"source":SEAL,"protocol":PROTOCOL,"run":os.environ["GITHUB_RUN_ID"],"max_physical_updates":24,"authority":False})
    try:
        begin=time.monotonic_ns();invoke("plan")
        preparation=(time.monotonic_ns()-begin)/1e9
        fixed=checked(DEST/"plan.json");modes={}
        for mode,width in (("serial",1),("parallel",2)):
            start=time.monotonic_ns()
            with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
                list(pool.map(lambda a:invoke("worker",mode,a),AGENTS))
            wall=(time.monotonic_ns()-start)/1e9
            results={a:checked(WORK/mode/a/"result.json") for a in AGENTS}
            need(all(v["agent"]==a and v["plan"]==fixed["sha256"] for a,v in results.items()),"RESULT_BIND")
            modes[mode]={"wall_seconds":wall,"cpu_seconds":sum(v["cpu_seconds"] for v in results.values()),"workers":results}
        serial=modes["serial"]["workers"];parallel=modes["parallel"]["workers"]
        exact=all(serial[a]["rows"]==parallel[a]["rows"] for a in AGENTS)
        need(exact,"SERIAL_PARALLEL_MISMATCH")
        ops=[v["operation"] for a in AGENTS for v in parallel[a]["rows"].values()]
        need(len(set(ops))==6,"OPERATION_ACCOUNTING")
        from janus_model.extensions.native_continuity import filehash
        need(filehash(Path("janus_model/checkpoints/promoted.pt"))==fixed["champion"],"PRODUCTION_MUTATION")
        for a in AGENTS:
            src=WORK/"parallel"/a/"SELECTIVE_DONOR.json.gz";dst=DEST/(a+"-selective.json.gz")
            need(filehash(src)==parallel[a]["rows"]["SELECTIVE_DONOR"]["archive"]["sha256"],"ARCHIVE_HASH")
            shutil.copyfile(src,dst);need(filehash(dst)==filehash(src),"ARCHIVE_READBACK")
        feedback={}
        for a in AGENTS:
            rows=parallel[a]["rows"];own=rows["OWN"];sel=rows["SELECTIVE_DONOR"]
            feedback[a]={"relative_gain_vs_own":(own["target_loss"]-sel["target_loss"])/own["target_loss"],
                         "retention":sel["retention"],"donor_steps":sel["donor_steps"],"adaptive_threshold_status":"HOLD_NO_INDEPENDENT_CALIBRATION"}
        rows=list(parallel.values());overlap=sum(max(0,min(a["end_ns"],b["end_ns"])-max(a["start_ns"],b["start_ns"])) for i,a in enumerate(rows) for b in rows[i+1:])/1e9
        write(DEST/"result.json",{"status":"MATCHED_ASYNC_TRAINING_COMPLETE__INDEPENDENT_SKILL_HOLD","source":SEAL,"plan":fixed["sha256"],
              "run":os.environ["GITHUB_RUN_ID"],"physical_updates":24,"unique_research_updates":12,"benchmark_replay_updates":12,
              "production_promotion":False,"independent_exam":False,"exact_serial_parallel":exact,"plan_preparation_wall_seconds":preparation,
              "modes":modes,"parallel_overlap_seconds":overlap,"measured_speedup":modes["serial"]["wall_seconds"]/modes["parallel"]["wall_seconds"],
              "feedback":feedback,"authority":False,"gs_delta":0})
        print("CHAMPION_LEAGUE_ASYNC_R2",modes["serial"]["wall_seconds"],modes["parallel"]["wall_seconds"],overlap,flush=True)
    except Exception as exc:
        write(DEST/"failure.json",{"status":"HOLD_PARTIAL_OR_FAILED","source":SEAL,"run":os.environ["GITHUB_RUN_ID"],
              "error":type(exc).__name__+":"+str(exc)[:200],"physical_updates":None,"authority":False,"gs_delta":0})
        raise
if __name__=="__main__":
    if sys.argv[1:]==["plan"]:plan_worker()
    elif len(sys.argv)==4 and sys.argv[1]=="worker" and sys.argv[2] in ("serial","parallel") and sys.argv[3] in AGENTS:worker(sys.argv[2],sys.argv[3])
    elif len(sys.argv)==1:main()
    else:raise ValueError("ARGS")

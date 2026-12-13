"""Bounded continuation of AGAPE R3 research candidates, never champion replacement."""
import copy,gzip,json,os,random,subprocess
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal,digest
from janus_model.extensions import organic_continuity as oc
ROOT=Path("demiurge/conductor/state/ORGANIC_CANDIDATE_R12")
R3=Path("demiurge/conductor/state/AGAPE_ADAPTIVE_R3")
ATTEST=Path("janus_model/state/organic-continuity/attestations")
OUT=Path("runtime/organic-candidate-r12")
MAX_GENERATIONS=2
STEPS=12
LR=7.5e-6
def need(x,msg):
    if not x:raise ValueError(msg)
def exact_state(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(exact_state(x,y) for x,y in zip(a,b))
    return a==b
def source(h):
    root=R3/h["sha256"]
    result=pop.check(pop.read(root/"result.json"));plan=pop.check(pop.read(root/"plan.json"))
    need(result["parent"]==h["sha256"] and result["plan"]==plan["sha256"],"R12_R3_BIND")
    receipt=pop.check(pop.read(ATTEST/h["sha256"]/(result["sha256"]+".json")))
    need(receipt["candidate_result"]==result["sha256"] and receipt["producer_run"]==result["run"] and receipt["producer_run"]!=receipt["consumer_run"] and receipt["consumer_run"]!=os.environ["GITHUB_RUN_ID"] and receipt["exams"]["CONTINUITY"]=="PASS","R12_SEPARATE_CUSTODY")
    return root,result,receipt
def restore(root,arc,agent,tensor,work,expected_parent,plan):
    file=root/arc["name"]
    need(pop.c.filehash(file)==arc["sha256"],"R12_ARCHIVE_HASH")
    raw=gzip.decompress(file.read_bytes());need(len(raw)<=pop.c.MAX_FILE,"R12_SIZE")
    work.mkdir(parents=True,exist_ok=False);(work/"latest.json").write_bytes(raw)
    ident=pop.read(work/"latest.json")["manifest"]["identity"]
    s,m=pop.c.read(work,ident,arc["manifest"])
    need(ident["agent"]==agent and ident["parent"]==expected_parent and ident["plan"]==plan,"R12_LINEAGE")
    model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(ident["config"]))
    model.load_state_dict(s["model"],strict=True);need(r.tensors(model)==tensor,"R12_TENSORS")
    offset=ident["optimizer_step_offset"]+m["step"]
    need(all(v["step"].item()==offset for v in s["optimizer"]["state"].values()),"R12_OPTIMIZER")
    return model.eval(),m,s,offset
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R12_SCOPE")
    h=pop.head();root,r3,att=source(h);dest=ROOT/h["sha256"]/r3["sha256"]
    prev=[]
    for i in range(1,MAX_GENERATIONS+1):
        f=dest/str(i)/"result.json"
        if f.exists():
            x=pop.check(pop.read(f));need(x["generation"]==i and x["r3"]==r3["sha256"] and x["previous"]==(prev[-1]["sha256"] if prev else None),"R12_CHAIN")
            xp=pop.check(pop.read(dest/str(i)/"plan.json"))
            need(x["plan"]==xp["sha256"] and xp["generation"]==i and xp["previous"]==x["previous"] and xp["run"]==x["run"] and xp["population"]==h["sha256"] and xp["r3"]==r3["sha256"],"R12_PREVIOUS_PLAN_BIND")
            need(set(x["agents"])==set(p.AGENTS) and x["gradient_updates"]==sum(v["gradient_updates"] for v in x["agents"].values()),"R12_PREVIOUS_ACCOUNTING")
            for a,v in x["agents"].items():
                need(v["gradient_updates"]==len(v["trace"])==STEPS and v["optimizer_steps"]==v["inherited_steps"]+STEPS and [t["batch_sha256"] for t in v["trace"]]==xp["batches"][a],"R12_PREVIOUS_TRACE_BIND")
            prev.append(x)
        else:break
    if len(prev)>=MAX_GENERATIONS:print("R12_BOUNDED_GENERATIONS_COMPLETE");return
    gen=len(prev)+1;target=dest/str(gen);need(not target.exists(),"R12_PARTIAL_HOLD")
    if prev:
        need(prev[-1]["run"]!=os.environ["GITHUB_RUN_ID"],"R12_CROSS_RUN")
        need(all(prev[-1]["agents"][a]["research_continuation_eligible"] for a in p.AGENTS),"R12_G2_BOTH_G1_REQUIRED")
        need(len({prev[-1]["agents"][a]["tensor"] for a in p.AGENTS})==len(p.AGENTS),"R12_G1_INDIVIDUALITY")
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS};pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R12_CORPUS")
    train={z["clean_sha256"] for _,v in datasets.values() for z in v["records"] if z["split"]=="train"}
    hold={z["clean_sha256"] for _,v in datasets.values() for z in v["records"] if z["split"]=="holdout"};need(not train&hold,"R12_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};references={};batches={};lineage={}
    for a in p.AGENTS:
        orig=h["agents"][a]["working"];orig_model,_,_=pop.unpack(pop.ROOT,orig,OUT/(a+"-original"))
        references[a]=r.evaluate(orig_model,datasets,anchor)
        last=next((x for x in reversed(prev) if x["agents"][a]["research_continuation_eligible"]),None)
        if last:
            old=last["agents"][a];arc=old["archive"];folder=dest/str(last["generation"]);tensor=old["tensor"];parent=old["parent_tensor"];plan=last["plan"]
        else:
            old=r3["agents"][a]["arms"]["ADAPTIVE"];arc=old["archive"];folder=root;tensor=old["tensor"];parent=orig["tensor_sha256"];plan=r3["plan"]
            need(att["agents"][a]["tensor"]==tensor and att["agents"][a]["archive"]==arc["sha256"],"R12_ATTEST_ARCHIVE")
        work=OUT/(a+"-parent");model,m,s,offset=restore(folder,arc,a,tensor,work,parent,plan)
        # On a rejected preceding trial, retry the same inherited stream at a
        # smaller predeclared dose rather than repeat identical failed updates.
        lr=LR/2 if prev and not prev[-1]["agents"][a]["research_continuation_eligible"] else LR
        parents[a]=(model,m,s,offset,work,tensor);lineage[a]={"parent_tensor":tensor,"archive":arc["sha256"],"optimizer_steps":offset,"source_generation":last["generation"] if last else 0,"learning_rate":lr}
        g=torch.Generator();g.set_state(s["batch_rng"])
        batches[a]=[n.batch_from(datasets[a][0][0],12,model.config.context_length,g) for _ in range(STEPS)]
    # Logical transition identity excludes delivery/run IDs: one G1->G2 operation
    # is credited once even when its receipt is consumed by multiple organs.
    operations={a:digest({"schema":"janus.learning.transition.v1","agent":a,"parent_archive":lineage[a]["archive"],"parent_tensor":lineage[a]["parent_tensor"],"optimizer_start":lineage[a]["optimizer_steps"],"steps":STEPS,"lr":lineage[a]["learning_rate"],"corpus":datasets[a][1]["stream_sha256"],"batches":[pop.c.batch_digest(*xy) for xy in batches[a]]}) for a in p.AGENTS}
    need(len(set(operations.values()))==len(p.AGENTS),"R12_OPERATION_COLLISION")
    prior_ops={v.get("learning_transition_id") for x in prev for v in x["agents"].values()}
    need(not set(operations.values())&prior_ops,"R12_TRANSITION_REPLAY")
    plan=seal({"learning_transition_ids":operations,"schema":"janus.organic.candidate.r12.plan.v1","law":oc.law(),"run":os.environ["GITHUB_RUN_ID"],"source":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"r3":r3["sha256"],"attestation":att["sha256"],"population":h["sha256"],"generation":gen,"previous":prev[-1]["sha256"] if prev else None,"lineage":lineage,"corpora":{a:datasets[a][1] for a in p.AGENTS},"batches":{a:[pop.c.batch_digest(*xy) for xy in v] for a,v in batches.items()},"steps":STEPS,"lr":LR,"retry_lr":LR/2,"authority":False})
    pop.write(OUT/"plan.json",plan);rows={}
    for a in p.AGENTS:
        parent,m,s,offset,work,tensor=parents[a];before=r.evaluate(parent,datasets,anchor)
        child=copy.deepcopy(parent).train();g=torch.Generator()
        opt=torch.optim.AdamW(child.parameters(),lr=s["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
        runtime=m["identity"]["runtime"];now=pop.c.fingerprint()
        need(all(runtime[k]==now[k] for k in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")),"R12_RUNTIME_COMPATIBILITY")
        restored_trace=pop.c.restore(work,m["identity"],m["sha256"],child,opt,g)
        need(restored_trace==s["trace"] and random.getstate()==s["python_rng"] and torch.equal(torch.get_rng_state(),s["torch_rng"]) and torch.equal(g.get_state(),s["batch_rng"]),"R12_EXACT_RNG_RESTORE")
        # native_continuity.save serializes dict(model.state_dict()); PyTorch returns OrderedDict.
        # Compare the same canonical container, without weakening tensor checks.
        need(exact_state(opt.state_dict(),s["optimizer"]),"R12_EXACT_ADAMW")
        need(exact_state(dict(child.state_dict()),s["model"]),"R12_EXACT_WEIGHTS")
        need(all(v["step"].item()==offset for v in opt.state.values()),"R12_MOMENTS")
        lr=lineage[a]["learning_rate"];opt.param_groups[0]["lr"]=lr;trace=[]
        for i,expected in enumerate(batches[a],1):
            x,y=n.batch_from(datasets[a][0][0],12,child.config.context_length,g)
            need(pop.c.batch_digest(x,y)==pop.c.batch_digest(*expected),"R12_RNG_BATCH_REPLAY")
            logits,loss=child(x,y);v=n.maat_guarded_step(child,opt,logits,loss,i)
            trace.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":v.hex()})
        # Preserve exact post-training RNG rather than evaluation-side effects.
        py_rng=random.getstate();torch_rng=torch.get_rng_state().clone();batch_rng=g.get_state().clone()
        child.eval();after=r.evaluate(child,datasets,anchor);new=r.tensors(child)
        random.setstate(py_rng);torch.set_rng_state(torch_rng);g.set_state(batch_rng)
        need(new!=tensor and all(x["step"].item()==offset+STEPS for x in opt.state.values()),"R12_UPDATES")
        local=all(after[k]<=before[k]*1.0005 and after[k]<=references[a][k]*1.0005 for k in before)
        improved=after[a]<before[a]*.9995
        eligible=local and improved
        ident={"agent":a,"parent":tensor,"plan":plan["sha256"],"steps":STEPS,"batch_size":12,"lr":lr,"rng_origin":"RESTORED_ARCHIVE_NO_RESEED","config":child.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offset,"research_generation":gen}
        w=OUT/(a+"-child");cr=pop.c.save(w,ident,child,opt,g,trace)
        arc=OUT/(a+".json.gz");arc.write_bytes(gzip.compress((w/"latest.json").read_bytes(),compresslevel=6,mtime=0));need(arc.stat().st_size<=8*1024*1024,"R12_BUDGET")
        entry={"name":arc.name,"sha256":pop.c.filehash(arc),"manifest":cr["manifest_sha256"]}
        _,_,restored,newsteps=restore(OUT,entry,a,new,OUT/(a+"-cold"),tensor,plan["sha256"])
        need(newsteps==offset+STEPS and restored["trace"]==trace and restored["python_rng"]==py_rng and torch.equal(restored["torch_rng"],torch_rng) and torch.equal(restored["batch_rng"],batch_rng),"R12_READBACK")
        need(exact_state(restored["optimizer"],opt.state_dict()),"R12_EXACT_POSTTRAIN_ADAMW")
        need(exact_state(restored["model"],dict(child.state_dict())),"R12_EXACT_POSTTRAIN_WEIGHTS")
        rows[a]={"learning_transition_id":operations[a],"exact_adamw_restore":True,"exact_weight_restore":True,"exact_posttrain_state_readback":True,"parent_tensor":tensor,"tensor":new,"before":before,"after":after,"original_reference":references[a],"retention_screen":local,"own_improvement":improved,"research_continuation_eligible":eligible,"exact_rng_restore":True,"rng_batch_replay":STEPS,"archive":entry,"inherited_steps":offset,"optimizer_steps":newsteps,"gradient_updates":len(trace),"trace":trace}
    need(len({v["tensor"] for v in rows.values()})==len(p.AGENTS),"R12_CHILD_INDIVIDUALITY")
    need(pop.head()["sha256"]==h["sha256"],"R12_POPULATION_MUTATION")
    result=seal({"schema":"janus.organic.candidate.r12.result.v1","run":plan["run"],"generation":gen,"population":h["sha256"],"r3":r3["sha256"],"previous":plan["previous"],"plan":plan["sha256"],"agents":rows,"gradient_updates":sum(v["gradient_updates"] for v in rows.values()),"authority":False,"production_promotion":False,"gs_delta":0,"scope":"research continuation only; local nonregression not independent skill attestation"})
    target.mkdir(parents=True);pop.write(target/"plan.json",plan)
    for a in p.AGENTS:(target/rows[a]["archive"]["name"]).write_bytes((OUT/rows[a]["archive"]["name"]).read_bytes())
    pop.write(target/"result.json",result);print("ORGANIC_R12",result["sha256"],json.dumps({a:{"steps":v["optimizer_steps"],"eligible":v["research_continuation_eligible"]} for a,v in rows.items()}),flush=True)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main":
            h=pop.head()
            if h:
                f=Path("demiurge/conductor/state/AGAPE_ADAPTIVE_R3")/h["sha256"]/"result.json"
                if f.exists():
                    rr=pop.check(pop.read(f))
                    dest=ROOT/h["sha256"]/rr["sha256"]/"attempts"/(os.environ["GITHUB_RUN_ID"]+".json")
                    if not dest.exists():
                        pop.write(dest,seal({"schema":"janus.organic.r12.failure.v1","run":os.environ["GITHUB_RUN_ID"],"parent":h["sha256"],"r3":rr["sha256"],"status":"FAILED_NO_TRAINING_ATTESTATION","error":type(exc).__name__,"detail":str(exc)[:200],"gradient_updates":None,"authority":False,"gs_delta":0}))
        raise

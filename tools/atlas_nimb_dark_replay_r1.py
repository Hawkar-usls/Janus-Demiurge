"""Native inherited research pilot: matched CE replay vs CE + frozen-own logits.
No change to active weights or the frozen live exam.
"""
import copy,gzip,json,os,random,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal,verified,digest
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r,conductor_candidate_continuity_r12 as custody
R1=Path("demiurge/conductor/state/CHAMPION_LEAGUE_BIDIRECTIONAL_R1/f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9")
R2=Path("demiurge/conductor/state/CHAMPION_LEAGUE_ASYNC_R2/770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708")
DEST=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_DER_R1")
PROTOCOL=Path("protocol/ATLAS_KENSHI_NIMB_R1.json")
AGENTS=("SCOUT_GENESIS_17","SCOUT_HRAIN_02")
STEPS=8
LR=7.5e-6
ALPHA=.1
def need(v,msg):
    if not v:raise ValueError(msg)
def checked(path):
    q=json.loads(path.read_bytes());need(verified(q) and q["authority"] is False,"SEAL");return q
def write(path,record):
    with path.open("x",encoding="utf8") as f:json.dump(seal(record),f,sort_keys=True,allow_nan=False)
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    spec=json.loads(PROTOCOL.read_bytes());a=checked(R1/"result.json");old=checked(R1/"plan.json");b=checked(R2/"result.json");plan=checked(R2/"plan.json")
    need(a["sha256"]==spec["source_r1"] and old["sha256"]==a["plan"] and b["sha256"]==spec["source_r2"] and b["source"]==a["sha256"]
         and plan["sha256"]==b["plan"]==spec["source_r2_plan"] and b["exact_serial_parallel"] is True,"LINEAGE")
    pop.c.configure()
    work=Path("runtime/atlas-der-r1");work.mkdir(parents=True,exist_ok=False);p.OUT=work
    dest=DEST/os.environ["GITHUB_RUN_ID"];dest.mkdir(parents=True,exist_ok=False)
    ds={x:p.build(x) for x in AGENTS};need(all(ds[x][1]==old["corpora"][x] for x in AGENTS),"CORPUS")
    tr={v["clean_sha256"] for _,m in ds.values() for v in m["records"] if v["split"]=="train"}
    he={v["clean_sha256"] for _,m in ds.values() for v in m["records"] if v["split"]=="holdout"}
    need(not tr&he,"TRAIN_HOLD_OVERLAP")
    anchor=n.tokens(n.DEFAULT_ANCHOR);canonical=pop.c.filehash(p.PARENT);prepared={};memory={}
    for agent in AGENTS:
        worker=b["modes"]["parallel"]["workers"][agent];need(verified(worker) and worker["agent"]==agent,"WORKER")
        v=worker["rows"]["SELECTIVE_DONOR"];arc={**v["archive"],"name":agent+"-selective.json.gz"}
        folder=work/(agent+"-parent")
        model,m,s,offset=custody.restore(R2,arc,agent,v["tensor"],folder,plan["parents"][agent],plan["sha256"])
        need(offset==v["optimizer_steps"] and v["retention"] is True and s["trace"]==v["trace"],"PARENT")
        base=r.evaluate(model,ds,anchor)
        need(all(abs(base[k]-v["after"][k])<1e-6 for k in base),"PARENT_REPLAY")
        peer=next(x for x in AGENTS if x!=agent);gen=torch.Generator();gen.set_state(s["batch_rng"])
        ctx=model.config.context_length
        bank=[];new=[]
        with torch.no_grad():
            for i in range(4):
                x,y=n.batch_from(ds[agent][0][0],4,ctx,gen);z=model(x)[0].detach().cpu().contiguous()
                need(torch.isfinite(z).all().item(),"LOGIT_FINITE")
                bank.append({"x":x,"y":y,"logits":z})
            for i in range(STEPS):
                new.append(n.batch_from(ds[peer][0][0],4,ctx,gen))
        mem=dest/(agent+"-logits.pt");torch.save(bank,mem)
        need(mem.stat().st_size<=8*1024*1024,"MEMORY_BUDGET")
        readback=torch.load(mem,map_location="cpu",weights_only=True)
        need(all(torch.equal(x[k],y[k]) for x,y in zip(bank,readback) for k in x) and len(readback)==4,"LOGIT_READBACK")
        memory[agent]={"sha256":pop.c.filehash(mem),"bytes":mem.stat().st_size,"parent":v["tensor"],"optimizer_steps":offset,
          "old_batches":[pop.c.batch_digest(x["x"],x["y"]) for x in bank],"new_batches":[pop.c.batch_digest(*x) for x in new]}
        prepared[agent]=(model,m,s,offset,folder,base,readback,new,gen.get_state().clone(),peer)
    write(dest/"plan.json",{"schema":"janus.nimb.dark_replay.plan.r1","source":b["sha256"],"memory":memory,
         "steps":STEPS,"alpha":ALPHA,"lr":LR,"arms":["REPLAY","REPLAY_LOGITS"],"authority":False})
    fixed=checked(dest/"plan.json");results={}
    for agent in AGENTS:
        model,m,s,offset,folder,base,bank,new,rng,peer=prepared[agent];results[agent]={}
        for arm in ("REPLAY","REPLAY_LOGITS"):
            child=copy.deepcopy(model).train();opt=torch.optim.AdamW(child.parameters(),lr=s["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            gen=torch.Generator();trace0=pop.c.restore(folder,m["identity"],m["sha256"],child,opt,gen)
            need(trace0==s["trace"] and custody.exact_state(dict(child.state_dict()),s["model"]) and custody.exact_state(opt.state_dict(),s["optimizer"]),"EXACT_RESTORE")
            gen.set_state(rng);opt.param_groups[0]["lr"]=LR
            trace=[];logit_mse=[];start=time.process_time_ns()
            for i,(nx,ny) in enumerate(new,1):
                q=bank[(i-1)%len(bank)];x=torch.cat((q["x"],nx));y=torch.cat((q["y"],ny))
                logits,ce=child(x,y);mse=F.mse_loss(logits[:q["x"].shape[0]],q["logits"])
                loss=ce+(ALPHA*mse if arm=="REPLAY_LOGITS" else 0.)
                value=n.maat_guarded_step(child,opt,logits,loss,i)
                trace.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":value.hex()})
                logit_mse.append(float(mse.detach()))
            cpu=time.process_time_ns()-start
            py=random.getstate();trng=torch.get_rng_state().clone();brng=gen.get_state().clone()
            after=r.evaluate(child.eval(),ds,anchor);tensor=r.tensors(child)
            random.setstate(py);torch.set_rng_state(trng);gen.set_state(brng)
            need(tensor!=memory[agent]["parent"] and all(z["step"].item()==offset+STEPS for z in opt.state.values()),"ACTUAL_UPDATES")
            ident={"agent":agent,"parent":memory[agent]["parent"],"plan":fixed["sha256"],"steps":STEPS,
                "config":child.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offset,"method":"ATLAS_DER_R1",
                "operation":digest({"plan":fixed["sha256"],"agent":agent,"arm":arm})}
            folder2=work/(agent+"-"+arm);rc=pop.c.save(folder2,ident,child,opt,gen,trace);rest,_=pop.c.read(folder2,ident,rc["manifest_sha256"])
            need(custody.exact_state(rest["model"],dict(child.state_dict())) and custody.exact_state(rest["optimizer"],opt.state_dict())
                 and rest["trace"]==trace and rest["python_rng"]==py and torch.equal(rest["torch_rng"],trng) and torch.equal(rest["batch_rng"],brng),"ARCHIVE_READBACK")
            archive=dest/(agent+"-"+arm+".json.gz")
            packed=gzip.compress((folder2/"latest.json").read_bytes(),compresslevel=6,mtime=0);need(len(packed)<=8*1024*1024,"ARCHIVE_BOUND")
            archive.write_bytes(packed);need(gzip.decompress(archive.read_bytes())==(folder2/"latest.json").read_bytes(),"ARCHIVE_BYTES")
            results[agent][arm]={"before":base,"after":after,"own_forgetting_nll":after[agent]-base[agent],
                 "peer_nll_change":after[peer]-base[peer],"anchor_nll_change":after["anchor"]-base["anchor"],"updates":STEPS,
                 "optimizer_steps":offset+STEPS,"cpu_ns":cpu,"tensor":tensor,"archive":{"name":archive.name,"sha256":pop.c.filehash(archive),"manifest":rc["manifest_sha256"]},"trace":trace,"logit_mse_by_step":logit_mse}
    need(pop.c.filehash(p.PARENT)==canonical,"CANONICAL_MUTATION")
    comparison={a:{"own_retention_gain":v["REPLAY"]["own_forgetting_nll"]-v["REPLAY_LOGITS"]["own_forgetting_nll"],
                    "peer_gain":v["REPLAY"]["peer_nll_change"]-v["REPLAY_LOGITS"]["peer_nll_change"],
                    "anchor_gain":v["REPLAY"]["anchor_nll_change"]-v["REPLAY_LOGITS"]["anchor_nll_change"]} for a,v in results.items()}
    write(dest/"result.json",{"schema":"janus.nimb.dark_replay.result.r1","run":os.environ["GITHUB_RUN_ID"],"plan":fixed["sha256"],
          "source":b["sha256"],"memory":memory,"results":results,"comparison":comparison,"gradient_updates_new":len(AGENTS)*2*STEPS,
          "status":"MATCHED_RESEARCH_TRAINING_COMPLETE__INDEPENDENT_EXAM_HOLD","authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
    print("ATLAS_DER",json.dumps(comparison,sort_keys=True),flush=True)
if __name__=="__main__":main()

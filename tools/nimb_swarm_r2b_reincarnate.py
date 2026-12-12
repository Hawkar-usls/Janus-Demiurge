"""R2B: two real R7 lineages, cold SWARM recovery and four guarded steps each."""
import gzip,json,os,random,sys
from pathlib import Path
import torch
from tools import nimb_swarm_r2b_agents as swarm,demiurge_population_r7 as r7,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as codec,temporal_address as t
ROOT=Path("janus_model/state/nimb_swarm/r2b-agents")
SOURCE=Path(swarm.BASE)
def need(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_bytes())
def bind(v):
    tree,raw=codec.pack(v);return codec.digest(codec.canonical(tree)+raw)
def main(recovered):
    need(os.environ.get("GITHUB_REPOSITORY")==swarm.SOURCE and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R2B_SCOPE")
    c.configure()
    source=r7.check(read(SOURCE/"result.json"));plan=r7.check(read(SOURCE/"plan.json"))
    need(source["sha256"]==swarm.LINEAGE and source["plan_sha256"]==plan["sha256"] and source["cycle"]==3,"R2B_SOURCE")
    obs=read(recovered/"readback.json")
    need(obs["lineage"]==swarm.LINEAGE and obs["peers"]==[swarm.PEERS[0],swarm.PEERS[2]] and obs["source_payload_used"] is False and {z["agent"]:z["archive_sha256"] for z in obs["agents"]}==swarm.ARCHIVES,"R2B_SWARM_READBACK")
    p.OUT=Path(os.environ["RUNNER_TEMP"])/"r2b-corpora";p.OUT.mkdir()
    datasets={a:p.build(a) for a in swarm.ARCHIVES}
    need(all(datasets[a][1]==plan["corpora"][a] for a in datasets),"R2B_EXACT_CORPORA")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    hold={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&hold,"R2B_CORPUS_FIREWALL")
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    out=ROOT/(os.environ["GITHUB_RUN_ID"]+"-1");need(not out.exists(),"R2B_IMMUTABLE")
    out.mkdir(parents=True)
    rows={}
    for a in swarm.ARCHIVES:
        peer=next(k for k in swarm.ARCHIVES if k!=a)
        entry=source["agents"][a]["working"];need(entry==source["agents"][a]["candidate"] and entry["archive_sha256"]==swarm.ARCHIVES[a] and source["agents"][a]["local_gate"] is True,"R2B_WORKING")
        raw=(recovered/(a+".continuity.json.gz")).read_bytes()
        need(swarm.sha(raw)==entry["archive_sha256"],"R2B_ARCHIVE")
        # Only recovered bytes are supplied to the original R7 codec.
        local=recovered/a/"archive";dest=local/entry["archive"];dest.parent.mkdir(parents=True);dest.write_bytes(raw)
        work=recovered/a/"decoded"
        model,m,state=r7.unpack(local,entry,work)
        ident=m["identity"];need(ident["agent"]==a and ident["plan"]==plan["sha256"] and m["step"]==12 and ident["optimizer_step_offset"]==24,"R2B_IDENTITY")
        now=c.fingerprint()
        need(all(ident["runtime"][k]==now[k] for k in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")),"R2B_RUNTIME")
        before=r.evaluate(model,datasets,anchor)
        opt=torch.optim.AdamW(model.parameters(),lr=ident["lr"],weight_decay=.01);g=torch.Generator()
        model.train();trace=c.restore(work,ident,entry["manifest_sha256"],model,opt,g)
        need(trace==state["trace"] and r.tensors(model)==entry["tensor_sha256"] and bind(opt.state_dict())==bind(state["optimizer"]),"R2B_RESTORE")
        need(torch.equal(torch.get_rng_state(),state["torch_rng"]) and torch.equal(g.get_state(),state["batch_rng"]) and random.getstate()==state["python_rng"],"R2B_RNG")
        old_opt=bind(opt.state_dict());old_trace=codec.digest(codec.canonical(trace));new=[]
        for i in range(4):
            x,y=n.batch_from(datasets[a][0][0],ident["batch_size"],model.config.context_length,g)
            logits,loss=model(x,y);v=n.maat_guarded_step(model,opt,logits,loss,37+i)
            new.append({"step":i+1,"batch_sha256":c.batch_digest(x,y),"loss_hex":v.hex()})
        need(all(v["step"].item()==40 for v in opt.state.values()) and old_opt!=bind(opt.state_dict()) and entry["tensor_sha256"]!=r.tensors(model),"R2B_UPDATE")
        target={**ident,"parent":entry["tensor_sha256"],"steps":4,"optimizer_step_offset":36,"runtime":now,"prior_manifest":entry["manifest_sha256"],"prior_trace":old_trace,"train":datasets[a][1]["stream_sha256"][0],"research_only":True}
        receipt=c.save(out/a,target,model,opt,g,new)
        cold,_=c.read(out/a,target,receipt["manifest_sha256"])
        need(bind(cold["model"])==bind(dict(model.state_dict())) and bind(cold["optimizer"])==bind(opt.state_dict()),"R2B_COLD")
        arc=out/(a+".continuity.json.gz");arc.write_bytes(gzip.compress((out/a/"latest.json").read_bytes(),compresslevel=6,mtime=0))
        after=r.evaluate(model.eval(),datasets,anchor)
        gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=before[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=before["anchor"])
        peer_ok=after[peer]<=before[peer]*1.0005
        rows[a]={"agent":a,"source_tensor":entry["tensor_sha256"],"candidate_tensor":r.tensors(model),"source_manifest":entry["manifest_sha256"],"source_optimizer_steps":36,"final_optimizer_steps":40,"optimizer_before":old_opt,"optimizer_after":bind(opt.state_dict()),"rng_restored":True,"gradient_updates":4,"train_sha256":target["train"],"before":before,"after":after,"maat":gate,"peer_nonregression":peer_ok,"local_gate":bool(gate["promote"] and peer_ok),"candidate_archive_sha256":c.filehash(arc),"final_receipt":receipt,"trace":new,"seed_score":None,"authority":False}
    need(len({v["source_tensor"] for v in rows.values()})==2 and len({v["candidate_tensor"] for v in rows.values()})==2 and len({v["optimizer_before"] for v in rows.values()})==2,"R2B_INDIVIDUALITY")
    result=t.seal({"schema":"janus.nimb.swarm.individual_reincarnation.r2b.v1","run":os.environ["GITHUB_RUN_ID"],"source":source["sha256"],"source_plan":plan["sha256"],"swarm":obs,"agents":rows,"gradient_updates":8,"distinct_tensor_lineages":True,"native_training_resume_verified":True,"individual_agent_seeding_verified":False,"production_promotion":False,"resident_admission":False,"independent_ego":False,"authority":False,"gs_delta":0})
    (out/"result.json").write_bytes(t.canonical(result)+b"\n")
    print("R2B_RESULT",t.canonical(result).decode(),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))

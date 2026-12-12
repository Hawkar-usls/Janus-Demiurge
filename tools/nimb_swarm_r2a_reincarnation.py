"""R2A: recover generation 66 from two repository seeders and continue real training.
This is a new four-step research segment, not a replay or promotion.
No original source payload access, no heldout gradients, no external AI.
"""
import json,os,random,sys
from pathlib import Path
import torch
from tools import nimb_swarm_r12_generation66 as swarm
from janus_model.extensions import native_continuity as c,native_portable as p
from janus_model import train_registry as n
from janus_model.model import JanusTinyTransformer,JanusModelConfig
ROOT=Path("janus_model/state/nimb_swarm/r2a-generation66")
TRAIN="c938ea20cd239f4be893dfb1649495f546f82c549f2a79dd6ec493d239102ce3"
SOURCE_MANIFEST="4e34304657bf9ac829adf6dfa352c6fa1346c804352ca90c53eda0f07dc6cc2c"
SOURCE_PAYLOAD="7ad31dd7f637da47cf6e2b01c2420467b0d3150ac94117303f82fc0ff91df913"
SOURCE_RECEIPT="f0dee26d0bfe1095a7872b7c1c672738a2e7923b0ff376854e702f020dbed12c"
PARENT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
def need(x,msg):
    if not x:raise ValueError(msg)
def read(path):return json.loads(Path(path).read_bytes())
def bind(v):
    tree,raw=p.pack(v)
    return p.digest(p.canonical(tree)+raw)
def main(recovered,download):
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R2A_SCOPE")
    c.configure()
    obs=read(recovered/"result.json")
    need(obs["source_pair"]==swarm.PAIR and obs["peers"]==[swarm.PEERS[0],swarm.PEERS[2]] and obs["source_payload_used"] is False and obs["fragment_reads"]==30,"R2A_PEERS")
    root=recovered/"restored/final"
    wrap=read(root/"latest.json");ident=wrap["manifest"]["identity"]
    receipt=read(root/"latest-receipt.json")
    need(p.verify(receipt) and receipt["sha256"]==SOURCE_RECEIPT and receipt["manifest_sha256"]==SOURCE_MANIFEST and receipt["payload_sha256"]==SOURCE_PAYLOAD,"R2A_RECEIPT")
    state,m=c.read(root,ident,SOURCE_MANIFEST)
    need(m["step"]==24 and ident["steps"]==24 and ident.get("optimizer_step_offset",0)==0 and len(state["trace"])==24,"R2A_SOURCE_STEP")
    training=read("janus_model/receipts/training-49035906207.json")
    need(training["status"]=="PROMOTED" and training["candidate_checkpoint_sha256"]==PARENT and training["continuity"]["receipt"]==receipt and training["config"]==ident["config"],"R2A_PROMOTION_LINEAGE")
    plan=read("janus_model/state/counterfactual-r311i/candidates/48990852779/1/hero-r2/plan.json")
    need(p.verify(plan) and plan["sha256"]=="ef2d492f0743d0841541f3f3a2ffbc8de5eb35eac3e15bdd5055bde835dadfab" and plan["cohorts"][0]["train_sha256"]==TRAIN,"R2A_TRAIN_PROVENANCE")
    paths=[x for x in download.rglob("train.txt") if x.parent.name=="A" and x.parent.parent.name=="acquisition" and c.filehash(x)==TRAIN]
    need(len(paths)==1,"R2A_REAL_TRAIN_PACK")
    stream=n.tokens(str(paths[0]))
    now=c.fingerprint()
    for k in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn"):
        need(ident["runtime"][k]==now[k],"R2A_RUNTIME_"+k)
    model=JanusTinyTransformer(JanusModelConfig.from_dict(ident["config"])).train()
    opt=torch.optim.AdamW(model.parameters(),lr=ident["lr"],weight_decay=.01)
    g=torch.Generator()
    trace=c.restore(root,ident,SOURCE_MANIFEST,model,opt,g)
    need(trace==state["trace"] and bind(dict(model.state_dict()))==bind(state["model"]) and bind(opt.state_dict())==bind(state["optimizer"]),"R2A_EXACT_RESTORE")
    need(torch.equal(torch.get_rng_state(),state["torch_rng"]) and torch.equal(g.get_state(),state["batch_rng"]) and random.getstate()==state["python_rng"],"R2A_RNG_RESTORE")
    weights_before=bind(dict(model.state_dict()));opt_before=bind(opt.state_dict())
    history=p.digest(p.canonical(trace))
    # New segment has its own train-pack identity; old trace stays linked and immutable.
    target={**ident,"parent":PARENT,"train":TRAIN,"holdout":None,"corpus":plan["sha256"],"steps":4,"optimizer_step_offset":24,"runtime":now,"implementation":{**ident["implementation"],"r2a":c.filehash(__file__)},"research_only":True,"prior_manifest":SOURCE_MANIFEST,"prior_trace":history}
    new=[]
    for index in range(4):
        x,y=n.batch_from(stream,ident["batch_size"],model.config.context_length,g)
        logits,loss=model(x,y)
        v=n.maat_guarded_step(model,opt,logits,loss,25+index)
        new.append({"step":index+1,"batch_sha256":c.batch_digest(x,y),"loss_hex":v.hex()})
    need(all(row["step"].item()==28 for row in opt.state.values()),"R2A_OPTIMIZER_28")
    need(weights_before!=bind(dict(model.state_dict())) and opt_before!=bind(opt.state_dict()),"R2A_WEIGHT_CHANGE")
    out=ROOT/(os.environ["GITHUB_RUN_ID"]+"-1")
    need(not out.exists(),"R2A_IMMUTABLE")
    final=c.save(out,target,model,opt,g,new)
    restored,rm=c.read(out,target,final["manifest_sha256"])
    need(bind(restored["model"])==bind(dict(model.state_dict())) and bind(restored["optimizer"])==bind(opt.state_dict()) and restored["trace"]==new,"R2A_FINAL_READBACK")
    result=p.seal({"schema":"janus.nimb.swarm.reincarnation.r2a.v1","run":os.environ["GITHUB_RUN_ID"],"source_run":"49035906207","source_pair":swarm.PAIR,"source_manifest":SOURCE_MANIFEST,"source_payload":SOURCE_PAYLOAD,"source_training_trace":history,"peer_readback":obs,"parent_checkpoint_sha256":PARENT,"source_optimizer_step":24,"final_optimizer_step":28,"gradient_updates":4,"train_sha256":TRAIN,"train_provenance":plan["sha256"],"weights_before":weights_before,"weights_after":bind(dict(model.state_dict())),"optimizer_before":opt_before,"optimizer_after":bind(opt.state_dict()),"rng_restored":True,"new_trace":new,"final_receipt":final,"native_training_resume_verified":True,"research_only":True,"production_promotion":False,"independent_capability_gain":None,"agent_individuality_verified":False,"authority":False,"gs_delta":0})
    c.atomic(out/"result.json",p.canonical(result)+b"\n")
    print("R2A_SWARM_CONTINUATION="+p.canonical(result).decode(),flush=True)
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

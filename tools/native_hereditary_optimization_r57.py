"""R5.7: bounded matched optimization on the existing native Transformer and MAAT.
No production weights or method admission are changed. One 24-update research grant.
"""
import argparse,json,os,subprocess,tempfile,time
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p

ROOT=Path("janus_model/state/counterfactual-r311i/candidates/48990852779/1")
REC=ROOT/"r56-recovered"
DEST=ROOT/"r57-matched"
OUT=Path("runtime/r57")
CORPUS=Path("runtime/r57-corpus")
PARENT="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
CANDIDATE="0c0d94c192687625223f53ada6999a09dac2063860639ef2a6ecb1982d3ce4b7"
PAYLOAD="8b6b0fb6409236d8e25b06216cda8e2c0d235c36b91d8826bbe1d8708eb2db07"
REG="b2ad1348090cbab013dba63b7bae9692034b3d9c"
SEED=20261212
STEPS=8
LR=.000015
ARMS={"RESET":(0.,0.),"CONTINUOUS":(1.,1.),"ADAPTIVE":(.5,.5)}
def need(ok,why):
    if not ok:raise ValueError(why)
def read(path):return json.loads(Path(path).read_bytes())
def write(path,obj):c.atomic(path,p.canonical(obj)+b"\n")
def git(*args,env=None,input=None):
    return subprocess.check_output(["git",*args],env=env,input=input,timeout=180)
def publish(files,*,reserve=False):
    """Immutable compare-and-swap archive, never writes active state or checkpoint."""
    data={str(path):Path(path).read_bytes() for path in files}
    need(all(k.startswith(str(DEST)+"/") and 0<len(v)<=c.MAX_FILE for k,v in data.items()),"R57_WRITE_SCOPE")
    with tempfile.TemporaryDirectory(prefix="r57-index-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index";env=dict(os.environ,GIT_INDEX_FILE=str(idx))
        for _ in range(3):
            git("fetch","origin","main");base=git("rev-parse","origin/main").decode().strip()
            if reserve:
                need(not git("ls-tree",base,"--",str(DEST/"plan.json")),"R57_ALREADY_RESERVED")
                brain=json.loads(git("show",base+":janus_model/state/JANUS_MODEL_STATE.json"))
                need(brain["checkpoint_sha256"]==PARENT,"R57_ACTIVE_PARENT_CHANGED")
            else:
                need(git("show",base+":"+str(DEST/"plan.json"))==(DEST/"plan.json").read_bytes(),"R57_REMOTE_PLAN")
            if idx.exists():idx.unlink()
            git("read-tree",base,env=env)
            for path,raw in data.items():
                need(not git("ls-tree",base,"--",path),"R57_IMMUTABLE_CONFLICT")
                blob=git("hash-object","-w","--stdin",input=raw).decode().strip()
                git("update-index","--add","--cacheinfo","100644,"+blob+","+path,env=env)
            tree=git("write-tree",env=env).decode().strip()
            commit=git("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m","R5.7 matched optimization "+("reservation" if reserve else "observations"),env=env).decode().strip()
            need(sorted(git("diff-tree","--no-commit-id","--name-only","-r",base,commit).decode().splitlines())==sorted(data),"R57_GIT_SCOPE")
            if subprocess.run(["git","push","origin",commit+":refs/heads/main"],timeout=120).returncode==0:
                git("fetch","origin","main")
                need(all(git("show","origin/main:"+path)==raw for path,raw in data.items()),"R57_READBACK")
                return
        raise ValueError("R57_PUSH_HOLD")
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R57_SCOPE")
    c.configure()
    replay,cold=read(REC/"replay.json"),read(REC/"cold.json")
    original=read(ROOT.parent.parent.parent/"observations/48990852779/1/audit-training-receipt.json")
    # ROOT.parent.parent is the candidates directory's parent (counterfactual-r311i).
    need(p.verify(replay) and p.verify(cold) and cold["replay_sha256"]==replay["sha256"] and replay["exact_payload"] and replay["exact_trace"] and cold["rng_restored"] and cold["optimizer_states"]==28 and cold["source_candidate"]==CANDIDATE and cold["payload_sha256"]==PAYLOAD==original["continuity"]["receipt"]["payload_sha256"],"R57_CUSTODY")
    source=OUT/"source"
    source.mkdir(parents=True,exist_ok=False)
    c.atomic(source/"latest.json",(REC/"continuity.bin").read_bytes())
    wrapper=read(source/"latest.json"); ident=wrapper["manifest"]["identity"]; seal=wrapper["manifest"]["sha256"]
    state,manifest=c.read(source,ident,seal)
    need(manifest["payload_sha256"]==PAYLOAD and manifest["step"]==24 and ident["parent"]==PARENT and ident["implementation"]["model.py"]==c.filehash("janus_model/model.py"),"R57_SOURCE_BIND")
    parent=ROOT/"candidate.pt"
    need(c.filehash(parent)==CANDIDATE and c.filehash("janus_model/checkpoints/promoted.pt")==PARENT,"R57_PARENT_BYTES")
    args=argparse.Namespace(train=CORPUS/"train.txt",holdout=CORPUS/"holdout.txt",corpus_manifest=CORPUS/"corpus_manifest.json",anchor=n.DEFAULT_ANCHOR,steps=STEPS,batch_size=12,lr=LR)
    corpus=read(args.corpus_manifest); oldeval=read(ROOT/"evaluation-inputs/receipt.json")
    need(corpus["source_commit"]==REG and corpus["anchor_is_training_source"] is False and corpus["evaluation_contract_sha256"]==n.contract_identity()["contract_sha256"] and p.verify(oldeval),"R57_CORPUS")
    retained=ROOT/"evaluation-inputs/adaptive.bin"
    need(c.filehash(retained)==oldeval["inputs"]["adaptive"]["sha256"] and c.filehash(args.anchor)==oldeval["inputs"]["anchor"]["sha256"],"R57_EVAL_PINS")
    need(c.filehash(args.train)!=ident["train"],"R57_NO_NEW_CORPUS_BYTES")
    os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"]=git("rev-parse","HEAD").decode().strip()
    plan=p.seal({"schema":"janus.hereditary.matched.plan.r57.v1","run":os.environ["GITHUB_RUN_ID"],"source":os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"],"candidate":CANDIDATE,"production_parent":PARENT,"source_payload":PAYLOAD,"source_manifest":seal,"registry":REG,"train_sha256":c.filehash(args.train),"holdout_sha256":c.filehash(args.holdout),"manifest_sha256":c.filehash(args.corpus_manifest),"anchor_sha256":c.filehash(args.anchor),"retention_sha256":c.filehash(retained),"seed":SEED,"batch_size":12,"steps_per_arm":STEPS,"maximum_updates":STEPS*len(ARMS),"lr":LR,"arms":{k:list(v) for k,v in ARMS.items()},"scope":"isolated descendant of historical candidate, not production generation 66; one new corpus; no independent EGO or unseen-task claim","authority":False,"production_promotion":False})
    write(DEST/"plan.json",plan);publish([DEST/"plan.json"],reserve=True)
    train,hold,anchor,ret=n.tokens(args.train),n.tokens(args.holdout),n.tokens(args.anchor),n.tokens(retained)
    contract=n.contract_identity()
    def evaluate(model):
        return {k:n.eval_loss(model,stream,24,8,seed) for k,stream,seed in (("adaptive",hold,contract["adaptive"]["seed"]),("anchor",anchor,contract["anchor"]["seed"]),("retention",ret,contract["adaptive"]["seed"]))}
    base,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
    baseline=evaluate(base)
    rows=[];files=[];matched_batches=None
    for name,(alpha,beta) in ARMS.items():
        model,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
        opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
        g=torch.Generator()
        offset=0 if name=="RESET" else c.inherit_optimizer(source,ident,seal,model,opt,g,alpha=alpha,beta=beta)
        need(offset==(0 if name=="RESET" else 24),"R57_OFFSET")
        n.seed_everything(SEED);g.manual_seed(SEED+1);model.train()
        d=OUT/name;os.environ["JANUS_NEURAL_ACTIVITY_DIR"]=str((d/"spans").resolve())
        identity=c.identity(args,CANDIDATE,SEED,model.config.to_dict())
        identity.update(optimizer_step_offset=offset,heredity_arm=name,heredity_plan_sha256=plan["sha256"],source_payload_sha256=PAYLOAD)
        identity_sha=p.digest(p.canonical(identity))
        trace=[];missing=0;start=time.monotonic_ns()
        for step in range(1,STEPS+1):
            x,y=n.batch_from(train,args.batch_size,model.config.context_length,g)
            with n.observe_neural_activity("TRAIN_STEP",identity_sha,step):
                logits,loss=model(x,y)
                value=n.maat_guarded_step(model,opt,logits,loss,step,training_identity=identity_sha)
            missing+=sum(q.requires_grad and q.grad is None for q in model.parameters())
            trace.append({"step":step,"batch_sha256":c.batch_digest(x,y),"loss_hex":value.hex()})
        wall=time.monotonic_ns()-start
        need(missing==0 and all(v["step"].item()==offset+STEPS for v in opt.state.values()),"R57_GRADIENT_OR_COUNTER")
        batches=[x["batch_sha256"] for x in trace]
        if matched_batches is None:matched_batches=batches
        need(matched_batches==batches,"R57_BATCH_MATCH")
        receipt=c.save(d/"continuity",identity,model,opt,g,trace)
        # Read back and check every restored tensor, counter and RNG before evaluation.
        check,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
        checkopt=torch.optim.AdamW(check.parameters(),lr=LR,weight_decay=.01);checkg=torch.Generator()
        need(c.restore(d/"continuity",identity,receipt["manifest_sha256"],check,checkopt,checkg)==trace,"R57_RESTORE_TRACE")
        need(all(torch.equal(v,check.state_dict()[k]) for k,v in model.state_dict().items()) and p.digest(p.pack(opt.state_dict())[1])==p.digest(p.pack(checkopt.state_dict())[1]),"R57_RESTORE_STATE")
        losses=evaluate(model)
        gate=n.promotion_gate(candidate_loss=losses["adaptive"],incumbent_loss=baseline["adaptive"],candidate_anchor_loss=losses["anchor"],incumbent_anchor_loss=baseline["anchor"])
        row=p.seal({"schema":"janus.hereditary.matched.arm.r57.v1","arm":name,"plan_sha256":plan["sha256"],"gradient_updates":STEPS,"parameters":n.parameter_count(model),"missing_gradients":missing,"optimizer_start_step":offset,"optimizer_end_step":offset+STEPS,"batch_trace_sha256":p.digest(p.canonical(batches)),"baseline":baseline,"losses":losses,"gate":gate,"retention_nonregression":losses["retention"]<=baseline["retention"]*(1+n.VERIFIED_NONREGRESSION_NOISE_FRACTION),"train_wall_ns":wall,"continuity":receipt,"authority":False,"production_promotion":False})
        write(DEST/(name+".json"),row)
        payload=DEST/(name+".bin");c.atomic(payload,(d/"continuity/latest.json").read_bytes())
        files.extend([DEST/(name+".json"),payload]);rows.append(row)
        print("R57_ARM="+p.canonical(row).decode(),flush=True)
    result=p.seal({"schema":"janus.hereditary.matched.result.r57.v1","plan_sha256":plan["sha256"],"run":plan["run"],"gradient_updates":sum(v["gradient_updates"] for v in rows),"arms":rows,"matched_batches":True,"adaptive_holdout_changed":plan["holdout_sha256"]!=plan["retention_sha256"],"independent_ego_attestation":None,"method_admission":False,"production_promotion":False,"authority":False,"gs_delta":0})
    write(DEST/"result.json",result);publish(files+[DEST/"result.json"])
    print("R57_MATCHED_MAIN_READBACK="+p.canonical(result).decode(),flush=True)
if __name__=="__main__":main()

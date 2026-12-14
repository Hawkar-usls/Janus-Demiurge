"""R5.8: bounded matched optimization on the existing native Transformer and MAAT.
No production weights or method admission are changed. A single bounded multi-seed grant; separate old and additional holdouts.
"""
import argparse,json,os,subprocess,tempfile,time
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p

ROOT=Path("janus_model/state/counterfactual-r311i/candidates/48990852779/1")
REC=ROOT/"r56-recovered"
DEST=ROOT/"r58-matched"
OUT=Path("runtime/r58")
CORPUS=Path("runtime/r58-corpus")
PARENT="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
CANDIDATE="0c0d94c192687625223f53ada6999a09dac2063860639ef2a6ecb1982d3ce4b7"
PAYLOAD="8b6b0fb6409236d8e25b06216cda8e2c0d235c36b91d8826bbe1d8708eb2db07"
REG="b2ad1348090cbab013dba63b7bae9692034b3d9c"
SEEDS=(20261213,20261214)
STEPS=16
LR=.000015
ARMS={"RESET":(0.,0.,LR),"CONTINUOUS":(1.,1.,LR),"ADAPTIVE":(.5,.5,LR),"FIRST_HALF":(.5,1.,LR),"SECOND_HALF":(1.,.5,LR),"RESET_LOW_LR":(0.,0.,LR/2),"ADAPTIVE_LOW_LR":(.5,.5,LR/2)}
def need(ok,why):
    if not ok:raise ValueError(why)
def read(path):return json.loads(Path(path).read_bytes())
def write(path,obj):c.atomic(path,p.canonical(obj)+b"\n")
def git(*args,env=None,input=None):
    return subprocess.check_output(["git",*args],env=env,input=input,timeout=180)
def publish(files,*,reserve=False,atlas_active_parent=None):
    """Immutable compare-and-swap archive, never writes active state or checkpoint."""
    if atlas_active_parent is not None:
        import re
        need(DEST==ROOT/"atlas-r9-gradient" and
             isinstance(atlas_active_parent,str) and
             re.fullmatch(r"[0-9a-f]{64}",atlas_active_parent),"ATLAS_ARCHIVE_SCOPE")
    data={str(path):Path(path).read_bytes() for path in files}
    need(all(k.startswith(str(DEST)+"/") and 0<len(v)<=c.MAX_FILE for k,v in data.items()),"R58_WRITE_SCOPE")
    with tempfile.TemporaryDirectory(prefix="r58-index-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index";env=dict(os.environ,GIT_INDEX_FILE=str(idx))
        for _ in range(3):
            git("fetch","origin","main");base=git("rev-parse","origin/main").decode().strip()
            if atlas_active_parent is not None:
                # Historical experiment is isolated from the current champion.
                # Check both live state and actual bytes at every CAS attempt.
                import hashlib
                brain=json.loads(git("show",base+":janus_model/state/JANUS_MODEL_STATE.json"))
                need(brain["checkpoint_sha256"]==atlas_active_parent and
                     hashlib.sha256(git("show",base+":janus_model/checkpoints/promoted.pt")).hexdigest()==atlas_active_parent,
                     "ATLAS_ACTIVE_PARENT_CHANGED")
            if reserve:
                need(not git("ls-tree",base,"--",str(DEST/"plan.json")),"R58_ALREADY_RESERVED")
                brain=json.loads(git("show",base+":janus_model/state/JANUS_MODEL_STATE.json"))
                need(brain["checkpoint_sha256"]==(PARENT if atlas_active_parent is None else atlas_active_parent),"R58_ACTIVE_PARENT_CHANGED")
            else:
                need(git("show",base+":"+str(DEST/"plan.json"))==(DEST/"plan.json").read_bytes(),"R58_REMOTE_PLAN")
            if idx.exists():idx.unlink()
            git("read-tree",base,env=env)
            for path,raw in data.items():
                need(not git("ls-tree",base,"--",path),"R58_IMMUTABLE_CONFLICT")
                blob=git("hash-object","-w","--stdin",input=raw).decode().strip()
                git("update-index","--add","--cacheinfo","100644,"+blob+","+path,env=env)
            tree=git("write-tree",env=env).decode().strip()
            commit=git("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m","R5.8 matched optimization "+("reservation" if reserve else "observations"),env=env).decode().strip()
            need(sorted(git("diff-tree","--no-commit-id","--name-only","-r",base,commit).decode().splitlines())==sorted(data),"R58_GIT_SCOPE")
            if subprocess.run(["git","push","origin",commit+":refs/heads/main"],timeout=120).returncode==0:
                git("fetch","origin","main")
                need(all(git("show","origin/main:"+path)==raw for path,raw in data.items()),"R58_READBACK")
                return
        raise ValueError("R58_PUSH_HOLD")
import re
from janus_model import corpus as eye
REGISTRY=Path("runtime/r58-registry")
PREV=ROOT/"r57-matched"
def additional_holdout(train_path,retained,anchor):
    """EYE hash-heldout documents outside the historical capped evaluation pack.
    Distinct documents/bytes, not a guarantee of semantic novelty or lifetime nonexposure.
    """
    old=retained.read_bytes()
    previous=set(x.decode() for x in re.findall(rb'sha256=([a-f0-9]{64})',old))
    train=train_path.read_bytes()
    selected=[];chunks=[];total=0;seen=set()
    for path in eye.iter_source_files(REGISTRY):
        raw=path.read_bytes();sha=p.digest(raw)
        if int(sha[:8],16)%10!=0 or sha in previous or sha in seen:continue
        text=eye.scrub(raw.decode("utf-8",errors="replace")).encode()
        if len(text)<512 or len(text)>100000 or text in train or text in old or text in anchor.read_bytes() or sha.encode() in train:continue
        rel=path.relative_to(REGISTRY).as_posix()
        envelope=(f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={sha} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n').encode()+text+b"\n</JANUS_REGISTRY_RECORD>\n"
        if total+len(envelope)>300000:continue
        selected.append({"path":rel,"source_sha256":sha,"text_sha256":p.digest(text),"bytes":len(envelope)})
        chunks.append(envelope);total+=len(envelope);seen.add(sha)
        if total>=100000 and len(selected)>=3:break
    need(total>=10000 and len(selected)>=3,"R58_INSUFFICIENT_DISJOINT_HELDOUT")
    raw=b"".join(chunks)
    need(p.digest(raw)!=p.digest(old) and not set(previous)&seen,"R58_HOLDOUT_DUPLICATE")
    c.atomic(OUT/"additional.bin",raw)
    return selected
def load_sources():
    replay,cold=read(REC/"replay.json"),read(REC/"cold.json")
    old=read(PREV/"result.json");prior=read(PREV/"plan.json")
    original=read(ROOT.parent.parent.parent/"observations/48990852779/1/audit-training-receipt.json")
    need(all(p.verify(x) for x in (replay,cold,old,prior)) and old["plan_sha256"]==prior["sha256"] and old["gradient_updates"]==24 and old["adaptive_holdout_changed"] is False and not any(a["gate"]["promote"] for a in old["arms"]),"R58_PRIOR_NEGATIVE")
    need(cold["replay_sha256"]==replay["sha256"] and replay["exact_payload"] and replay["exact_trace"] and cold["rng_restored"] and cold["optimizer_states"]==28 and cold["source_candidate"]==CANDIDATE and cold["payload_sha256"]==PAYLOAD==original["continuity"]["receipt"]["payload_sha256"],"R58_CUSTODY")
    return old
def evaluate(model,streams):
    contract=n.contract_identity()
    return {k:n.eval_loss(model,stream,24,8,contract["anchor" if k=="anchor" else "adaptive"]["seed"]) for k,stream in streams.items()}
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R58_SCOPE")
    c.configure()
    old=load_sources()
    source=OUT/"source";source.mkdir(parents=True,exist_ok=False)
    c.atomic(source/"latest.json",(REC/"continuity.bin").read_bytes())
    wrapper=read(source/"latest.json");ident=wrapper["manifest"]["identity"];seal=wrapper["manifest"]["sha256"]
    state,manifest=c.read(source,ident,seal)
    need(manifest["payload_sha256"]==PAYLOAD and manifest["step"]==24 and ident["parent"]==PARENT and ident["implementation"]["model.py"]==c.filehash("janus_model/model.py"),"R58_SOURCE_BIND")
    parent=ROOT/"candidate.pt"
    need(c.filehash(parent)==CANDIDATE and c.filehash("janus_model/checkpoints/promoted.pt")==PARENT,"R58_PARENT_BYTES")
    args=argparse.Namespace(train=CORPUS/"train.txt",holdout=CORPUS/"holdout.txt",corpus_manifest=CORPUS/"corpus_manifest.json",anchor=n.DEFAULT_ANCHOR,steps=STEPS,batch_size=12,lr=LR)
    corpus=read(args.corpus_manifest);oldeval=read(ROOT/"evaluation-inputs/receipt.json")
    need(corpus["source_commit"]==REG and corpus["anchor_is_training_source"] is False and corpus["evaluation_contract_sha256"]==n.contract_identity()["contract_sha256"] and p.verify(oldeval),"R58_CORPUS")
    retained=ROOT/"evaluation-inputs/adaptive.bin"
    need(c.filehash(retained)==oldeval["inputs"]["adaptive"]["sha256"] and c.filehash(args.anchor)==oldeval["inputs"]["anchor"]["sha256"] and c.filehash(args.holdout)==c.filehash(retained),"R58_FIXED_EVAL_PINS")
    need(c.filehash(args.train)!=ident["train"],"R58_TRAIN_BYTES")
    docs=additional_holdout(args.train,retained,args.anchor)
    os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"]=git("rev-parse","HEAD").decode().strip()
    plan=p.seal({"schema":"janus.hereditary.factorial.plan.r58.v1","run":os.environ["GITHUB_RUN_ID"],"source":os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"],"candidate":CANDIDATE,"production_parent":PARENT,"source_payload":PAYLOAD,"source_manifest":seal,"prior_result_sha256":old["sha256"],"registry":REG,"train_sha256":c.filehash(args.train),"holdout_sha256":c.filehash(args.holdout),"manifest_sha256":c.filehash(args.corpus_manifest),"anchor_sha256":c.filehash(args.anchor),"retention_sha256":c.filehash(retained),"additional_sha256":c.filehash(OUT/"additional.bin"),"additional_documents":docs,"seeds":list(SEEDS),"batch_size":12,"steps_per_arm":STEPS,"maximum_updates":STEPS*len(ARMS)*len(SEEDS),"arms":{k:list(v) for k,v in ARMS.items()},"scope":"same historical descendant, fixed original MAAT adaptive and anchor, extra disjoint EYE documents; one registry revision; no lifetime unseen claim","authority":False,"production_promotion":False})
    write(DEST/"plan.json",plan);publish([DEST/"plan.json"],reserve=True)
    write(OUT/"plan.json",plan)
    train=n.tokens(args.train)
    streams={"adaptive":n.tokens(retained),"anchor":n.tokens(args.anchor),"additional":n.tokens(OUT/"additional.bin")}
    base,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
    baseline=evaluate(base,streams)
    rows=[];files=[]
    for seed_idx,seed in enumerate(SEEDS):
        matched_batches=None
        names=list(ARMS)
        if seed_idx:names.reverse()
        for name in names:
            alpha,beta,lr=ARMS[name];label=f"{seed}-{name}"
            model,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
            opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01);g=torch.Generator()
            offset=0 if name.startswith("RESET") else c.inherit_optimizer(source,ident,seal,model,opt,g,alpha=alpha,beta=beta)
            need(offset==(0 if name.startswith("RESET") else 24),"R58_OFFSET")
            for group in opt.param_groups:group["lr"]=lr
            args.lr=lr
            n.seed_everything(seed);g.manual_seed(seed+1);model.train()
            d=OUT/"arms"/label;os.environ["JANUS_NEURAL_ACTIVITY_DIR"]=str((d/"spans").resolve())
            identity=c.identity(args,CANDIDATE,seed,model.config.to_dict())
            identity.update(optimizer_step_offset=offset,heredity_arm=name,heredity_plan_sha256=plan["sha256"],source_payload_sha256=PAYLOAD,additional_holdout_sha256=plan["additional_sha256"])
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
            need(missing==0 and len(opt.state)==28 and all(v["step"].item()==offset+STEPS for v in opt.state.values()),"R58_GRADIENT_OR_COUNTER")
            batches=[x["batch_sha256"] for x in trace]
            if matched_batches is None:matched_batches=batches
            need(matched_batches==batches,"R58_BATCH_MATCH")
            receipt=c.save(d/"continuity",identity,model,opt,g,trace)
            check,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
            checkopt=torch.optim.AdamW(check.parameters(),lr=lr,weight_decay=.01);checkg=torch.Generator()
            need(c.restore(d/"continuity",identity,receipt["manifest_sha256"],check,checkopt,checkg)==trace,"R58_RESTORE_TRACE")
            need(all(torch.equal(v,check.state_dict()[k]) for k,v in model.state_dict().items()) and p.digest(p.pack(opt.state_dict())[1])==p.digest(p.pack(checkopt.state_dict())[1]),"R58_RESTORE_STATE")
            losses=evaluate(model,streams)
            gate=n.promotion_gate(candidate_loss=losses["adaptive"],incumbent_loss=baseline["adaptive"],candidate_anchor_loss=losses["anchor"],incumbent_anchor_loss=baseline["anchor"])
            row=p.seal({"schema":"janus.hereditary.factorial.arm.r58.v1","arm":name,"seed":seed,"alpha":alpha,"beta":beta,"lr":lr,"plan_sha256":plan["sha256"],"gradient_updates":STEPS,"parameters":n.parameter_count(model),"missing_gradients":missing,"optimizer_start_step":offset,"optimizer_end_step":offset+STEPS,"batch_trace_sha256":p.digest(p.canonical(batches)),"baseline":baseline,"losses":losses,"gate":gate,"additional_improved":losses["additional"]<baseline["additional"],"train_wall_ns":wall,"continuity":receipt,"authority":False,"production_promotion":False})
            write(d/"receipt.json",row);write(DEST/(label+".json"),row)
            files.append(DEST/(label+".json"));rows.append(row)
            print("R58_ARM="+p.canonical(row).decode(),flush=True)
    result=p.seal({"schema":"janus.hereditary.factorial.result.r58.v1","plan_sha256":plan["sha256"],"run":plan["run"],"gradient_updates":sum(v["gradient_updates"] for v in rows),"arms":rows,"matched_batches_per_seed":True,"additional_holdout_distinct":True,"eligible_across_both_seeds":[name for name in ARMS if all(v["gate"]["promote"] and v["additional_improved"] for v in rows if v["arm"]==name)],"independent_ego_attestation":None,"method_admission":False,"production_promotion":False,"authority":False,"gs_delta":0})
    write(OUT/"result.json",result);write(DEST/"result.json",result)
    c.atomic(DEST/"additional.bin",(OUT/"additional.bin").read_bytes())
    publish(files+[DEST/"result.json",DEST/"additional.bin"])
    print("R58_MATCHED_MAIN_READBACK="+p.canonical(result).decode(),flush=True)
def cold(source_run=None):
    c.configure()
    verifier_run=os.environ["GITHUB_RUN_ID"]
    source_run=source_run or verifier_run
    plan,result=read(OUT/"plan.json"),read(OUT/"result.json")
    need(p.verify(plan) and p.verify(result) and plan["run"]==source_run==result["run"] and result["plan_sha256"]==plan["sha256"] and result["gradient_updates"]==plan["maximum_updates"],"R58_COLD_BIND")
    git("fetch","origin","main")
    need(git("show","origin/main:"+str(DEST/"result.json"))==(OUT/"result.json").read_bytes() and git("show","origin/main:"+str(DEST/"plan.json"))==(OUT/"plan.json").read_bytes(),"R58_COLD_REMOTE")
    # Original cold checkout is pinned to the pre-reservation commit. Materialize only the exact remote plan.
    if not (DEST/"plan.json").exists():c.atomic(DEST/"plan.json",(OUT/"plan.json").read_bytes())
    parent=ROOT/"candidate.pt";ret=ROOT/"evaluation-inputs/adaptive.bin"
    need(c.filehash(ret)==plan["holdout_sha256"] and c.filehash(n.DEFAULT_ANCHOR)==plan["anchor_sha256"] and c.filehash(OUT/"additional.bin")==plan["additional_sha256"],"R58_COLD_EVAL")
    streams={"adaptive":n.tokens(ret),"anchor":n.tokens(n.DEFAULT_ANCHOR),"additional":n.tokens(OUT/"additional.bin")}
    base,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE);baseline=evaluate(base,streams)
    checked=[]
    for row in result["arms"]:
        need(p.verify(row) and row["plan_sha256"]==plan["sha256"],"R58_COLD_ROW")
        label=f'{row["seed"]}-{row["arm"]}';d=OUT/"arms"/label
        need(read(d/"receipt.json")==row,"R58_COLD_RECEIPT")
        wrap=read(d/"continuity/latest.json");ident=wrap["manifest"]["identity"];receipt=row["continuity"]
        need(ident["heredity_plan_sha256"]==plan["sha256"] and ident["parent"]==CANDIDATE and ident["lr"]==row["lr"] and ident["seed"]==row["seed"] and ident["heredity_arm"]==row["arm"] and wrap["manifest"]["payload_sha256"]==receipt["payload_sha256"],"R58_COLD_IDENTITY")
        model,_=n.load_checkpoint(parent,expected_sha256=CANDIDATE)
        opt=torch.optim.AdamW(model.parameters(),lr=row["lr"],weight_decay=.01);g=torch.Generator()
        trace=c.restore(d/"continuity",ident,receipt["manifest_sha256"],model,opt,g)
        need(len(trace)==STEPS and p.digest(p.canonical(trace))==receipt["trace_sha256"] and p.digest(p.canonical([x["batch_sha256"] for x in trace]))==row["batch_trace_sha256"],"R58_COLD_TRACE")
        losses=evaluate(model,streams)
        need(all(abs(losses[k]-row["losses"][k])<=1e-5 and abs(baseline[k]-row["baseline"][k])<=1e-5 for k in losses),"R58_COLD_LOSS")
        checked.append({"arm":row["arm"],"seed":row["seed"],"payload_sha256":receipt["payload_sha256"],"losses":losses,"optimizer_states":len(opt.state),"runtime_fingerprint_equal":c.fingerprint()==ident["runtime"]})
    # Original EGO shadow critic: explicitly does not authenticate an independent exam.
    import importlib.util
    path=Path(os.environ["R58_EGO_SOURCE"]);spec=importlib.util.spec_from_file_location("r58_ego",path)
    ego=importlib.util.module_from_spec(spec);spec.loader.exec_module(ego)
    review=ego.review(plan["source"],{"CONTINUAL_LEARNING":{"verdict":"UNKNOWN","receipt_sha256":result["sha256"],"change_sha":plan["source"]}})
    proof=p.seal({"schema":"janus.hereditary.factorial.cold.r58.v1","run":plan["run"],"verification_run":verifier_run,"verification_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"result_sha256":result["sha256"],"checked":checked,"gradient_updates":0,"ego_shadow_review":review,"independent_ego_attestation":None,"production_promotion":False,"authority":False,"gs_delta":0})
    write(DEST/"cold.json",proof);publish([DEST/"cold.json"])
    print("R58_COLD_MAIN_READBACK="+p.canonical(proof).decode(),flush=True)
if __name__=="__main__":
    import sys
    if sys.argv[1]=="cold" and len(sys.argv)==3:
        need(sys.argv[2]=="48997147852","R58_RECOVERY_SOURCE")
        cold(sys.argv[2])
    else:{"train":main,"cold":cold}[sys.argv[1]]()

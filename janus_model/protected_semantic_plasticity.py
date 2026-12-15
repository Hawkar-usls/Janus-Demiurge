"""Protected real-source semantic learning on original JANUS.
Reuses original Mass Entity LoRA attach/merge/dot from pinned source.
Never trains on anchor or exam labels. Research-only.
"""
import copy,importlib.util,json,os,random,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model import semantic_assimilation as s
from janus_model.corpus import iter_source_files,scrub
from janus_model.train_registry import batch_from,save_checkpoint,load_checkpoint,eval_loss,tokens
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE
from tools.beacon_external_receiver import seal,check
PIN="88e54800c1fc0d097f13d1aa70d8024e506e2759"
OUT=Path("protected")
STEPS=120
RANK=8
def original():
    root=Path("original-plasticity")
    assert s.head(root)==PIN
    p=root/"tools/mass_entity_r14_protected_plasticity.py"
    spec=importlib.util.spec_from_file_location("original_mass_entity_r14",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def replay_stream(root,excluded):
    # Only original train split, actual source bytes, no anchor or eval fixture.
    parts=[];seen=set();total=0;manifest=[]
    for p in iter_source_files(root):
        rel=p.relative_to(root).as_posix()
        if rel in excluded or p.is_symlink() or p.stat().st_size>8192 or p.suffix!=".json":continue
        if not p.resolve().is_relative_to(root.resolve()):continue
        if any(x in rel.lower() for x in ("holdout","sealed","blind","secret","credential","token","private")):continue
        raw=p.read_bytes();h=s.sha(raw)
        if h in seen or int(h[:8],16)%10==0:continue
        try:obj=json.loads(raw)
        except (ValueError,UnicodeError):continue
        if not isinstance(obj,dict):continue
        clean=scrub(raw.decode("utf-8"))
        if clean!=raw.decode("utf-8"):continue
        b=clean.encode();parts.append(b+b"\n");seen.add(h);total+=len(b)+1
        manifest.append({"path":rel,"sha256":h,"bytes":len(b)})
        if total>=131072:break
    assert total>=32768 and len(manifest)>5
    return torch.tensor(list(b"".join(parts)),dtype=torch.long),manifest
def train():
    OUT.mkdir(exist_ok=False)
    o=original()
    target,control,sources,excluded=s.acquire(Path("source"),Path("projection"),Path("hrain"))
    assert len(target)==12
    stream,provenance=replay_stream(Path("source"),{x["path"] for x in sources})
    parent=s.init();parent.eval();parent_hash=s.tensorhash(parent)
    for p in parent.parameters():p.requires_grad_(False)
    plan=seal({"schema":"janus.native.protected_semantic.plan.v1","run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"parent":s.PARENT,"parent_tensor":parent_hash,"original_plasticity":PIN,"sources":sources,"excluded":excluded,"target_sha256":s.sha(s.canon(target)),"target_count":len(target),"replay_sources":provenance,"replay_sha256":s.sha(bytes(stream.tolist())),"anchor_sha256":sha256_file(DEFAULT_ANCHOR),"steps_per_arm":STEPS,"rank":RANK,"arms":["D","E"],"rule":"D/E same answer-only CE plus 2x parent KL and .5 replay CE; E additionally projects raw task gradient and actual AdamW displacement","training_fixture_absent":not Path("tests/fixtures/semantic-assimilation-r36b14.json").exists(),"production_authority":False})
    assert plan["training_fixture_absent"]
    s.write(OUT/"plan.json",plan);arms={}
    for name in ("D","E"):
        model=copy.deepcopy(parent);torch.manual_seed(3615)
        params=o.attach(model,RANK);ps=list(params.values())
        frozen={k:v.detach().clone() for k,v in model.named_parameters() if not v.requires_grad}
        assert params and frozen
        model.eval();x,_=batch_from(stream,1,model.config.context_length,torch.Generator().manual_seed(14))
        with torch.no_grad():assert torch.allclose(model(x)[0],parent(x)[0],atol=1e-6,rtol=1e-5)
        opt=torch.optim.AdamW(ps,lr=.001,weight_decay=0.,foreach=False,fused=False)
        rng=random.Random(3615);rg=torch.Generator().manual_seed(3616);conflicts=proj=updates=0;losses=[]
        for step in range(STEPS):
            x,y=s.batch(target,[rng.randrange(len(target)) for _ in range(4)],model.config.context_length)
            model.eval();z,_=model(x);ce=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.reshape(-1),ignore_index=-100)
            gd=list(torch.autograd.grad(ce,ps))
            rx,ry=batch_from(stream,4,model.config.context_length,rg)
            with torch.no_grad():old,_=parent(rx)
            new,_=model(rx)
            kl=F.kl_div(F.log_softmax(new/2,dim=-1),F.softmax(old/2,dim=-1),reduction="batchmean")*4/rx.shape[1]
            rc=F.cross_entropy(new.reshape(-1,new.shape[-1]),ry.reshape(-1))
            gr=list(torch.autograd.grad(2*kl+.5*rc,ps))
            dot=float(o.dot(gd,gr));rr=float(o.dot(gr,gr))
            assert all(torch.isfinite(v).all() for v in gd+gr)
            if dot<0:
                conflicts+=1
                if name=="E" and rr>1e-20:gd=[g-dot/rr*r for g,r in zip(gd,gr)];proj+=1
            before=[p.detach().clone() for p in ps]
            opt.zero_grad(set_to_none=True)
            for p,g,r in zip(ps,gd,gr):p.grad=(g+r).detach()
            torch.nn.utils.clip_grad_norm_(ps,1.0,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                d=float(o.dot([p-q for p,q in zip(ps,before)],gr))
                if name=="E" and d>0 and rr>1e-20:
                    for p,r in zip(ps,gr):p.sub_(d/rr*r)
                    updates+=1
                post=float(o.dot([p-q for p,q in zip(ps,before)],gr))
                if name=="E":assert post<=1e-6*max(1.,abs(d))
            losses.append(float(ce))
        assert all(torch.equal(v,frozen[k]) for k,v in model.named_parameters() if k in frozen)
        adapter={k:p.detach().cpu().clone() for k,p in params.items()}
        f=OUT/f"{name}-adapter.pt";torch.save(adapter,f)
        o.merge(model);p=OUT/f"{name}.pt";save_checkpoint(p,model,{"research_only":True,"parent_sha256":s.PARENT,"plan":plan["sha256"],"arm":name})
        arms[name]={"file_sha256":sha256_file(p),"tensor_sha256":s.tensorhash(model),"adapter_sha256":sha256_file(f),"trainable":sum(v.numel() for v in adapter.values()),"frozen_exact":True,"updates":STEPS,"conflicts":conflicts,"gradient_projections":proj,"actual_update_projections":updates,"first_loss":losses[0],"last_loss":losses[-1]}
        assert arms[name]["tensor_sha256"]!=parent_hash
    assert s.tensorhash(parent)==parent_hash and sha256_file(PROMOTED)==s.PARENT
    report=seal({"schema":"janus.native.protected_semantic.train.v1","plan_sha256":plan["sha256"],"arms":arms,"external_model_calls":0,"production_authority":False})
    s.write(OUT/"train.json",report);print(json.dumps(report,sort_keys=True))
def exam():
    assert not any(Path(p).exists() for p in ("source","projection","hrain","runtime/meta-registry"))
    def block(event,args):
        if event.startswith("socket."):raise RuntimeError("NETWORK_DISABLED")
    sys.addaudithook(block)
    p0=json.loads((OUT/"plan.json").read_bytes());p=check(p0);tr=check(json.loads((OUT/"train.json").read_bytes()))
    assert tr["plan_sha256"]==p0["sha256"] and p["run"]==os.environ["GITHUB_RUN_ID"] and p["commit"]==os.environ["GITHUB_SHA"]
    assert p["anchor_sha256"]==sha256_file(DEFAULT_ANCHOR)
    old0=json.loads(Path("prior/exam.json").read_bytes());old=check(old0)
    assert old0["sha256"]=="f3de0b1d599cfe7682cb765e34c5dfce98befbd3df94b71d5207e83e61645aa3"
    cases=json.loads(Path("tests/fixtures/semantic-assimilation-r36b14.json").read_bytes())
    assert len(cases)==24
    scores={};anchor={};models={}
    o=original()
    parent=s.init();assert s.tensorhash(parent)==p["parent_tensor"]
    for name in ("A","D","E"):
        if name=="A":m=parent
        else:
            row=tr["arms"][name];f=OUT/f"{name}.pt";m,_=load_checkpoint(f,row["file_sha256"])
            assert s.tensorhash(m)==row["tensor_sha256"]
            # Reconstruct actual detached LoRA on exact parent and test merged parity.
            a=OUT/f"{name}-adapter.pt";assert sha256_file(a)==row["adapter_sha256"]
            restored=copy.deepcopy(parent);ps=o.attach(restored,RANK)
            weights=torch.load(a,map_location="cpu",weights_only=True)
            assert set(weights)==set(ps)
            with torch.no_grad():
                for k,v in ps.items():v.copy_(weights[k])
            o.merge(restored);assert s.tensorhash(restored)==row["tensor_sha256"]
        scores[name]=s.assess(m,cases)
        anchor[name]=eval_loss(m,tokens(DEFAULT_ANCHOR),EVAL_BATCHES,EVAL_BATCH_SIZE,1366)
    counts={k:{kind:sum(r["correct"] for r in v if r["kind"]==kind) for kind in ("replay","paraphrase")} for k,v in scores.items()}
    prior_correct={r["id"] for r in old["details"]["C"] if r["correct"]}
    verdict={}
    for k in ("D","E"):
        lost=len(prior_correct-{r["id"] for r in scores[k] if r["correct"]})
        retention=anchor[k]<=anchor["A"]*1.0005
        verdict[k]={"lost_prior_candidate_facts":lost,"anchor_nonregression":retention,"incremental_paraphrase_correct":counts[k]["paraphrase"]-counts["A"]["paraphrase"],"status":"HOLD_INDEPENDENT_EXAM" if retention and counts[k]["paraphrase"]>counts["A"]["paraphrase"] and lost==0 else "REJECT_OR_HOLD"}
    assert sha256_file(PROMOTED)==s.PARENT
    from nimb_r2 import Journal
    j=Journal(OUT/"nimb.sqlite");root=j.state({"checkpoint":s.PARENT});branch=j.fork(0,root)
    lineage={}
    for k in ("D","E"):
        state=j.state({"parent":s.PARENT,"candidate":tr["arms"][k]["file_sha256"],"adapter":tr["arms"][k]["adapter_sha256"],"verdict":verdict[k]})
        child=j.fork(0,state,branch,nonce=k+os.environ["GITHUB_RUN_ID"]);lineage[k]={"state":state,"branch":child,"rollback":j.restore(child,root,"rollback")}
    report=seal({"schema":"janus.native.protected_semantic.exam.v1","plan_sha256":p0["sha256"],"prior_exam":old0["sha256"],"counts":counts,"anchor_losses":anchor,"prior_full_training_anchor":old["anchor_losses"]["C"],"verdict":verdict,"nimb_lineage":lineage,"adapter_reconstruction":True,"parent_preserved":True,"source_absent":True,"synthetic_facts":0,"independent_exam":False,"production_authority":False,"external_model_calls":0,"gs_delta":0})
    s.write(OUT/"exam.json",report);print(json.dumps(report,sort_keys=True))
def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    {"train":train,"exam":exam}[args[0]]()
if __name__=="__main__":main()

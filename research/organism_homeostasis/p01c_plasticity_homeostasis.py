"""P0.1c: plasticity homeostasis experiment; never changes the incumbent."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.corpus import iter_source_files, scrub
from janus_model.train_registry import (load_checkpoint, save_checkpoint, batch_from,
    tokens, eval_loss, promotion_gate, seed_everything)
from janus_model.eval_contract import contract_identity, EVAL_BATCHES, EVAL_BATCH_SIZE

PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
REGISTRY="d08437bc21cfba40017f731c7495774755be3a79"
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def registry_only(root,out):
    # Same original file-level split and envelope; intentionally no live
    # KEYMASTER/frontier contributors, so not an exact historical train replay.
    parts={"train":[],"holdout":[]}
    remaining={"train":2000000,"holdout":300000}
    for path in iter_source_files(root):
        raw=path.read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        rel=path.relative_to(root).as_posix()
        split="holdout" if int(sha[:8],16)%10==0 else "train"
        if remaining[split]<=0: continue
        envelope=f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={sha} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{scrub(raw.decode("utf-8",errors="replace"))}\n</JANUS_REGISTRY_RECORD>\n'
        chunk=envelope.encode()[:remaining[split]]
        remaining[split]-=len(chunk)
        parts[split].append(chunk.decode("utf-8",errors="ignore"))
    for split in parts:
        (out/(split+".txt")).write_text("".join(parts[split]),encoding="utf-8")
    return tokens(out/"train.txt"),tokens(out/"holdout.txt")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    checkpoint=a.source/"janus_model/checkpoints/promoted.pt"
    anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    assert digest(checkpoint)==PARENT,"PARENT_HASH_MISMATCH"
    assert digest(anchor)=="d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558","ANCHOR_HASH_MISMATCH"
    train,hold=registry_only(a.registry,a.out)
    anchor_stream=tokens(anchor)
    contract=contract_identity(anchor)
    teacher,_=load_checkpoint(checkpoint,expected_sha256=PARENT)
    teacher.eval()
    for param in teacher.parameters(): param.requires_grad_(False)
    def evaluate(m):
        return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),
                eval_loss(m,anchor_stream,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    before=evaluate(teacher)
    results=[]
    assert digest(a.out/"train.txt")=="b2f74a5138eedaa7db7f4880ddff1b4876d5dac1496278cf670c069b7c15c71f","TRAIN_DRIFT"
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883","HOLDOUT_DRIFT"
    # Predeclared diagnostic arms, not independent confirmation.
    # All use the same 240 task batches and disjoint RNG stream for teacher replay.
    for name,base_lr,restore in (("projection_r2_half_lr",1.5e-5,2.0),
                                ("projection_r2_quarter_lr",7.5e-6,2.0),
                                ("projection_r2_strong_retention",1.5e-5,4.0)):
        model,_=load_checkpoint(checkpoint,expected_sha256=PARENT)
        seed_everything(1993331197)
        for k,p in model.named_parameters():
            p.requires_grad_(k.startswith(("blocks.layers.1.","norm.")))
        params=[p for p in model.parameters() if p.requires_grad]
        protected={k:p.detach().clone() for k,p in model.named_parameters() if not p.requires_grad}
        assert params and protected
        initial={k:p.detach().clone() for k,p in model.named_parameters()}
        opt=torch.optim.AdamW(params,lr=base_lr,weight_decay=.01)
        g=torch.Generator().manual_seed(1993331198)
        replay=torch.Generator().manual_seed(1993331200)
        conflicts=0; projections=0; update_conflicts=0; update_projections=0
        lr_sum=0.; min_lr=base_lr; update_norm_sum=0.
        for step in range(240):
            model.train()
            x,y=batch_from(train,12,model.config.context_length,g)
            _,ce=model(x,y)
            task=torch.autograd.grad(ce,params)
            rx,_=batch_from(train,12,model.config.context_length,replay)
            model.eval()
            with torch.no_grad(): old,_=teacher(rx)
            new,_=model(rx)
            kl=F.kl_div(F.log_softmax(new/2,dim=-1),F.softmax(old/2,dim=-1),reduction="none").sum(-1).mean()*4
            retain=torch.autograd.grad(kl,params)
            dot=sum((a*b).sum() for a,b in zip(task,retain))
            norm=sum((b*b).sum() for b in retain)
            task_norm=sum((a*a).sum() for a in task)
            if not all(bool(torch.isfinite(v)) for v in (ce,kl,dot,norm,task_norm)):
                raise RuntimeError("NONFINITE_GRADIENT")
            lr=base_lr
            if dot.item()<0 and norm.item()>1e-20:
                conflicts+=1
                cosine=float(dot/(norm*task_norm).clamp_min(1e-30).sqrt())
                task=tuple(a-dot/norm*b for a,b in zip(task,retain))
                projections+=1
                lr*=max(.25,1+cosine)
            task=tuple(a+restore*b for a,b in zip(task,retain))
            opt.zero_grad(set_to_none=True)
            for p,grad in zip(params,task): p.grad=grad.detach()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            opt.param_groups[0]["lr"]=lr
            with torch.no_grad():
                previous=[p.detach().clone() for p in params]
            opt.step()
            # Adam's preconditioner/momentum can undo raw gradient projection.
            # Project the actual displacement if it increases local teacher KL.
            # This is first-order protection, not a global retention guarantee.
            with torch.no_grad():
                delta=[p-old_p for p,old_p in zip(params,previous)]
                udot=sum((d*r).sum() for d,r in zip(delta,retain))
                if not bool(torch.isfinite(udot)): raise RuntimeError("NONFINITE_UPDATE")
                if udot.item()>0 and norm.item()>1e-20:
                    update_conflicts+=1
                    corrected=[d-udot/norm*r for d,r in zip(delta,retain)]
                    residual=sum((d*r).sum() for d,r in zip(corrected,retain))
                    if residual.item()>1e-6*max(1e-12,abs(udot.item()))+1e-12:
                        raise RuntimeError("UPDATE_PROJECTION_CONTRACT_FAILED")
                    for p,old_p,d in zip(params,previous,corrected): p.copy_(old_p+d)
                    update_projections+=1
                update_norm_sum+=float(sum((p-old_p).square().sum() for p,old_p in zip(params,previous)).sqrt())
            lr_sum+=lr; min_lr=min(min_lr,lr)
        frozen_exact=all(torch.equal(p,protected[k]) for k,p in model.named_parameters() if k in protected)
        assert frozen_exact,"FROZEN_PARAMETER_DRIFT"
        changed=sum(int((p.detach()!=initial[k]).sum()) for k,p in model.named_parameters())
        assert changed>0,"NO_WEIGHT_UPDATE"
        after=evaluate(model)
        gate=promotion_gate(candidate_loss=after[0],incumbent_loss=before[0],
                            candidate_anchor_loss=after[1],incumbent_anchor_loss=before[1])
        dest=a.out/(name+".pt")
        save_checkpoint(dest,model,{"research_only":True,"parent_sha256":PARENT,"arm":name})
        results.append({"arm":name,"steps":240,"base_lr":base_lr,"restoration_weight":restore,
                        "minimum_lr":min_lr,"mean_lr":lr_sum/240,"conflicts":conflicts,"projections":projections,
                        "actual_update_conflicts":update_conflicts,"actual_update_projections":update_projections,
                        "mean_update_l2":update_norm_sum/240,
                        "trainable_parameters":sum(p.numel() for p in params),
                        "frozen_parameters":sum(p.numel() for p in protected.values()),
                        "frozen_exact":frozen_exact,"changed_elements":changed,
                        "adaptive_loss":after[0],"anchor_loss":after[1],"gate":gate,"weight_sha256":digest(dest)})
    assert digest(checkpoint)==PARENT,"PARENT_CHANGED"
    # No evaluation or frozen anchor tokens used by either optimizer.
    report={"schema":"janus.organism_homeostasis.p01c.v1","source_commit":"aaaaccc724acb32277b9dfdf43eedc6f1482728f",
            "registry_commit":REGISTRY,"parent_sha256":PARENT,"parent_unchanged":True,
            "corpus_scope":"PINNED_REGISTRY_ONLY_NO_KEYMASTER_OR_FRONTIER",
            "train_sha256":digest(a.out/"train.txt"),"holdout_sha256":digest(a.out/"holdout.txt"),
            "anchor_sha256":digest(anchor),"incumbent_adaptive_loss":before[0],
            "incumbent_anchor_loss":before[1],"arms":results,
            "previous_exam_commit":"484f48b4b023765a8de51379ee3fc4d74be77e51","replay_scope":"TRAIN_STREAM_ONLY_TEACHER_KL_NOT_INDEPENDENT_RETENTION_CORPUS","equal_updates_not_equal_compute":True,"holdout_reused_for_method_selection":True,"actual_update_projection":"FIRST_ORDER_ON_TRAIN_REPLAY_ONLY","production_authority":False,"independent_snap":False,"gs_credit":0,
            "status":"RESEARCH_ONLY_REQUIRES_FRESH_SEMANTIC_EXAM"}
    (a.out/"receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__": main()

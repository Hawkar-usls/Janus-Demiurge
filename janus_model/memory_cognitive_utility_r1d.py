"""R1D: isolated protected language acquisition; no production checkpoint export."""
import argparse,copy,hashlib,json,random,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model import memory_cognitive_utility_r1c as c
from janus_model.corpus import scrub
from janus_model.train_registry import batch_from,eval_loss,load_checkpoint,sha256_file
from janus_model.memory_cortex_growth import sealed,write_json
from janus_model.model import ByteTokenizer
ARMS=("full_copy","full_replay_kl","selective_replay_kl","selective_protected")
REPLAY=(".janus/essence/README.md","EYE/README.md",".janus/essence/manifest.json","EYE/EYE-ROOT-CONSTITUTION-v1.0.json")
GUARD=("EYE/bindings/EYE-SLIME-BINDING-v1.0.json","EYE/bindings/EYE-TRUMP-BINDING-v1.0.json")
REG="bbbac33b39eff686c1e9fbd2c7cf9fa99cb466d6"
require=c.require

def data():
    old,prior=c.make_data()
    used={v for _,v,_ in old if len(v)>1}|{v for p in prior for v in p["values"] if len(v)>1}
    rng=random.Random(12610)
    def seq(alphabet,lo,hi):
        while True:
            v="".join(rng.choice(alphabet) for _ in range(rng.randint(lo,hi)))
            if v not in used:used.add(v);return v
    train=[]
    for i in range(384):
        stage=i//128
        v=c.KNOWN[i%len(c.KNOWN)] if stage==0 else seq(c.KNOWN,2 if stage==1 else 4,3 if stage==1 else 5)
        train.append((f"d{i:03d}",v,i%2))
    fresh=[]
    for group in c.GROUPS:
        for i in range(12):
            if group=="familiar_single":v,z=rng.sample(c.KNOWN,2)
            elif group=="unfamiliar_characters":
                v,z=rng.sample(c.UNKNOWN,2) if i<6 else (seq(c.UNKNOWN,2,5),seq(c.UNKNOWN,2,5))
            else:v,z=seq(c.KNOWN,2,5),seq(c.KNOWN,2,5)
            fresh.append({"id":f"fresh:{group}:{i}","group":group,"key":f"f{len(fresh):03d}","values":[v,z],"template":2+i%2 if group=="new_template" else i%2})
    a={v for _,v,_ in train if len(v)>1};b={v for p in fresh for v in p["values"] if len(v)>1}
    require(not a&b and not a&{v for _,v,_ in old if len(v)>1} and not a&{v for p in prior for v in p["values"]},"TRAIN_LEAK")
    return train,prior,fresh

def stream(root,manifest,paths):
    by={r["path"]:r for r in manifest["records"]}
    docs=[];receipts=[]
    for path in paths:
        raw=(root/path).read_bytes();h=hashlib.sha256(raw).hexdigest();r=by[path]
        require(r["split"]=="train" and h==r["sha256"] and int(h[:8],16)%10!=0,"REPLAY_PROVENANCE")
        text=scrub(raw.decode("utf-8",errors="replace"))
        docs.append(f'\n<JANUS_REGISTRY_RECORD path={json.dumps(path)} sha256={h} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{text}\n</JANUS_REGISTRY_RECORD>\n')
        receipts.append({"path":path,"sha256":h,"split":"train"})
    return torch.tensor(ByteTokenizer.encode("".join(docs),bos=True,eos=True),dtype=torch.long),receipts

def copy_loss(model,x,y):
    logits,_=model(x)
    loss=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1),ignore_index=-100,reduction="none")
    weights=(y.reshape(-1)!=-100).float()+(y.reshape(-1)==257).float()
    return (loss*weights).sum()/weights.sum()

def guard_loss(model,xy):
    _,loss=model(*xy);return loss

def fit(parent,train,replay,guard,seed,arm):
    model=copy.deepcopy(parent)
    for name,p in model.named_parameters():
        p.requires_grad_(not arm.startswith("selective") or name.startswith("blocks.layers.1.") or name.startswith("norm.") or name=="token.weight")
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    params=list(named.values())
    opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
    rng=random.Random(seed);rg=torch.Generator().manual_seed(seed+100);gg=torch.Generator().manual_seed(12620)
    guard_xy=batch_from(guard,8,128,gg)
    with torch.no_grad():base_guard=float(guard_loss(parent,guard_xy))
    torch.manual_seed(seed);losses=[];accepted=0;projected=0;backtracks=0;rejected=0;max_guard=base_guard;zero=0
    start=time.perf_counter();cpu=time.process_time()
    schedule=[];replay_hashes=[]
    for step in range(360):
        cap=128*(1+step//120)
        indices=[rng.randrange(cap) for _ in range(16)];schedule.append(indices)
        x,y=c.batch([train[i] for i in indices])
        rx,ry=batch_from(replay,4,128,rg)
        replay_hashes.append(c.digest(rx.tolist()))
        model.train();opt.zero_grad(set_to_none=True)
        loss=copy_loss(model,x,y)
        if arm!="full_copy":
            logits,_=model(rx)
            with torch.no_grad():teacher,_=parent(rx)
            ce=F.cross_entropy(logits.reshape(-1,258),ry.reshape(-1))
            kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/(rx.numel())
            loss=loss+.5*ce+kl
        require(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if arm!="selective_protected":
            opt.step();accepted+=1;losses.append(float(loss));continue
        # Differentiate guard in eval mode, keeping objective gradients intact.
        model.eval()
        before=[p.detach().clone() for p in params];state=copy.deepcopy(opt.state_dict())
        normal=torch.autograd.grad(guard_loss(model,guard_xy),params)
        opt.step()
        with torch.no_grad():
            delta=[p.detach()-old for p,old in zip(params,before)]
            dot=sum(float((g.double()*d.double()).sum()) for g,d in zip(normal,delta))
            norm=sum(float(g.double().square().sum()) for g in normal)
            if dot>0 and norm>0:
                delta=[d-(dot/norm)*g for d,g in zip(delta,normal)];projected+=1
            # Verify projected geometry up to numerical tolerance.
            post=sum(float((g.double()*d.double()).sum()) for g,d in zip(normal,delta))
            require(post<=1e-7+abs(dot)*1e-5,"PROJECTION_INFEASIBLE")
            ok=False
            if sum(float(d.double().square().sum()) for d in delta)<=1e-24:zero+=1
            else:
                for idx,scale in enumerate((1.,.5,.25,.125)):
                    for p,old,d in zip(params,before,delta):p.copy_(old+scale*d)
                    candidate=float(guard_loss(model,guard_xy))
                    if candidate<=base_guard*1.01:
                        max_guard=max(max_guard,candidate);accepted+=1;backtracks+=idx;ok=True;break
            if not ok:
                for p,old in zip(params,before):p.copy_(old)
                opt.load_state_dict(state);rejected+=1
                require(all(torch.equal(p,old) for p,old in zip(params,before)),"ROLLBACK")
        losses.append(float(loss))
    model.eval()
    require(accepted+rejected==360,"STEP_ACCOUNTING")
    return model,{"steps":360,"accepted":accepted,"rejected":rejected,"projected":projected,"accepted_backtrack_count":backtracks,"zero_steps":zero,"guard_parent_loss":base_guard,"guard_max_accepted_loss":max_guard if arm=="selective_protected" else None,"trainable":sum(p.numel() for p in params),"trainable_names":list(named),"copy_schedule":c.digest(schedule),"replay_schedule":c.digest(replay_hashes),"first20_objective":statistics.mean(losses[:20]),"last20_objective":statistics.mean(losses[-20:]),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu}

def metrics(model,pairs):
    ex=c.exam(model,pairs)
    for group,v in ex["groups"].items():
        rows=[r for r in ex["rows"] if r["group"]==group and r["mode"]!="absent"]
        ids={r["id"] for r in rows}
        v["paired_eos"]=sum(all(r["exact_eos"] for r in rows if r["id"]==id) for id in ids)
    return ex

def main():
    ap=argparse.ArgumentParser()
    for name in ("checkpoint","anchor","manifest","registry","out"):ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent,_=load_checkpoint(a.checkpoint,expected_sha256=c.PIN);parent.eval()
    original=c.tensors(parent);manifest=json.loads(a.manifest.read_text())
    require(manifest["source_commit"]==REG and not set(REPLAY)&set(GUARD),"REPLAY_SPLIT")
    replay,r1=stream(a.registry,manifest,REPLAY);guard,r2=stream(a.registry,manifest,GUARD)
    require(not {r["sha256"] for r in r1}&{r["sha256"] for r in r2},"REPLAY_HASH_OVERLAP")
    train,prior,fresh=data()
    # No anchor input until all training arms have frozen their final weights.
    models=[]
    for seed in (12611,12612):
        for arm in ARMS:
            m,t=fit(parent,train,replay,guard,seed,arm)
            after=c.tensors(m);changed=[k for k in original if original[k]!=after[k]]
            if arm.startswith("selective"):
                require(all(k.startswith("blocks.layers.1.") or k.startswith("norm.") or k in ("token.weight","lm_head.weight") for k in changed),"FROZEN_WEIGHT_CHANGED")
            models.append((seed,arm,m,t,c.digest(after),changed))
        local=[t for s,ar,m,t,h,ch in models if s==seed]
        require(len({t["copy_schedule"] for t in local})==1 and len({t["replay_schedule"] for t in local})==1,"SCHEDULE_MISMATCH")
    anchor=torch.tensor(ByteTokenizer.encode(a.anchor.read_text(encoding="utf-8"),bos=True,eos=True),dtype=torch.long)
    with torch.no_grad():base=eval_loss(parent,anchor,24,8,1366)
    results=[]
    for seed,arm,m,t,h,changed in [(None,"parent",parent,None,c.digest(original),[])]+models:
        with torch.no_grad():loss=eval_loss(m,anchor,24,8,1366)
        p=metrics(m,prior);f=metrics(m,fresh);g=f["groups"];delta=loss/base-1
        gates={"familiar":g["familiar_single"]["exact_eos"]==24 and g["familiar_single"]["paired_eos"]==12,"combinations":g["new_combinations"]["exact_eos"]>=20 and g["new_combinations"]["paired_eos"]>=10,"retention":delta<=.01}
        results.append({"seed":seed,"arm":arm,"training":t,"anchor_loss":loss,"anchor_relative_delta":delta,"prior":p,"fresh":f,"gates":gates,"tensor_digest":h,"changed_tensors":changed})
    require(c.tensors(parent)==original and sha256_file(a.checkpoint)==c.PIN,"PARENT_MUTATION")
    result={"id":"MEMORY_CORTEX_R1D","status":"DEVELOPMENT_ONLY__NO_PROMOTION__BLIND_HOLD","checkpoint":c.PIN,"data_sha256":c.digest({"train":train,"prior":prior,"fresh":fresh}),"anchor_sha256":sha256_file(a.anchor),"replay":r1,"guard":r2,"results":results,"authority_delta":0,"production_weights_updated":False,"independent_qa_passed":False}
    write_json(a.out,sealed(result))
    for row in results:
        print("R1D_ARM="+json.dumps({**row,"prior":{k:v for k,v in row["prior"].items() if k!="rows"},"fresh":{k:v for k,v in row["fresh"].items() if k!="rows"}},sort_keys=True),flush=True)
    print("R1D_SUMMARY="+json.dumps({k:v for k,v in result.items() if k!="results"},sort_keys=True),flush=True)
if __name__=="__main__":main()

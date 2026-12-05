"""Four fixed protected-plasticity arms, no production promotion.
R3.3 known development test is reused for comparability, not independent SNAP.
Replay is a verified subset of historical registry training material.
"""
import copy,hashlib,itertools,json,math,sys,subprocess,unittest
from pathlib import Path
from tools.key_r33_cognitive_bridge import TRAIN,TRAIN_CASES,TEST,load_train,fetch_test,row,prompt,has,rule,g
ARMS=("selective","ewc","replay","combined")
STEPS=180
LR=1e-4
LAMBDA=1000.0
def sha(raw):return hashlib.sha256(raw).hexdigest()
def eligible(r):
    return r["gold"]=="unknown" or has(r["span"],r["gold"])
def history(root):
    from janus_model.corpus import scrub
    from janus_model.model import ByteTokenizer
    import torch
    m=json.loads(Path("protocol/KEY_R34_REPLAY_MANIFEST.json").read_text())
    head=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True,timeout=15).strip()
    assert head==m["source_commit"] and m["anchor_training"] is False
    streams={};hashes={}
    for split in ("train","holdout"):
        values=[];hashes[split]=[]
        for r in m[split]:
            p=Path(r["path"]);assert not p.is_absolute() and ".." not in p.parts
            raw=(root/p).read_bytes();h=sha(raw)
            assert h==r["sha256"] and len(raw)==r["bytes"] and r["split"]==split
            assert (int(h[:8],16)%10==0)==(split=="holdout")
            hashes[split].append(h)
            values.extend(ByteTokenizer.encode(scrub(raw.decode("utf-8",errors="replace")),bos=True,eos=True))
        streams[split]=torch.tensor(values,dtype=torch.long)
    assert not set(hashes["train"])&set(hashes["holdout"])
    return streams,{"commit":head,"file_hashes":hashes,"token_counts":{k:int(v.numel()) for k,v in streams.items()},"manifest_sha256":sha(Path("protocol/KEY_R34_REPLAY_MANIFEST.json").read_bytes())}
def run(mem,registry):
    import torch
    import torch.nn.functional as F
    from janus_model.model import ByteTokenizer
    from janus_model.train_registry import load_checkpoint,save_checkpoint,tokens,eval_loss,batch_from
    from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
    torch.manual_seed(3401);torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt");parent=sha(cp.read_bytes())
    assert parent=="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
    base,_=load_checkpoint(cp);base.eval()
    streams,provenance=history(Path(registry))
    train=load_train(Path(mem));test=fetch_test()
    assert not set(train)&set(test)
    tr0=[row(c,a,train) for c in TRAIN_CASES for a in ("matched","absent","wrong_source")]
    tr=[r for r in tr0 if eligible(r)]
    te=[row(c,a,test) for c in TEST for a in ("matched","absent","wrong_source")]
    def encode(r,o):
        p=ByteTokenizer.encode(prompt(r,o),bos=True);assert len(p)<=base.config.context_length
        return p,ord("ABC"[o.index(r["gold"])])
    def batch(rows):
        n=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(n-len(x)) for x,y in rows]),torch.tensor([len(x)-1 for x,y in rows]),torch.tensor([y for x,y in rows])
    trainrows=[encode(r,list(o)) for r in tr for o in itertools.permutations(r["choices"])]
    rng=torch.Generator().manual_seed(3402)
    schedule=torch.randint(len(trainrows),(STEPS,8),generator=rng).tolist()
    replay_rng=torch.Generator().manual_seed(3403)
    replay=[batch_from(streams["train"],4,base.config.context_length,replay_rng) for _ in range(STEPS)]
    # Diagonal empirical Fisher approximation: squared batch gradients of historic LM loss.
    fisher={k:torch.zeros_like(p) for k,p in base.named_parameters()}
    originals={k:p.detach().clone() for k,p in base.named_parameters()}
    fg=torch.Generator().manual_seed(3404)
    for _ in range(12):
        x,y=batch_from(streams["train"],4,base.config.context_length,fg)
        base.zero_grad(set_to_none=True);_,loss=base(x,y);loss.backward()
        for k,p in base.named_parameters():
            if p.grad is not None:fisher[k]+=p.grad.detach().square()/12
    base.zero_grad(set_to_none=True)
    for p in base.parameters():p.requires_grad_(False)
    fisher_sum=sum(float(v.sum()) for v in fisher.values())
    assert math.isfinite(fisher_sum) and fisher_sum>0
    anchor=tokens(DEFAULT_ANCHOR);contract=contract_identity()
    assert sha(DEFAULT_ANCHOR.read_bytes()) not in provenance["file_hashes"]["train"]
    def retention(m):
        return {"anchor_loss":eval_loss(m,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,contract["anchor"]["seed"]),
          "historical_holdout_loss":eval_loss(m,streams["holdout"],EVAL_BATCHES,EVAL_BATCH_SIZE,contract["adaptive"]["seed"])}
    def score(m):
        z={a:{"correct":0,"total":0,"all_orders_correct":0,"unsupported":0,"answerable_correct":0,"answerable_total":0} for a in ("matched","absent","wrong_source")}
        details=[]
        with torch.no_grad():
            for r in te:
                orders=list(itertools.permutations(r["choices"]));x,pos,y=batch([encode(r,list(o)) for o in orders])
                logits,_=m(x);v=[o[i] for o,i in zip(orders,logits[torch.arange(len(y)),pos][:,[65,66,67]].argmax(-1).tolist())]
                s=z[r["arm"]];n=sum(p==r["gold"] for p in v);s["correct"]+=n;s["total"]+=6;s["all_orders_correct"]+=all(p==r["gold"] for p in v)
                if r["gold"]=="unknown":s["unsupported"]+=sum(p!="unknown" for p in v)
                else:s["answerable_correct"]+=n;s["answerable_total"]+=6
                details.append({"id":r["id"],"question":r["question"],"arm":r["arm"],"gold":r["gold"],"votes":v,"packet_sha256":sha(prompt(r,r["choices"]).encode())})
        return z,details
    bret=retention(base);bs,bd=score(base)
    baseline_correct=sum(v["correct"] for v in bs.values())
    results={}
    for arm in ARMS:
        torch.manual_seed(3405)
        m=copy.deepcopy(base)
        for k,p in m.named_parameters():
            p.requires_grad_(arm!="selective" or k.startswith("norm.") or k.startswith("blocks.layers.1.norm"))
        count=sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert count>0
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=LR,weight_decay=.01)
        m.train()
        for step,indices in enumerate(schedule):
            x,pos,y=batch([trainrows[i] for i in indices]);logits,_=m(x)
            loss=F.cross_entropy(logits[torch.arange(len(y)),pos],y)
            if arm in ("replay","combined"):
                rx,ry=replay[step];rlog,rce=m(rx,ry);loss=loss+rce
                if arm=="combined":
                    with torch.no_grad():teacher,_=base(rx)
                    loss=loss+2.0*F.kl_div(F.log_softmax(rlog/2.0,dim=-1),F.softmax(teacher/2.0,dim=-1),reduction="none").sum(-1).mean()*4.0
            if arm in ("ewc","combined"):
                loss=loss+0.5*LAMBDA*sum((fisher[k]*(p-originals[k]).square()).sum() for k,p in m.named_parameters())
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        m.eval();s,details=score(m);ret=retention(m)
        delta={k:(ret[k]-bret[k])/bret[k] for k in ret}
        total=sum(v["correct"] for v in s.values())
        # Candidate-only screen. Historical subset != official adaptive holdout.
        screen=total>baseline_correct and s["matched"]["answerable_correct"]>bs["matched"]["answerable_correct"] and all(s[a]["unsupported"]<=bs[a]["unsupported"] for a in s) and all(v<=0.0005 for v in delta.values())
        path=Path("key-r34-"+arm+".pt");save_checkpoint(path,m,{"parent":parent,"arm":arm,"research_only":True})
        results[arm]={"test":s,"details":details,"total_correct":total,"total":162,"retention":ret,"relative_change":delta,"trainable_parameters":count,"candidate_sha256":sha(path.read_bytes()),"strict_candidate_screen":screen,"anchor_hard_pass":delta["anchor_loss"]<=.01,"replay_batches":STEPS if arm in ("replay","combined") else 0,"teacher_batches":STEPS if arm=="combined" else 0}
        print("KEY_R34_ARM "+json.dumps({"arm":arm,**{k:v for k,v in results[arm].items() if k!="details"}}),flush=True)
    out={"schema":"janus.key.r34.protected_plasticity.v1","parent":parent,"parent_unchanged":parent==sha(cp.read_bytes()),"baseline":{"test":bs,"details":bd,"correct":baseline_correct,"total":162,"retention":bret},"results":results,"history":provenance,"test_source_hashes":{k:sha(v.encode()) for k,v in test.items()},"train_examples":len(trainrows),"excluded_unsupported_training_scenarios":len(tr0)-len(tr),"steps_per_arm":STEPS,"lr":LR,"fisher_batches":12,"fisher_sum":fisher_sum,"ewc_lambda":LAMBDA,"paid_provider_calls":0,"production_admitted":False,"independent_snap":False,"gs_delta":None,"limitations":"One seed; known R3.3 author-designed dev set reused, not independent; equal supervised steps but replay/distillation extra compute; historic workflow-text subset is a retention proxy, not official complete adaptive holdout or semantic skill exam; EWC batch-gradient Fisher approximate; anchor never trained; no automatic promotion."}
    assert out["parent_unchanged"]
    out=g.sealed(out);Path("key-r34-exam.json").write_text(json.dumps(out,indent=2)+"\n")
    print("KEY_R34_FINAL "+json.dumps({**{k:v for k,v in out.items() if k not in ("results","baseline")},"baseline":{k:v for k,v in out["baseline"].items() if k!="details"},"results":{a:{k:v for k,v in d.items() if k!="details"} for a,d in results.items()}}),flush=True)
class Tests(unittest.TestCase):
    def test_unsupported(self):
        self.assertFalse(eligible({"gold":"Lean","span":"Coq"}));self.assertTrue(eligible({"gold":"unknown","span":""}))
    def test_arms(self):self.assertEqual(len(set(ARMS)),4)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1],sys.argv[2])

"""Nonzero retention, matched replay/gradient intervention and learned routing pilot."""
import argparse,json,os,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research.mcp_orchestrator.r23c import exam as c
from research.mcp_orchestrator.r23a import diagnostic as d
from research.mcp_orchestrator.r22 import recovery_exam as e
from research.mcp_orchestrator.r23b import genome as g
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,sha,verify
from research.mcp_orchestrator.r2 import train_worker as t
SOURCE="2965648dc11e4bf185be29db06a631ee44d732cfafe3f7e9cbfbd2b9afe0088c"
ROOT="research/mcp_orchestrator/r23c_ledger/47660079850/1"
OUTPUTS="0de431300fe40aeac28edafa7b20cb8d99c9a4305b3b2c0e2c50432aefeaaf68"
ARMS=("control","replay","projected")
STEPS=320
def load(archive):
    root=archive/ROOT;directory=root/"expanded"
    m=json.loads(g.read(directory/"genome.json"));raw=g.read(directory/"tensors.bin")
    assert verify(m) and m["sha256"]==SOURCE and m["base_sha256"]==g.PARENT and g.digest(raw)==m["payload_sha256"] and len(raw)==m["payload_bytes"]
    state=g.unpack(m["tree"],raw);g.validate_state(state["old"])
    old,opt,_=d.prepare("fp64")
    old.adapter.load_state_dict(state["old"]["adapter"],strict=True);opt.load_state_dict(state["old"]["optimizer"])
    first=c.Expanded(old);first.extra.load_state_dict(state["new_adapter"],strict=True)
    opt2=torch.optim.AdamW(first.extra.parameters(),lr=.002,foreach=False,fused=False);opt2.load_state_dict(state["new_optimizer"])
    assert c.td(opt.state_dict())==c.td(state["old"]["optimizer"]) and c.td(opt2.state_dict())==c.td(state["new_optimizer"])
    first.eval()
    for p in first.parameters():p.requires_grad_(False)
    outputs=g.read(root/"outputs.json");assert g.digest(outputs)==OUTPUTS
    return first,state,json.loads(outputs),opt,opt2
class Grow(nn.Module):
    def __init__(self,prior):
        super().__init__();self.prior=prior;self.enabled=True
        self.extra=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Linear(32,258)).double()
        nn.init.zeros_(self.extra[-1].weight);nn.init.zeros_(self.extra[-1].bias)
    def train(self,mode=True):
        super().train(mode);self.prior.eval();return self
    def forward(self,x,targets=None):
        with torch.no_grad():
            hidden,base=self.prior.old.features(x)
            z=base+self.prior.old.adapter(hidden)+self.prior.extra(hidden)
        if self.enabled:z=z+self.extra(hidden)
        return z,None if targets is None else F.cross_entropy(z.reshape(-1,z.size(-1)),targets.reshape(-1))
def novel(split):
    # Three disjoint value domains and prompt templates. New supervision excludes
    # old held-out rows; calibration labels never enter branch training.
    lo,n,seed={"train":(100,64,202612062341),"cal":(200,16,202612062342),"test":(300,16,202612062343)}[split]
    rng=random.Random(seed);out=[]
    for i in range(n):
        v=lo+i;ru=i%2==1;lang="ru" if ru else "en"
        token="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(4))
        if split=="train":
            qs=(f"Скопируй {token}." if ru else f"Copy exactly {token}.",f"Сложи {v} и 2." if ru else f"Add {v} and 2.",f"JSON n={v}." if ru else f"JSON n={v}.")
        elif split=="cal":
            qs=(f"Код {token}. Повтори." if ru else f"Repeat code {token}.",f"{v}+2?" if ru else f"What is {v}+2?",f"Дай JSON n={v}." if ru else f"Give JSON n={v}.")
        else:
            qs=(f"Верни {token} без изменений." if ru else f"Return {token} unchanged.",f"Чему равно {v}+2?" if ru else f"Compute {v} plus 2.",f"Объект с n={v}." if ru else f"Object with n={v}.")
        for group,q,answer in zip(("extraction","arithmetic","structure"),qs,(token,str(v+2),json.dumps({"n":v},separators=(",",":")))):
            r={"group":group,"lang":lang,"prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":answer};t.encode(r);out.append(r)
    return out
def protect(prior,oldopt,firstopt):
    return {"base":e.model_digest(prior.old.base),"old_adapter":c.td(prior.old.adapter.state_dict()),"first_extra":c.td(prior.extra.state_dict()),"old_optimizer":c.td(oldopt.state_dict()),"first_optimizer":c.td(firstopt.state_dict())}
def grad_tuple(loss,params):return tuple(v.detach() for v in torch.autograd.grad(loss,params))
def dot(a,b):return sum((x*y).sum() for x,y in zip(a,b))
def distill(new,prior,x,y):
    with torch.no_grad():old,_=prior(x)
    cur,_=new(x);mask=y.ne(-100)
    # Distill only answer positions from old training rows; no test data.
    return F.kl_div(F.log_softmax(cur[mask],-1),F.softmax(old[mask],-1),reduction="batchmean")
def features(prior,rows):
    with torch.no_grad():
        values=[]
        for r in rows:
            p,_=t.encode(r);h,_=prior.old.features(torch.tensor([p]))
            v=h[0,-1];values.append(v/(v.norm()+1e-12))
        return torch.stack(values)
def train_router(prior,model,cal,seed):
    # Calibration outcomes are labels; neither test prompts nor expected
    # answers are inputs to the router at inference time.
    a=t.gen_eval(prior,cal);b=t.gen_eval(model,cal)
    x=features(prior,cal);y=torch.tensor([float(v["correct"] and not u["correct"]) for u,v in zip(a,b)],dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);router=nn.Linear(128,1).double()
    opt=torch.optim.AdamW(router.parameters(),lr=.02,weight_decay=.01,foreach=False,fused=False)
    for _ in range(100):
        opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(router(x).flatten(),y);loss.backward();opt.step()
    router.eval();return router,{"n":len(cal),"positive":int(y.sum()),"threshold":.7,"optimizer_updates":100,"state":c.td(router.state_dict())}
def routed(prior,router,rows,old,new):
    with torch.no_grad():p=router(features(prior,rows)).flatten().sigmoid().tolist()
    selected=[q>=.7 for q in p]
    results=[b if use else a for use,a,b in zip(selected,old,new)]
    return results,{"activated":sum(selected),"fallback":len(rows)-sum(selected),"probabilities":p}
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",choices=ARMS,required=True);a=p.parse_args()
    d.configure("fp64");out=a.out;out.mkdir(parents=True,exist_ok=False)
    prior,source,archived,oldopt,firstopt=load(a.archive)
    frozen=protect(prior,oldopt,firstopt)
    oldtrain=t.make_rows("train");priorrows=t.make_rows("test")
    fresh=t.make_fresh({r["prompt"] for r in oldtrain+priorrows})
    newtrain=novel("train");newtest=novel("test");calnew=novel("cal")
    # Reserve old training examples for router calibration, not replay.
    replay=[r for i,r in enumerate(oldtrain) if i%8!=0];calold=[r for i,r in enumerate(oldtrain) if i%8==0]
    cal=calold+calnew
    trainprompts={r["prompt"] for r in newtrain+replay};testprompts={r["prompt"] for r in priorrows+fresh+newtest}
    assert not trainprompts&testprompts and not trainprompts&{r["prompt"] for r in cal} and not testprompts&{r["prompt"] for r in cal}
    bands={"prior":priorrows,"fresh":fresh,"novel":newtest}
    baselines={name:t.gen_eval(prior,rows) for name,rows in bands.items()}
    # Require exact previously correct item identity, not only aggregate.
    for name in ("prior","fresh"):
        old=archived[name]["active"];cur=baselines[name]
        assert [r["prompt"] for r in old]==[r["prompt"] for r in cur]
        assert [r["correct"] for r in old]==[r["correct"] for r in cur]
    assert sum(r["correct"] for k in ("prior","fresh") for r in baselines[k])==23
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202612062345);model=Grow(prior)
    probes=priorrows+fresh+newtest
    initial=c.probe(prior,model,probes);assert initial["exact"]==len(probes)
    params=tuple(model.extra.parameters());opt=torch.optim.AdamW(params,lr=.002,foreach=False,fused=False)
    rng=random.Random(202612062346);trace=[];conflicts=0;projected=0
    model.train();start=time.process_time()
    for step in range(1,STEPS+1):
        ni=[rng.randrange(len(newtrain)) for _ in range(8)];ri=[rng.randrange(len(replay)) for _ in range(8)]
        x,y=t.make_batch(newtrain,ni,True);rx,ry=t.make_batch(replay,ri,True)
        opt.zero_grad(set_to_none=True)
        _,loss=model(x,y);kl=distill(model,prior,rx,ry)
        assert torch.isfinite(loss) and torch.isfinite(kl)
        gn=grad_tuple(loss,params);gr=grad_tuple(kl,params)
        conflict=float(dot(gn,gr));conflicts+=int(conflict<0)
        if a.arm=="projected" and conflict<0:
            norm=dot(gr,gr)
            if float(norm)>0:
                gn=tuple(u-(conflict/norm)*v for u,v in zip(gn,gr));projected+=1
        for param,u,v in zip(params,gn,gr):
            param.grad=u.clone() if a.arm=="control" else (u+.5*v).clone()
        assert all(p.grad is None for p in prior.parameters())
        opt.step()
        trace.append({"step":step,"new_batch":sha(ni),"replay_batch":sha(ri),"loss_hex":float(loss).hex(),"kl_hex":float(kl).hex(),"gradient_dot":conflict})
    cpu=time.process_time()-start
    model.eval()
    active={name:t.gen_eval(model,rows) for name,rows in bands.items()}
    router,router_train=train_router(prior,model,cal,202612062347)
    routing={};routed_results={}
    for name,rows in bands.items():routed_results[name],routing[name]=routed(prior,router,rows,baselines[name],active[name])
    model.enabled=False;disabled=c.probe(prior,model,probes);assert disabled["exact"]==len(probes)
    assert protect(prior,oldopt,firstopt)==frozen and e.sha256_file(e.PROMOTED)==g.PARENT
    active_cmp={k:c.compare(baselines[k],active[k]) for k in bands}
    routed_cmp={k:c.compare(baselines[k],routed_results[k]) for k in bands}
    def gate(comp):
        return all(v["lost"]==0 for v in comp.values()) and comp["novel"]["won"]>=1 and all(comp[k]["after_nll"]<=comp[k]["before_nll"] for k in ("prior","fresh"))
    model.enabled=True
    state={"parent_manifest":SOURCE,"new_adapter":d.tensor_tree(model.extra.state_dict()),"new_optimizer":d.tensor_tree(opt.state_dict()),"rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"trace":trace,"router":d.tensor_tree(router.state_dict()),"default_route":"parent_only"}
    tree,raw=g.pack(state);m=seal({"schema":"janus.intelligence.genome.architecture.v4","parent_manifest":SOURCE,"base_sha256":g.PARENT,"tree":tree,"payload_sha256":g.digest(raw),"payload_bytes":len(raw),"production_authority":False})
    g.save(out/"genome.json",canonical(m)+b"\n");g.save(out/"tensors.bin",raw)
    restored=g.unpack(m["tree"],g.read(out/"tensors.bin"));assert g.pack(restored)==(tree,raw)
    with torch.random.fork_rng(devices=[]):clone=Grow(prior)
    clone.extra.load_state_dict(restored["new_adapter"],strict=True)
    cloneopt=torch.optim.AdamW(clone.extra.parameters(),lr=.002,foreach=False,fused=False);cloneopt.load_state_dict(restored["new_optimizer"])
    assert c.td(cloneopt.state_dict())==c.td(opt.state_dict())
    readback=c.probe(model,clone,probes);assert readback["exact"]==len(probes)
    outputs={k:{"baseline":baselines[k],"active":active[k],"routed":routed_results[k],"routing":routing[k]} for k in bands}
    g.save(out/"outputs.json",canonical(outputs)+b"\n")
    r=seal({"schema":"janus.mcp.r23d.exam","run":int(os.environ["GITHUB_RUN_ID"]),"attempt":int(os.environ["GITHUB_RUN_ATTEMPT"]),"head":os.environ["WORKER_COMMIT"],"arm":a.arm,"source_manifest":SOURCE,"genome":m["sha256"],"steps":STEPS,"parent_correct":23,"new_train":len(newtrain),"replay_pool":len(replay),"calibration":router_train,"test_sizes":{k:len(v) for k,v in bands.items()},"initial":initial,"disabled":disabled,"readback":readback,"active":active_cmp,"routed":routed_cmp,"routing":{k:{x:y for x,y in v.items() if x!="probabilities"} for k,v in routing.items()},"active_gate":gate(active_cmp),"routed_gate":gate(routed_cmp),"conflicting_steps":conflicts,"projected_steps":projected,"protected_exact":True,"cpu_seconds":cpu,"fingerprint":d.fingerprint("fp64"),"outputs_sha256":g.digest(g.read(out/"outputs.json")),"production_authority":False,"gs_credit":0})
    g.save(out/"report.json",canonical(r)+b"\n");print("MCP_R23D_REPORT="+canonical(r).decode(),flush=True)
if __name__=="__main__":main()

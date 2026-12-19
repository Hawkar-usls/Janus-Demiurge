"""Reversible additive architecture growth, protected old adapter, separate AdamW."""
import argparse,copy,json,os,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research.mcp_orchestrator.r23a import diagnostic as d
from research.mcp_orchestrator.r22 import recovery_exam as e
from research.mcp_orchestrator.r23b import genome as g
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,sha,verify
from research.mcp_orchestrator.r2 import train_worker as t
ARCHIVE="b7dc03b9197a1205eab7865192f05a94dc530527"
ROOT="research/mcp_orchestrator/r23b_ledger/47659258490/1/r23b-result-2.8.0/final"
SOURCE="953bab3e549daf19b008281e6b40e3ef55f5d16929e6ff169a002a137d0a8d08"
STEPS=240
WIDTH=32
def td(x):return sha(e.tree_digest(x))
class Expanded(nn.Module):
    def __init__(self,old):
        super().__init__();self.old=old;self.enabled=True
        for p in old.parameters():p.requires_grad_(False)
        self.extra=nn.Sequential(nn.Linear(128,WIDTH),nn.Tanh(),nn.Linear(WIDTH,258)).double()
        nn.init.zeros_(self.extra[-1].weight);nn.init.zeros_(self.extra[-1].bias)
        self.old.eval()
    def train(self,mode=True):
        super().train(mode);self.old.eval();return self
    def forward(self,x,targets=None):
        hidden,base=self.old.features(x)
        z=base+self.old.adapter(hidden)
        if self.enabled:z=z+self.extra(hidden)
        return z,None if targets is None else F.cross_entropy(z.reshape(-1,z.size(-1)),targets.reshape(-1))
def compare(a,b):
    assert len(a)==len(b) and all(x["prompt"]==y["prompt"] for x,y in zip(a,b))
    return {"n":len(a),"before_correct":sum(x["correct"] for x in a),"after_correct":sum(x["correct"] for x in b),"lost":sum(x["correct"] and not y["correct"] for x,y in zip(a,b)),"won":sum(not x["correct"] and y["correct"] for x,y in zip(a,b)),"identical_raw":sum(x["raw"]==y["raw"] for x,y in zip(a,b)),"before_nll":sum(x["answer_nll"] for x in a)/len(a),"after_nll":sum(x["answer_nll"] for x in b)/len(b)}
@torch.no_grad()
def probe(old,new,rows):
    old.eval();new.eval();count=0;max_delta=0.
    for row in rows:
        x,y=t.make_batch([row],[0],True)
        a,_=old(x);b,_=new(x)
        count+=int(torch.equal(a,b));max_delta=max(max_delta,float((a-b).abs().max()))
    return {"exact":count,"n":len(rows),"max_delta":max_delta}
def export(out,state):
    tree,raw=g.pack(state)
    m=seal({"schema":"janus.intelligence.genome.architecture.v3","parent_manifest":SOURCE,"base_sha256":g.PARENT,"architecture":{"old":"linear_128_258","new":"residual_128_32_tanh_258","old_frozen":True,"default_route":"old_only"},"payload_sha256":g.digest(raw),"payload_bytes":len(raw),"tree":tree,"production_authority":False})
    g.save(out/"tensors.bin",raw);g.save(out/"genome.json",canonical(m)+b"\n")
    read=json.loads(g.read(out/"genome.json"));data=g.read(out/"tensors.bin")
    assert verify(read) and read["sha256"]==m["sha256"] and g.digest(data)==read["payload_sha256"]
    restored=g.unpack(read["tree"],data)
    assert g.pack(restored)==(tree,raw)
    return m,restored
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    d.configure("fp64")
    src=a.archive/ROOT
    state,manifest=g.import_state(src,SOURCE)
    assert state["step"]==24 and manifest["profile"]=="fp64"
    old,oldopt,rng=d.prepare("fp64")
    old.adapter.load_state_dict(state["adapter"],strict=True);oldopt.load_state_dict(state["optimizer"])
    assert td(oldopt.state_dict())==td(state["optimizer"])
    rng.setstate(state["python_rng"]);torch.set_rng_state(state["torch_rng"])
    protected={"base":e.model_digest(old.base),"adapter":td(old.adapter.state_dict()),"optimizer":td(oldopt.state_dict())}
    old.eval()
    # New initialization uses a separate RNG stream; archived RNG is restored.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202612062303);model=Expanded(old)
    assert torch.equal(torch.get_rng_state(),state["torch_rng"])
    rows=t.make_rows("train");prior=t.make_rows("test")
    fresh=t.make_fresh({r["prompt"] for r in rows+prior})
    assert len(prior)==72 and len(fresh)==96
    probes=prior+fresh
    initial=probe(old,model,probes)
    assert initial["exact"]==len(probes)
    baseline_prior=t.gen_eval(old,prior);baseline_fresh=t.gen_eval(old,fresh)
    newopt=torch.optim.AdamW(model.extra.parameters(),lr=.002,foreach=False,fused=False)
    extra_initial=td(model.extra.state_dict())
    newrng=random.Random(202612062304)
    trace=[];start=time.process_time()
    model.train()
    for step in range(1,STEPS+1):
        ids=[newrng.randrange(len(rows)) for _ in range(8)]
        x,y=t.make_batch(rows,ids,True)
        newopt.zero_grad(set_to_none=True);_,loss=model(x,y)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for p in old.parameters())
        newopt.step()
        trace.append({"step":step,"batch":sha(ids),"loss_hex":float(loss.detach()).hex()})
    cpu=time.process_time()-start
    model.eval();active_prior=t.gen_eval(model,prior);active_fresh=t.gen_eval(model,fresh)
    model.enabled=False
    disabled=probe(old,model,probes)
    disabled_prior=t.gen_eval(model,prior);disabled_fresh=t.gen_eval(model,fresh)
    assert disabled["exact"]==len(probes)
    assert disabled_prior==baseline_prior and disabled_fresh==baseline_fresh
    assert protected=={"base":e.model_digest(old.base),"adapter":td(old.adapter.state_dict()),"optimizer":td(oldopt.state_dict())}
    assert td(model.extra.state_dict())!=extra_initial
    assert e.sha256_file(e.PROMOTED)==g.PARENT
    assert g.import_state(src,SOURCE)[1]["sha256"]==SOURCE
    pcmp=compare(baseline_prior,active_prior);fcmp=compare(baseline_fresh,active_fresh)
    # Predeclared strict protection gate, not a production admission.
    functional=(pcmp["lost"]==0 and fcmp["lost"]==0 and fcmp["won"]>=1 and pcmp["after_nll"]<=pcmp["before_nll"] and fcmp["after_nll"]<=fcmp["before_nll"])
    final_state={"old":state,"new_adapter":d.tensor_tree(model.extra.state_dict()),"new_optimizer":d.tensor_tree(newopt.state_dict()),"new_python_rng":newrng.getstate(),"new_torch_rng":torch.get_rng_state(),"new_trace":trace,"new_step":STEPS,"default_route":"old_only"}
    m,recovered=export(out/"expanded",final_state)
    assert td(recovered["old"]["optimizer"])==protected["optimizer"] and td(recovered["old"]["adapter"])==protected["adapter"]
    # Reconstruct the new module and optimizer from portable bytes.
    with torch.random.fork_rng(devices=[]):clone=Expanded(old)
    clone.extra.load_state_dict(recovered["new_adapter"],strict=True)
    cloneopt=torch.optim.AdamW(clone.extra.parameters(),lr=.002,foreach=False,fused=False);cloneopt.load_state_dict(recovered["new_optimizer"])
    assert td(cloneopt.state_dict())==td(newopt.state_dict())
    model.enabled=True
    readback=probe(model,clone,probes);assert readback["exact"]==len(probes)
    # Persist per-item results, not just summary.
    results={"prior":{"baseline":baseline_prior,"active":active_prior,"disabled":disabled_prior},"fresh":{"baseline":baseline_fresh,"active":active_fresh,"disabled":disabled_fresh}}
    g.save(out/"outputs.json",canonical(results)+b"\n")
    report=seal({"schema":"janus.mcp.r23c.exam","run":int(os.environ["GITHUB_RUN_ID"]),"attempt":int(os.environ["GITHUB_RUN_ATTEMPT"]),"head":os.environ["WORKER_COMMIT"],"source_manifest":SOURCE,"expanded_manifest":m["sha256"],"source_step":24,"new_steps":STEPS,"old_trainable":0,"old_adapter_parameters":sum(p.numel() for p in old.adapter.parameters()),"new_parameters":sum(p.numel() for p in model.extra.parameters()),"old_optimizer_exact":True,"new_optimizer_readback_exact":True,"old_adapter_exact":True,"base_exact":True,"initial_function":initial,"disabled_function":disabled,"expanded_readback":readback,"prior":pcmp,"fresh":fcmp,"functional_gate":functional,"active_status":"CANDIDATE_ONLY" if functional else "HOLD","default_route":"old_only","cpu_seconds":cpu,"outputs_sha256":g.digest(g.read(out/"outputs.json")),"fingerprint":d.fingerprint("fp64"),"production_authority":False,"gs_credit":0})
    g.save(out/"report.json",canonical(report)+b"\n")
    print("MCP_R23C_REPORT="+canonical(report).decode(),flush=True)
if __name__=="__main__":main()

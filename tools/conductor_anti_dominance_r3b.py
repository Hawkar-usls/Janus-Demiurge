"""R3B: direct expected collective reward policy, actual isolated neural trajectories.
No synthetic rewards, no incumbent modification, no production scheduling authority.
"""
import copy,json,math,os,statistics,time,subprocess
from pathlib import Path
import torch
from tools import conductor_anti_dominance_r3 as a3, demiurge_population_r7 as pop, demiurge_agent_r52a as p, demiurge_agent_r53 as r, conductor_anti_dominance_r1 as sense
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
OUT=Path("runtime/adh-r3b")
DEST=Path("demiurge/conductor/state/R3B_ANTI_DOMINANCE")/a3.PREV
CAL=tuple(range(91401,91409))
TEST=(91501,91502,91503)
A,B=p.AGENTS
ALLOC=((4,20),(8,16),(12,12),(16,8),(20,4))
MODES=("EQUAL","FIXED_BEST","PILOT_GREEDY","ADAPTIVE_UCB","LEARNED")
POLICY_STEPS=120
def need(ok,msg):
    if not ok:raise ValueError(msg)
def mean(v):return statistics.mean(v)
def utility(v):return .5*mean(v)+.5*min(v)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R3B_SCOPE")
    if (DEST/"result.json").exists():
        old=pop.check(pop.read(DEST/"result.json"));print("R3B_ALREADY_EXAMINED",old["sha256"]);return
    prev=pop.check(pop.read(a3.DEST/"result.json"));prevplan=pop.check(pop.read(a3.DEST/"plan.json"))
    need(prev["plan"]==prevplan["sha256"] and prev["r2b"]==a3.PREV and prev["new_agent_updates"]==192 and prev["screen"] in ("PASS","FAIL") and prevplan["parent"]==a3.PARENT,"R3B_PREDECESSOR")
    head=pop.head();need(head["sha256"]==a3.PARENT,"R3B_PARENT")
    pop.c.configure();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R3B_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"R3B_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};streams={};probes={};rewards={};base={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent")
        parent,m,state=pop.unpack(pop.ROOT,entry,root)
        need(sum(v.numel() for v in parent.parameters())==446208,"R3B_PARAMS")
        parents[a]=(parent,entry,m,state,root)
        s=datasets[a][0][0];i=int(s.numel()*.6);j=int(s.numel()*.8)
        streams[a]=s[:i];probes[a]=s[i:j];rewards[a]=s[j:]
        need(min(v[a].numel() for v in (streams,probes,rewards))>parent.config.context_length+2,"R3B_STREAM")
    def banks(seed):
        return {a:[n.batch_from(streams[a],12,parents[a][0].config.context_length,g) for g in [torch.Generator().manual_seed(seed+1)] for _ in range(20)] for a in p.AGENTS}
    def init(seed):
        state={}
        for a in p.AGENTS:
            parent,entry,m,st,root=parents[a];n.seed_everything(seed);child=copy.deepcopy(parent).train()
            opt=torch.optim.AdamW(child.parameters(),lr=st["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            g=torch.Generator().manual_seed(seed)
            need(pop.c.inherit_optimizer(root,m["identity"],m["sha256"],child,opt,g,alpha=1.,beta=1.)==36,"R3B_INHERIT")
            opt.param_groups[0]["lr"]=a3.LR
            state[a]={"model":child,"opt":opt,"trace":[],"train_cpu":0.,"probe_cpu":0.,"marginal":[],"last":None}
        return state
    def step(state,a,bank,seed,count):
        row=state[a];model=row["model"];model.train();t=time.process_time()
        for _ in range(count):
            i=len(row["trace"]);n.seed_everything(seed+100+i)
            x,y=bank[a][i];logits,loss=model(x,y);v=n.maat_guarded_step(model,row["opt"],logits,loss,i+1)
            row["trace"].append({"step":i+1,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":v.hex()})
        row["train_cpu"]+=time.process_time()-t
    def probe(state,a,seed,count):
        row=state[a];t=time.process_time()
        value=n.eval_loss(row["model"],probes[a],4,8,seed+99)
        row["probe_cpu"]+=time.process_time()-t
        need(math.isfinite(value) and value>0,"R3B_PROBE")
        if count:row["marginal"].append((row["last"]-value)/row["last"]/count)
        row["last"]=value
        return value
    def first(state,bank,seed):
        before={a:probe(state,a,seed,0) for a in p.AGENTS}
        for a in p.AGENTS:step(state,a,bank,seed,4);probe(state,a,seed,4)
        return [before[A],before[B],state[A]["marginal"][0],state[B]["marginal"][0],*[mean([float.fromhex(z["loss_hex"]) for z in state[a]["trace"]]) for a in p.AGENTS]]
    def reward(state,a,seed):
        v=n.eval_loss(state[a]["model"],rewards[a],8,8,seed+199)
        need(math.isfinite(v) and v>0,"R3B_REWARD")
        return v
    cal=[]
    for seed in CAL:
        state=init(seed);bank=banks(seed)
        start={a:reward(state,a,seed) for a in p.AGENTS};x=first(state,bank,seed)
        gains={a:{} for a in p.AGENTS}
        for a in p.AGENTS:
            for k in range(4,21,4):
                if k>4:step(state,a,bank,seed,4)
                gains[a][str(k)]=(start[a]-reward(state,a,seed))/start[a]
            need(all(v["step"].item()==56 for v in state[a]["opt"].state.values()),"R3B_CAL_STEPS")
        u=[utility([gains[A][str(i)],gains[B][str(j)]]) for i,j in ALLOC]
        cal.append({"seed":seed,"x":x,"utilities":u,"gains":gains,"traces":{a:state[a]["trace"] for a in p.AGENTS},"train_cpu_seconds":sum(state[a]["train_cpu"] for a in p.AGENTS)})
        print("R3B_CALIBRATION",seed,json.dumps(u),flush=True)
    # Prefix reuse: each independent lineage is actually trained once to 20.
    # Utilities combine measured snapshots; valid only with no cross-agent interaction.
    X=torch.tensor([z["x"] for z in cal],dtype=torch.float64)
    U=torch.tensor([z["utilities"] for z in cal],dtype=torch.float64)
    xm=X.mean(0);xs=X.std(0,unbiased=False).clamp_min(1e-10)
    X=(X-xm)/xs
    advantage=U-U.mean(1,keepdim=True);scale=advantage.abs().max().clamp_min(1e-10)
    need(float(advantage.abs().max())>0,"R3B_NO_REWARD_VARIATION")
    torch.manual_seed(91499);policy=torch.nn.Sequential(torch.nn.Linear(6,8),torch.nn.Tanh(),torch.nn.Linear(8,5)).double()
    opt=torch.optim.AdamW(policy.parameters(),lr=.01,weight_decay=.01)
    initial=[v.detach().clone() for v in policy.parameters()];losses=[]
    for _ in range(POLICY_STEPS):
        opt.zero_grad(set_to_none=True);logp=torch.log_softmax(policy(X),dim=1);pr=logp.exp()
        # Optimize expected realized utility, not regression error.
        loss=-(pr*advantage/scale).sum(1).mean()+.01*(pr*logp).sum(1).mean()
        need(torch.isfinite(loss).item(),"R3B_POLICY_LOSS");loss.backward()
        need(all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in policy.parameters()),"R3B_POLICY_GRAD")
        opt.step();losses.append(float(loss.detach()))
    need(any(not torch.equal(a,b) for a,b in zip(initial,policy.parameters())),"R3B_POLICY_CHANGE")
    fixed=int(U.mean(0).argmax())
    artifact=seal({"schema":"janus.adh.r3b.policy.v1","predecessor":prev["sha256"],"calibration":cal,"weights":{k:v.detach().tolist() for k,v in policy.state_dict().items()},"normalization":{"mean":xm.tolist(),"std":xs.tolist()},"reward_scale":float(scale),"fixed_best":fixed,"allocations":[list(v) for v in ALLOC],"policy_updates":len(losses),"loss_first":losses[0],"loss_last":losses[-1],"authority":False})
    pop.write(OUT/"policy.json",artifact);print("R3B_POLICY_FROZEN",artifact["sha256"],flush=True)
    # Final protected holdouts are not consulted until policy weights are frozen.
    base={a:r.evaluate(parents[a][0],datasets,anchor) for a in p.AGENTS}
    results={};plans=[]
    for seed in TEST:
        bank=banks(seed);results[str(seed)]={}
        for mode in MODES:
            state=init(seed);x=first(state,bank,seed)
            with torch.no_grad():
                probs=torch.softmax(policy((torch.tensor(x,dtype=torch.float64)-xm)/xs),dim=0).tolist()
            initial_gains={a:state[a]["marginal"][0] for a in p.AGENTS}
            choice={"EQUAL":2,"FIXED_BEST":fixed,"PILOT_GREEDY":4 if initial_gains[A]>=initial_gains[B] else 0,"LEARNED":max(range(5),key=lambda i:probs[i]),"ADAPTIVE_UCB":None}[mode]
            frozen=seal({"seed":seed,"mode":mode,"policy":artifact["sha256"],"x":x,"probabilities":probs,"choice":choice,"early_traces":{a:state[a]["trace"][:] for a in p.AGENTS},"batch_hashes":{a:[pop.c.batch_digest(*xy) for xy in bank[a]] for a in p.AGENTS},"authority":False})
            pop.write(OUT/f"plan-{seed}-{mode}.json",frozen);print("R3B_PRE_CONTINUATION",frozen["sha256"],flush=True);plans.append(frozen)
            decisions=[]
            for b in range(4):
                if choice is None:
                    scores={a:mean(state[a]["marginal"])+max(1e-6,max(abs(v) for v in initial_gains.values()))*math.sqrt(math.log(3+b)/len(state[a]["marginal"])) for a in p.AGENTS}
                    a=max(p.AGENTS,key=lambda k:scores[k])
                else:
                    remaining={a:ALLOC[choice][i]-len(state[a]["trace"]) for i,a in enumerate(p.AGENTS)}
                    a=max(p.AGENTS,key=lambda k:remaining[k])
                    scores=None
                decisions.append({"block":b,"chosen":a,"scores":scores})
                step(state,a,bank,seed,4)
                if choice is None:probe(state,a,seed,4)
            rows={}
            for a in p.AGENTS:
                v=state[a];count=len(v["trace"]);peer=next(k for k in p.AGENTS if k!=a)
                after=r.evaluate(v["model"],datasets,anchor);old=base[a]
                gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=old[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=old["anchor"])
                need(all(z["step"].item()==36+count for z in v["opt"].state.values()),"R3B_OPTIMIZER")
                tensor=r.tensors(v["model"]);need(tensor!=parents[a][1]["tensor_sha256"],"R3B_TENSOR")
                rows[a]={"updates":count,"trace":v["trace"],"tensor":tensor,"before":old,"after":after,"own_gain":(old[a]-after[a])/old[a],"local_gate":bool(gate["promote"] and after[peer]<=old[peer]*1.0005),"train_cpu":v["train_cpu"],"probe_cpu":v["probe_cpu"]}
            need(sum(v["updates"] for v in rows.values())==24 and all(v["updates"]>=4 for v in rows.values()),"R3B_BUDGET")
            gains=[v["own_gain"] for v in rows.values()]
            results[str(seed)][mode]={"plan":frozen["sha256"],"agents":rows,"decisions":decisions,"utility":utility(gains),"collective_gain":mean(gains),"minimum_gain":min(gains),"local_pass":sum(v["local_gate"] for v in rows.values()),"hhi":sense.concentration({a:v["updates"] for a,v in rows.items()})["hhi"],"cpu":sum(v["train_cpu"]+v["probe_cpu"] for v in rows.values())}
    metrics={k:{"utility":mean([v[k]["utility"] for v in results.values()]),"collective_gain":mean([v[k]["collective_gain"] for v in results.values()]),"worst_gain":min(v[k]["minimum_gain"] for v in results.values()),"local_pass":sum(v[k]["local_pass"] for v in results.values()),"mean_hhi":mean([v[k]["hhi"] for v in results.values()]),"cpu":sum(v[k]["cpu"] for v in results.values())} for k in MODES}
    passed=all(v["LEARNED"]["utility"]>max(v[k]["utility"] for k in MODES if k!="LEARNED") and v["LEARNED"]["collective_gain"]>=v["EQUAL"]["collective_gain"] and v["LEARNED"]["minimum_gain"]>=v["EQUAL"]["minimum_gain"] and v["LEARNED"]["local_pass"]==2 for v in results.values())
    cal_updates=sum(len(t) for z in cal for t in z["traces"].values());exam_updates=sum(a["updates"] for v in results.values() for m in v.values() for a in m["agents"].values())
    need(cal_updates==320 and exam_updates==360 and pop.head()["sha256"]==a3.PARENT,"R3B_ACCOUNTING")
    report=seal({"schema":"janus.adh.r3b.result.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"r3a":prev["sha256"],"r3a_screen":prev["screen"],"policy":artifact["sha256"],"calibration_agent_updates":cal_updates,"exam_agent_updates":exam_updates,"policy_updates":len(losses),"policy_parameters":sum(v.numel() for v in policy.parameters()),"results":results,"metrics":metrics,"screen":"PASS" if passed else "FAIL","authority":False,"production_promotion":False,"independent_ego":False,"gs_delta":0,"limits":["eight calibration seeds and three exam seeds, only two lineages and same historical corpora","reward and probe are disjoint token slices of prior training streams, not new knowledge corpora","calibration uses actual independent agent prefix snapshots, not separate runs of all joint allocations","learned policy picks one fixed allocation after pilot; UCB adapts over four-step blocks","equal gradient budget, not equal CPU; CPU excludes final exam and calibration evaluation","frozen plan is same-job evidence, not independently timestamped","no candidate weight archive, no incumbent or production scheduling changes"]})
    DEST.mkdir(parents=True,exist_ok=False)
    pop.write(DEST/"policy.json",artifact);pop.write(DEST/"plans.json",plans);pop.write(DEST/"result.json",report)
    print("R3B_RESULT",report["sha256"],json.dumps(metrics),flush=True)
if __name__=="__main__":main()

"""R3C: learned two-stage future utility under an actual curriculum shift.
Bounded open-loop schedule experiment, never a production allocator.
"""
import copy,math,os,statistics,time,subprocess,json
from pathlib import Path
import torch
from tools import conductor_anti_dominance_r3 as a3, conductor_anti_dominance_r3b as b3
from tools import demiurge_population_r7 as pop, demiurge_agent_r52a as p, demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
A,B=p.AGENTS
OUT=Path("runtime/adh-r3c")
DEST=Path("demiurge/conductor/state/R3C_ANTI_DOMINANCE")/a3.PREV
ALLOC=((2,6),(4,4),(6,2))
PATHS=tuple((i,j) for i in range(3) for j in range(3))
CAL=(91601,91602,91603,91604)
TEST=(91701,91702,91703)
MODES=("EQUAL","FIXED_FUTURE","MYOPIC","LEARNED_FUTURE")
GAMMA=.9
POLICY_STEPS=120
def need(ok,msg):
    if not ok:raise ValueError(msg)
def mean(v):return statistics.mean(v)
def utility(v):return .5*mean(v)+.5*min(v)
def objective(first,last):return first+GAMMA*(last-first)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R3C_SCOPE")
    if (DEST/"result.json").exists():
        old=pop.check(pop.read(DEST/"result.json"));print("R3C_ALREADY_EXAMINED",old["sha256"]);return
    prev=pop.check(pop.read(b3.DEST/"result.json"));policy=pop.check(pop.read(b3.DEST/"policy.json"));r3a=pop.check(pop.read(a3.DEST/"result.json"))
    need(prev["policy"]==policy["sha256"] and prev["r3a"]==r3a["sha256"] and policy["predecessor"]==r3a["sha256"] and prev["calibration_agent_updates"]==320 and prev["exam_agent_updates"]==360 and prev["policy_updates"]==120 and prev["screen"] in ("PASS","FAIL"),"R3C_PREDECESSOR")
    head=pop.head();need(head["sha256"]==a3.PARENT,"R3C_PARENT")
    pop.c.configure();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R3C_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"R3C_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};streams={};probes={};rewards={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent")
        model,m,state=pop.unpack(pop.ROOT,entry,root)
        need(sum(v.numel() for v in model.parameters())==446208,"R3C_PARAMS")
        parents[a]=(model,entry,m,state,root)
        s=datasets[a][0][0];i=int(s.numel()*.3);j=int(s.numel()*.6);k=int(s.numel()*.8)
        streams[a]=(s[:i],s[i:j]);probes[a]=s[j:k];rewards[a]=s[k:]
        need(min(v.numel() for v in (*streams[a],probes[a],rewards[a]))>model.config.context_length+2,"R3C_STREAM")
    def bank(seed):
        return {a:[[n.batch_from(s,12,parents[a][0].config.context_length,g) for g in [torch.Generator().manual_seed(seed+1+phase*1000)] for _ in range(6)] for phase,s in enumerate(streams[a])] for a in p.AGENTS}
    def init(seed):
        out={}
        for a in p.AGENTS:
            model,entry,m,state,root=parents[a];n.seed_everything(seed);child=copy.deepcopy(model).train()
            opt=torch.optim.AdamW(child.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            g=torch.Generator().manual_seed(seed)
            need(pop.c.inherit_optimizer(root,m["identity"],m["sha256"],child,opt,g,alpha=1.,beta=1.)==36,"R3C_INHERIT")
            opt.param_groups[0]["lr"]=a3.LR
            out[a]={"model":child,"opt":opt,"trace":[],"counts":[0,0],"cpu":0.}
        return out
    def steps(st,a,bs,seed,phase,count):
        row=st[a];row["model"].train();t=time.process_time()
        for _ in range(count):
            j=row["counts"][phase];n.seed_everything(seed+100+phase*1000+j)
            x,y=bs[a][phase][j];logits,loss=row["model"](x,y)
            value=n.maat_guarded_step(row["model"],row["opt"],logits,loss,len(row["trace"])+1)
            row["trace"].append({"phase":phase+1,"step":j+1,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":value.hex()});row["counts"][phase]+=1
        row["cpu"]+=time.process_time()-t
    def probe(st,a,seed):
        v=n.eval_loss(st[a]["model"],probes[a],4,8,seed+99);need(math.isfinite(v) and v>0,"R3C_PROBE");return v
    def reward(st,a,seed):
        v=n.eval_loss(st[a]["model"],rewards[a],8,8,seed+199);need(math.isfinite(v) and v>0,"R3C_REWARD");return v
    def first(st,bs,seed):
        before={a:probe(st,a,seed) for a in p.AGENTS}
        for a in p.AGENTS:steps(st,a,bs,seed,0,2)
        after={a:probe(st,a,seed) for a in p.AGENTS}
        return [before[A],before[B],(before[A]-after[A])/before[A],(before[B]-after[B])/before[B],*[mean([float.fromhex(z["loss_hex"]) for z in st[a]["trace"]]) for a in p.AGENTS]]
    def advance(st,bs,seed,phase,choice):
        for i,a in enumerate(p.AGENTS):
            need(st[a]["counts"][phase]<=ALLOC[choice][i],"R3C_ALLOCATION")
            steps(st,a,bs,seed,phase,ALLOC[choice][i]-st[a]["counts"][phase])
        need(sum(v["counts"][phase] for v in st.values())==8,"R3C_PHASE_BUDGET")
    def finish(st):
        out={}
        for a,v in st.items():
            count=sum(v["counts"]);need(all(z["step"].item()==36+count for z in v["opt"].state.values()),"R3C_OPTIMIZER")
            tensor=r.tensors(v["model"]);need(tensor!=parents[a][1]["tensor_sha256"],"R3C_TENSOR")
            out[a]={"counts":v["counts"],"updates":count,"trace":v["trace"],"tensor":tensor,"parent":parents[a][1]["tensor_sha256"],"train_cpu_seconds":v["cpu"]}
        need(sum(v["updates"] for v in out.values())==16,"R3C_BUDGET");return out
    calibration=[]
    for seed in CAL:
        bs=bank(seed);rows=[];features=None
        for i,j in PATHS:
            st=init(seed);start={a:reward(st,a,seed) for a in p.AGENTS};x=first(st,bs,seed)
            if features is None:features=x
            else:need(max(abs(u-v) for u,v in zip(features,x))<1e-9,"R3C_MATCHED_PILOT")
            advance(st,bs,seed,0,i);g1=[(start[a]-reward(st,a,seed))/start[a] for a in p.AGENTS]
            advance(st,bs,seed,1,j);g2=[(start[a]-reward(st,a,seed))/start[a] for a in p.AGENTS]
            rows.append({"path":[i,j],"first":utility(g1),"last":utility(g2),"value":objective(utility(g1),utility(g2)),"agents":finish(st)})
        calibration.append({"seed":seed,"x":features,"paths":rows})
        print("R3C_CAL",seed,json.dumps([v["value"] for v in rows]),flush=True)
    X=torch.tensor([v["x"] for v in calibration],dtype=torch.float64);xm=X.mean(0);xs=X.std(0,unbiased=False).clamp_min(1e-10);X=(X-xm)/xs
    future=torch.tensor([[v["value"] for v in z["paths"]] for z in calibration],dtype=torch.float64)
    immediate=torch.tensor([[z["paths"][i*3]["first"] for i in range(3)] for z in calibration],dtype=torch.float64)
    def fit(U,seed):
        advantage=U-U.mean(1,keepdim=True);scale=advantage.abs().max()
        need(float(scale)>0,"R3C_REWARD_VARIATION")
        torch.manual_seed(seed);net=torch.nn.Sequential(torch.nn.Linear(6,8),torch.nn.Tanh(),torch.nn.Linear(8,U.shape[1])).double()
        opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01);initial=[v.detach().clone() for v in net.parameters()];losses=[]
        for _ in range(POLICY_STEPS):
            opt.zero_grad(set_to_none=True);logp=torch.log_softmax(net(X),dim=1);pr=logp.exp()
            loss=-(pr*advantage/scale).sum(1).mean()+.01*(pr*logp).sum(1).mean()
            need(torch.isfinite(loss).item(),"R3C_POLICY_LOSS");loss.backward()
            need(all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in net.parameters()),"R3C_POLICY_GRAD")
            opt.step();losses.append(float(loss.detach()))
        need(any(not torch.equal(a,b) for a,b in zip(initial,net.parameters())),"R3C_POLICY_CHANGE")
        return net,{"weights":{k:v.detach().tolist() for k,v in net.state_dict().items()},"updates":len(losses),"parameters":sum(v.numel() for v in net.parameters()),"loss_first":losses[0],"loss_last":losses[-1]}
    long,lw=fit(future,91699);short,sw=fit(immediate,91699)
    fixed=int(future.mean(0).argmax());tails=[int(future.mean(0)[i*3:i*3+3].argmax()) for i in range(3)]
    artifact=seal({"schema":"janus.adh.r3c.policy.v1","predecessor":prev["sha256"],"gamma":GAMMA,"calibration":calibration,"future":lw,"myopic":sw,"normalization":{"mean":xm.tolist(),"std":xs.tolist()},"fixed":fixed,"myopic_tails":tails,"allocations":[list(v) for v in ALLOC],"authority":False})
    pop.write(OUT/"policy.json",artifact);print("R3C_POLICY_FROZEN",artifact["sha256"],flush=True)
    base={a:r.evaluate(parents[a][0],datasets,anchor) for a in p.AGENTS}
    def assess(st):
        return {a:r.evaluate(st[a]["model"],datasets,anchor) for a in p.AGENTS}
    def gains(after):
        return [(base[a][a]-after[a][a])/base[a][a] for a in p.AGENTS]
    results={};plans=[]
    for seed in TEST:
        bs=bank(seed);results[str(seed)]={}
        for mode in MODES:
            st=init(seed);x=first(st,bs,seed)
            with torch.no_grad():
                xx=(torch.tensor(x,dtype=torch.float64)-xm)/xs
                lp=torch.softmax(long(xx),dim=0).tolist();sp=torch.softmax(short(xx),dim=0).tolist()
            i=max(range(3),key=lambda k:sp[k]);choice={"EQUAL":(1,1),"FIXED_FUTURE":PATHS[fixed],"MYOPIC":(i,tails[i]),"LEARNED_FUTURE":PATHS[max(range(9),key=lambda k:lp[k])]}[mode]
            plan=seal({"seed":seed,"mode":mode,"policy":artifact["sha256"],"x":x,"future_probabilities":lp,"myopic_probabilities":sp,"choice":list(choice),"early_traces":{a:st[a]["trace"][:] for a in p.AGENTS},"batch_hashes":{a:[[pop.c.batch_digest(*xy) for xy in v] for v in bs[a]] for a in p.AGENTS},"authority":False})
            pop.write(OUT/f"plan-{seed}-{mode}.json",plan);plans.append(plan);print("R3C_PRE_CONTINUATION",plan["sha256"],flush=True)
            advance(st,bs,seed,0,choice[0]);after1=assess(st)
            advance(st,bs,seed,1,choice[1]);after2=assess(st);rows=finish(st)
            for a in p.AGENTS:
                peer=next(k for k in p.AGENTS if k!=a);old=base[a];new=after2[a]
                gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
                rows[a].update({"before":old,"after_phase1":after1[a],"after_phase2":new,"local_gate":bool(gate["promote"] and new[peer]<=old[peer]*1.0005)})
            g1=gains(after1);g2=gains(after2);u1=utility(g1);u2=utility(g2)
            results[str(seed)][mode]={"plan":plan["sha256"],"agents":rows,"first":u1,"last":u2,"value":objective(u1,u2),"collective_final":mean(g2),"min_final":min(g2),"local_pass":sum(v["local_gate"] for v in rows.values()),"train_cpu_seconds":sum(v["train_cpu_seconds"] for v in rows.values())}
    metrics={m:{"future_value":mean([z[m]["value"] for z in results.values()]),"first_utility":mean([z[m]["first"] for z in results.values()]),"final_utility":mean([z[m]["last"] for z in results.values()]),"minimum_final_gain":min(z[m]["min_final"] for z in results.values()),"local_pass":sum(z[m]["local_pass"] for z in results.values()),"train_cpu_seconds":sum(z[m]["train_cpu_seconds"] for z in results.values())} for m in MODES}
    passed=all(z["LEARNED_FUTURE"]["value"]>max(z[m]["value"] for m in MODES if m!="LEARNED_FUTURE") and z["LEARNED_FUTURE"]["min_final"]>=z["EQUAL"]["min_final"] and z["LEARNED_FUTURE"]["collective_final"]>=z["EQUAL"]["collective_final"] and z["LEARNED_FUTURE"]["local_pass"]==2 for z in results.values())
    cu=sum(v["updates"] for z in calibration for row in z["paths"] for v in row["agents"].values());eu=sum(v["updates"] for z in results.values() for row in z.values() for v in row["agents"].values())
    need(cu==576 and eu==192 and pop.head()["sha256"]==a3.PARENT,"R3C_ACCOUNTING")
    report=seal({"schema":"janus.adh.r3c.result.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"r3b":prev["sha256"],"r3b_screen":prev["screen"],"policy":artifact["sha256"],"gamma":GAMMA,"calibration_agent_updates":cu,"exam_agent_updates":eu,"policy_updates":lw["updates"]+sw["updates"],"metrics":metrics,"results":results,"screen":"PASS" if passed else "FAIL","authority":False,"production_promotion":False,"independent_ego":False,"gs_delta":0,"limits":["two-stage open-loop choice, not online multicycle control","two historical lineages, four calibration and three exam seeds","actual disjoint training slices create curriculum shift, not unseen corpora","equal gradient budget; CPU only gradient loop, no overall savings claim","myopic first action is learned with best calibration tail; no prediction of phase2 outcomes on exam","same-job frozen plans, no independent timestamp or EGO","no candidate weight archive or incumbent promotion"]})
    DEST.mkdir(parents=True,exist_ok=False)
    pop.write(DEST/"policy.json",artifact);pop.write(DEST/"plans.json",plans);pop.write(DEST/"result.json",report)
    print("R3C_RESULT",report["sha256"],json.dumps(metrics),flush=True)
if __name__=="__main__":main()

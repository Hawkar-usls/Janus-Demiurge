"""R3A: actual equal-update allocation among isolated descendants, no production authority."""
import copy, json, math, os, statistics, time, subprocess
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop, demiurge_agent_r52a as p, demiurge_agent_r53 as r, conductor_anti_dominance_r1 as sense
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal, verified
SOURCE="fe3ff55290a2c17bb1418a1632ba6d4e9e6de3335195e84998a996fb40ee7291"
PREV="f0a04b1bad845e4883eeae598bb3f8de1f2d2b3a6b300e99a1ef314f7a5f62a5"
PARENT="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
OUT=Path("runtime/adh-r3")
DEST=Path("demiurge/conductor/state/R3_ANTI_DOMINANCE")/PREV
MODES=("EQUAL","HISTORICAL_WINNER","PILOT_GREEDY","ADAPTIVE_UCB")
SEEDS=(91301,91302)
BUDGET=24
PILOT=4
LR=1.5e-5
def need(ok,msg):
    if not ok:raise ValueError(msg)
def avg(v):return statistics.mean(v)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R3_SCOPE")
    if (DEST/"result.json").exists():
        old=pop.check(pop.read(DEST/"result.json"));print("R3_ALREADY_EXAMINED",old["sha256"]);return
    prev=pop.check(pop.read(Path("demiurge/conductor/state/R2B_ANTI_DOMINANCE")/SOURCE/"result.json"))
    need(prev["sha256"]==PREV and prev["agent_updates"]==160 and prev["screen"]=="FAIL","R3_PREDECESSOR")
    head=pop.head();need(head["sha256"]==PARENT,"R3_PARENT")
    history=pop.history(head);need(len(history)==3,"R3_HISTORY")
    pop.c.configure();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R3_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"R3_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};base={};streams={};probes={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent")
        parent,m,state=pop.unpack(pop.ROOT,entry,root)
        need(sum(v.numel() for v in parent.parameters())==446208,"R3_PARAMS")
        parents[a]=(parent,entry,m,state,root);base[a]=r.evaluate(parent,datasets,anchor)
        s=datasets[a][0][0];cut=int(s.numel()*.8)
        streams[a]=s[:cut];probes[a]=s[cut:]
        need(min(streams[a].numel(),probes[a].numel())>parent.config.context_length+2,"R3_PROBE")
    historical={a:avg([(v["agents"][a]["before"][a]-v["agents"][a]["after"][a])/v["agents"][a]["before"][a] for v in history]) for a in p.AGENTS}
    leader=max(p.AGENTS,key=lambda a:historical[a])
    banks={}
    for seed in SEEDS:
        banks[seed]={}
        for a in p.AGENTS:
            g=torch.Generator().manual_seed(seed+1);ctx=parents[a][0].config.context_length
            banks[seed][a]=[n.batch_from(streams[a],12,ctx,g) for _ in range(BUDGET- PILOT)]
    plan=seal({"schema":"janus.adh.r3a.plan.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"parent":PARENT,"r2b":PREV,"modes":list(MODES),"seeds":list(SEEDS),"budget_updates_per_arm":BUDGET,"minimum_updates_per_agent":PILOT,"block":2,"historical_scores":historical,"historical_leader":leader,"selection_probe":"last 20 percent of original training stream, never used for R3 gradient updates; not independent historical holdout","batch_hashes":{str(seed):{a:[pop.c.batch_digest(*xy) for xy in banks[seed][a]] for a in p.AGENTS} for seed in SEEDS},"authority":False})
    pop.write(OUT/"plan.json",plan);print("R3_PLAN",plan["sha256"],flush=True)
    results={}
    for seed in SEEDS:
        results[str(seed)]={}
        for mode in MODES:
            models={};opts={};traces={a:[] for a in p.AGENTS};cpu={a:0. for a in p.AGENTS};last={};gains={a:[] for a in p.AGENTS};decisions=[];probe_cpu=0.
            for a in p.AGENTS:
                parent,entry,m,state,root=parents[a];n.seed_everything(seed);child=copy.deepcopy(parent).train();models[a]=child
                opt=torch.optim.AdamW(child.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
                g=torch.Generator().manual_seed(seed)
                need(pop.c.inherit_optimizer(root,m["identity"],m["sha256"],child,opt,g,alpha=1.,beta=1.)==36,"R3_INHERIT")
                opt.param_groups[0]["lr"]=LR;opts[a]=opt
                t=time.process_time();last[a]=n.eval_loss(child,probes[a],4,8,seed+99);probe_cpu+=time.process_time()-t
            def step(a,count):
                t=time.process_time();child=models[a];child.train()
                for _ in range(count):
                    i=len(traces[a]);n.seed_everything(seed+100+i)
                    x,y=banks[seed][a][i];logits,loss=child(x,y);value=n.maat_guarded_step(child,opts[a],logits,loss,i+1)
                    traces[a].append({"step":i+1,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":value.hex()})
                cpu[a]+=time.process_time()-t
            def measure(a,count):
                nonlocal probe_cpu
                t=time.process_time();now=n.eval_loss(models[a],probes[a],4,8,seed+99);probe_cpu+=time.process_time()-t
                need(math.isfinite(now) and now>0 and last[a]>0,"R3_PROBE_VALUE")
                g=(last[a]-now)/last[a]/count;gains[a].append(g);last[a]=now
            for a in p.AGENTS:step(a,PILOT);measure(a,PILOT)
            initial={a:gains[a][0] for a in p.AGENTS}
            for b in range((BUDGET-2*PILOT)//2):
                scores={a:avg(gains[a])+max(1e-6,max(abs(x) for x in initial.values()))*math.sqrt(math.log(3+b)/len(gains[a])) for a in p.AGENTS}
                if mode=="EQUAL":chosen=min(p.AGENTS,key=lambda a:len(traces[a]))
                elif mode=="HISTORICAL_WINNER":chosen=leader
                elif mode=="PILOT_GREEDY":chosen=max(p.AGENTS,key=lambda a:initial[a])
                else:chosen=max(p.AGENTS,key=lambda a:scores[a])
                decisions.append({"block":b,"chosen":chosen,"counts_before":{a:len(traces[a]) for a in p.AGENTS},"scores":scores,"last_probe":dict(last)})
                step(chosen,2);measure(chosen,2)
            rows={}
            for a in p.AGENTS:
                child=models[a];peer=next(k for k in p.AGENTS if k!=a);after=r.evaluate(child,datasets,anchor);old=base[a]
                gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=old[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=old["anchor"])
                count=len(traces[a]);need(all(v["step"].item()==36+count for v in opts[a].state.values()),"R3_OPTIMIZER")
                tensor=r.tensors(child);need(tensor!=parents[a][1]["tensor_sha256"],"R3_TENSOR")
                rows[a]={"updates":count,"trace":traces[a],"tensor_sha256":tensor,"parent_tensor":parents[a][1]["tensor_sha256"],"before":old,"after":after,"own_gain":(old[a]-after[a])/old[a],"peer_gain":(old[peer]-after[peer])/old[peer],"anchor_gain":(old["anchor"]-after["anchor"])/old["anchor"],"local_gate":bool(gate["promote"] and after[peer]<=old[peer]*1.0005),"cpu_seconds":cpu[a],"probe_marginal_gains":gains[a]}
            need(sum(v["updates"] for v in rows.values())==BUDGET and all(v["updates"]>=PILOT for v in rows.values()),"R3_BUDGET")
            result={"agents":rows,"decisions":decisions,"collective_gain":avg([v["own_gain"] for v in rows.values()]),"minimum_agent_gain":min(v["own_gain"] for v in rows.values()),"local_pass":sum(v["local_gate"] for v in rows.values()),"update_concentration":sense.concentration({a:v["updates"] for a,v in rows.items()}),"cpu_concentration":sense.concentration(cpu),"train_cpu_seconds":sum(cpu.values()),"probe_cpu_seconds":probe_cpu}
            results[str(seed)][mode]=result;print("R3_ARM",seed,mode,json.dumps({k:v for k,v in result.items() if k not in ("agents","decisions")}),flush=True)
    metrics={mode:{"collective_gain":avg([v[mode]["collective_gain"] for v in results.values()]),"worst_agent_gain":min(v[mode]["minimum_agent_gain"] for v in results.values()),"local_pass":sum(v[mode]["local_pass"] for v in results.values()),"mean_hhi":avg([v[mode]["update_concentration"]["hhi"] for v in results.values()]),"total_cpu_seconds":sum(v[mode]["train_cpu_seconds"]+v[mode]["probe_cpu_seconds"] for v in results.values())} for mode in MODES}
    adaptive=metrics["ADAPTIVE_UCB"]
    passed=all(v["ADAPTIVE_UCB"]["collective_gain"]>max(v[k]["collective_gain"] for k in MODES if k!="ADAPTIVE_UCB") and v["ADAPTIVE_UCB"]["minimum_agent_gain"]>=v["EQUAL"]["minimum_agent_gain"] and v["ADAPTIVE_UCB"]["local_pass"]==2 for v in results.values())
    updates=sum(z["updates"] for row in results.values() for v in row.values() for z in v["agents"].values())
    need(updates==192 and pop.head()["sha256"]==PARENT,"R3_ACCOUNTING")
    report=seal({"schema":"janus.adh.r3a.result.v1","run":plan["run"],"plan":plan["sha256"],"r2b":PREV,"results":results,"metrics":metrics,"new_agent_updates":updates,"screen":"PASS" if passed else "FAIL","authority":False,"production_promotion":False,"independent_ego":False,"gs_delta":0,"limits":["two existing research lineages, two seeds, same historical heldout corpora","equal gradient update count, not identical CPU seconds; measured CPU and probe overhead reported","UCB is non-neural heuristic, not the failed R2 predictor or proof of intelligence","actual allocation inside isolated research candidates only, no live incumbent allocation","no candidate weights archived, no capability admission or independent EGO"]})
    DEST.mkdir(parents=True,exist_ok=False);pop.write(DEST/"plan.json",plan);pop.write(DEST/"result.json",report)
    print("R3_RESULT",report["sha256"],json.dumps(metrics),flush=True)
if __name__=="__main__":main()

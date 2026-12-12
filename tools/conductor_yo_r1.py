"""YO R1: phase-guided cooperation of the original G3 neural lineages.
Bounded paired live CONDUCTOR research; no working-pointer or authority changes.
Phase is a logical learning clock, not a physical oscillation measurement.
"""
import copy,gzip,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r,conductor_agent_causal_symbiosis_r54c as sym
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
A,B=p.AGENTS
OUT=Path("runtime/yo-r1")
DEST=Path("janus_model/state/population-yo-r1")
STEPS=12
SEED=91201
LR=1.5e-5
MODES=("FIXED","YO")
BUDGET=3
K=.20
def need(ok,msg):
    if not ok:raise ValueError(msg)
def phase_gap(x,y):return math.atan2(math.sin(x-y),math.cos(x-y))
def phase_step(phases,omega,coupling):
    return {a:(phases[a]+omega[a]+coupling*sum(math.sin(phases[b]-phases[a]) for b in phases)/len(phases))%(2*math.pi) for a in phases}
def order(phases):
    return math.hypot(sum(math.cos(x) for x in phases.values()),sum(math.sin(x) for x in phases.values()))/len(phases)
def scope():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","YO_SCOPE")
def main():
    scope()
    head=pop.head();need(head and head["cycle"]==3,"YO_PARENT")
    if (DEST/head["sha256"]/"result.json").exists():print("YO_HOLD_ALREADY_OBSERVED");return
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    history=pop.history(head);need(len(history)==3,"YO_HISTORY")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"YO_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"YO_SPLIT")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};entries={};banks={};base={};cal={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];need(entry is not None,"YO_MISSING_PARENT")
        model,m,state=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"))
        parents[a]=model;entries[a]=(entry,m,state);base[a]=r.evaluate(model,datasets,anchor)
        observed=[z["deficit"] for row in history for z in row["agents"][a]["details"]]
        need(len(observed)==36 and all(math.isfinite(v) and v>0 for v in observed),"YO_REAL_HISTORY")
        threshold=sorted(observed)[int(.75*(len(observed)-1))]
        cal[a]={"median":statistics.median(observed),"threshold":threshold,"last":observed[-1],"n":len(observed)}
        g=torch.Generator().manual_seed(SEED+1);banks[a]=[n.batch_from(datasets[a][0][0],12,model.config.context_length,g) for _ in range(STEPS)]
    need(len({v[0]["tensor_sha256"] for v in entries.values()})==2,"YO_DISTINCT_PARENTS")
    plan=seal({"schema":"janus.population.yo.r1.plan.v1","run":os.environ["GITHUB_RUN_ID"],"source":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"parent":head["sha256"],"parents":{a:entries[a][0]["tensor_sha256"] for a in p.AGENTS},"history":[x["sha256"] for x in history],"calibration":cal,"batch_hashes":{a:[pop.c.batch_digest(*xy) for xy in banks[a]] for a in p.AGENTS},"modes":list(MODES),"steps":STEPS,"query_budget":BUDGET,"seed":SEED,"lr":LR,"coupling":K,"phase_semantics":"logical update clock; loss-relative angular speed; bounded sine coupling; no physical or simultaneous-worker claim","authority":False})
    pop.write(OUT/"plan.json",plan);print("YO_PLAN",plan["sha256"],flush=True)
    results={}
    for mode in MODES:
        n.seed_everything(SEED);models={};opts={};gens={};offsets={}
        for a in p.AGENTS:
            entry,m,state=entries[a];model=copy.deepcopy(parents[a]).train();models[a]=model
            opt=torch.optim.AdamW(model.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01);opts[a]=opt
            g=torch.Generator().manual_seed(SEED);gens[a]=g
            offsets[a]=pop.c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],model,opt,g,alpha=1.,beta=1.)
            need(offsets[a]==36,"YO_OPTIMIZER");opt.param_groups[0]["lr"]=LR
        phases={a:(cal[a]["last"]/cal[a]["median"])%(2*math.pi) for a in p.AGENTS}
        pred={a:cal[a]["last"] for a in p.AGENTS}
        last=pred.copy();queries={a:0 for a in p.AGENTS};accepted=queries.copy()
        traces={a:[] for a in p.AGENTS};events={a:[] for a in p.AGENTS};clock=[]
        started=time.process_time();wall=time.monotonic()
        for i in range(STEPS):
            omega={a:max(.15,min(1.2,.5*last[a]/cal[a]["median"])) for a in p.AGENTS}
            phases=phase_step(phases,omega,K if mode=="YO" else 0.)
            clock.append({"tick":i+1,"phases":dict(phases),"omega":omega,"order":order(phases)})
            for a in (p.AGENTS if i%2==0 else tuple(reversed(p.AGENTS))):
                peer=B if a==A else A;model=models[a];opt=opts[a];x,y=banks[a][i]
                forecast=pred[a];gap=abs(phase_gap(phases[a],phases[peer]))
                # Same ceiling and fallback slots; choices use only prior observations.
                left=STEPS-i;remaining=BUDGET-queries[a]
                request=remaining>0 and (i in (2,5,8) if mode=="FIXED" else ((forecast>=cal[a]["threshold"] and gap<=math.pi/2) or remaining>=left))
                t=time.monotonic();logits,ce=model(x,y);actual=float(ce.detach())
                coeff=0.;cosine=None;gain_mean=None
                if request:
                    queries[a]+=1
                    with torch.no_grad():
                        teacher=parents[peer](x)[0];reference=parents[a](x)[0]
                        gain=sym.old.tokenloss(reference,y)-sym.old.tokenloss(teacher,y);mask=gain>.1;gain_mean=float(gain.mean())
                    if mask.any():
                        kl=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits,dim=-1),torch.nn.functional.softmax(teacher,dim=-1),reduction="none").sum(-1)[mask].mean()
                        params=tuple(model.parameters());u=torch.autograd.grad(ce,params,retain_graph=True);v=torch.autograd.grad(kl,params,retain_graph=True)
                        dot=sum(float((s.detach().double()*z.detach().double()).sum()) for s,z in zip(u,v))
                        un=sum(float(s.detach().double().square().sum()) for s in u)**.5
                        vn=sum(float(s.detach().double().square().sum()) for s in v)**.5
                        cosine=dot/max(un*vn,1e-30)
                        if dot>0 and gain_mean>0:
                            coeff=min(.25,.1*un/max(vn,1e-30));ce=ce+coeff*kl;accepted[a]+=1
                loss=n.maat_guarded_step(model,opt,logits,ce,i+1)
                traces[a].append({"step":i+1,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":loss.hex()})
                events[a].append({"step":i+1,"forecast":forecast,"observed_deficit":actual,"persistence_forecast":last[a],"absolute_error":abs(forecast-actual),"phase_gap":gap,"request":request,"peer_gain":gain_mean,"gradient_cosine":cosine,"coefficient":coeff,"wall_seconds":time.monotonic()-t})
                last[a]=actual;pred[a]=.7*forecast+.3*actual
        cpu=time.process_time()-started;elapsed=time.monotonic()-wall
        rows={}
        for a in p.AGENTS:
            peer=B if a==A else A;model=models[a].eval();after=r.evaluate(model,datasets,anchor);before=base[a]
            gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=before[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=before["anchor"])
            peer_ok=after[peer]<=before[peer]*1.0005
            ident={"agent":a,"parent":plan["parents"][a],"plan":plan["sha256"],"arm":mode,"steps":STEPS,"batch_size":12,"lr":LR,"seed":SEED,"config":model.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offsets[a]}
            work=OUT/(a+"-"+mode);cr=pop.c.save(work,ident,model,opts[a],gens[a],traces[a])
            arc=OUT/(a+"-"+mode+".json.gz");arc.write_bytes(gzip.compress((work/"latest.json").read_bytes(),compresslevel=6,mtime=0))
            tensor=r.tensors(model);need(tensor!=plan["parents"][a],"YO_NO_CHANGE")
            need(queries[a]==BUDGET and all(z["step"].item()==offsets[a]+STEPS for z in opts[a].state.values()),"YO_BUDGET")
            rows[a]={"before":before,"after":after,"maat":gate,"peer_nonregression":peer_ok,"local_gate":bool(gate["promote"] and peer_ok),"gradient_updates":len(traces[a]),"optimizer_inherited_steps":offsets[a],"requests":queries[a],"accepted":accepted[a],"trace":traces[a],"events":events[a],"forecast_mae":statistics.mean(z["absolute_error"] for z in events[a]),"persistence_mae":statistics.mean(abs(z["persistence_forecast"]-z["observed_deficit"]) for z in events[a]),"tensor_sha256":tensor,"archive":arc.name,"archive_sha256":pop.c.filehash(arc),"manifest_sha256":cr["manifest_sha256"]}
        need(len({v["tensor_sha256"] for v in rows.values()})==2,"YO_COLLAPSE")
        results[mode]={"agents":rows,"clock":clock,"mean_order":statistics.mean(z["order"] for z in clock),"train_cpu_seconds":cpu,"train_wall_seconds":elapsed}
    effects={a:{"own_nll_gain_vs_fixed":results["FIXED"]["agents"][a]["after"][a]-results["YO"]["agents"][a]["after"][a],"anchor_nll_gain_vs_fixed":results["FIXED"]["agents"][a]["after"]["anchor"]-results["YO"]["agents"][a]["after"]["anchor"],"protected_gate":results["YO"]["agents"][a]["local_gate"]} for a in p.AGENTS}
    result=seal({"schema":"janus.population.yo.r1.result.v1","run":plan["run"],"parent":head["sha256"],"plan_sha256":plan["sha256"],"arms":results,"effects":effects,"gradient_updates":sum(v["gradient_updates"] for z in results.values() for v in z["agents"].values()),"authority":False,"production_promotion":False,"resident_admission":False,"independent_ego":False,"gs_delta":0,"limitations":["two original research agents, one seed, existing heldout corpora","logical phases and sequential interleaving, not hardware simultaneity","EMA heuristic not trained TACHYON predictor","peer assistance uses original aligned gradient gate, no native CROFT/AGAPE calls","no independent capability exam or working-pointer replacement"]})
    need(result["gradient_updates"]==48 and pop.head()["sha256"]==head["sha256"],"YO_RESULT")
    pop.write(OUT/"result.json",result);print("YO_RESULT",result["sha256"],json.dumps(effects),flush=True)
def verify():
    scope()
    plan=pop.check(pop.read(OUT/"plan.json"));result=pop.check(pop.read(OUT/"result.json"))
    source_run=os.environ["GITHUB_RUN_ID"]
    if os.environ.get("YO_RECOVER_ORIGINAL")=="1":
        source_run="49023775057"
        need(result["sha256"]=="1ac4221b2971456a791bf49c4e5c2632b6c1d476f363dd28c4b92f114bffdc27" and plan["sha256"]=="0e28bf4ab816f4c01aeb412203d823f28e15df65e149c0730897afd06b67fbfe" and plan["parent"]=="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b","YO_RECOVERY_ORIGINAL_SEALS")
    need(result["plan_sha256"]==plan["sha256"] and result["run"]==plan["run"]==source_run and pop.head()["sha256"]==plan["parent"]==result["parent"] and result["gradient_updates"]==48 and not result["production_promotion"],"YO_CUSTODY")
    dest=DEST/plan["parent"];need(not dest.exists(),"YO_REPLAY")
    for mode in MODES:
        for a in p.AGENTS:
            row=result["arms"][mode]["agents"][a];arc=OUT/row["archive"]
            need(arc.name==a+"-"+mode+".json.gz" and pop.c.filehash(arc)==row["archive_sha256"],"YO_ARCHIVE")
            work=OUT/("cold-"+a+"-"+mode);work.mkdir()
            raw=gzip.decompress(arc.read_bytes());need(len(raw)<=pop.c.MAX_FILE,"YO_SIZE")
            (work/"latest.json").write_bytes(raw);m=pop.read(work/"latest.json")["manifest"]
            state,m=pop.c.read(work,m["identity"],row["manifest_sha256"]);ident=m["identity"]
            need(ident["agent"]==a and ident["arm"]==mode and ident["parent"]==plan["parents"][a] and ident["plan"]==plan["sha256"] and state["trace"]==row["trace"] and [z["batch_sha256"] for z in state["trace"]]==plan["batch_hashes"][a],"YO_BIND")
            model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(ident["config"]));model.load_state_dict(state["model"],strict=True)
            need(r.tensors(model)==row["tensor_sha256"] and all(z["step"].item()==48 for z in state["optimizer"]["state"].values()),"YO_TENSOR")
    dest.mkdir(parents=True,exist_ok=False)
    for mode in MODES:
        for a in p.AGENTS:
            name=a+"-"+mode+".json.gz";(dest/name).write_bytes((OUT/name).read_bytes())
    pop.write(dest/"plan.json",plan);pop.write(dest/"result.json",result)
    print("YO_NIMB_COLD_RESTORE=4/4",flush=True)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="verify":verify()
    else:main()

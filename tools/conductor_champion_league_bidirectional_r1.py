"""OldPvP/SNG/JGPT heritage: bounded bidirectional development experiment.
Existing G3 descendants, exact agent AdamW/RNG, frozen champion and donors.
No promotion, no new independent exam, no external providers.
"""
import copy,gzip,json,math,os,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from tools import conductor_organic_g3_champion_r1 as g3
from tools import conductor_candidate_continuity_r12 as custody
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal,verified,digest

PROTOCOL="https://github.com/Hawkar-usls/janus-meta-registry/blob/54300bff558bb98826885860ba05bbe441e4aec0/data/JANUS-CHAMPION-LEAGUE-BIDIRECTIONAL-R1-PROTOCOL-2026-12-13.json"
ROOT=Path("demiurge/conductor/state/CHAMPION_LEAGUE_BIDIRECTIONAL_R1")
WORK=Path("runtime/champion-league-bidirectional-r1")
ARMS=("OWN","UNFILTERED_DONOR","SELECTIVE_DONOR")
STEPS=4
LR=7.5e-6
DOSE=.05
SEED=713101

def need(ok,msg):
    if not ok:raise ValueError(msg)

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(seal(obj),f,sort_keys=True,allow_nan=False);f.write("\n")

def target(agent,loss):
    return loss[agent] if agent in p.AGENTS else sum(loss[a] for a in p.AGENTS)/len(p.AGENTS)

def prerequisite():
    if not (g3.OUT/"result.json").is_file():return None
    b=g3.read(g3.OUT/"result.json")
    s=g3.read(g3.ROOT/"3/result.json")
    plan=g3.read(g3.ROOT/"3/plan.json")
    need(b["status"]=="G3_TRAINING_ATTESTED__INDEPENDENT_SKILL_HOLD" and b["g3"]==s["sha256"]
         and b["g2"]==g3.G2 and b["champion"]==g3.CHAMPION and s["previous"]==g3.G2
         and s["plan"]==plan["sha256"] and s["generation"]==3 and s["gradient_updates"]==24
         and set(s["agents"])==set(p.AGENTS),"G3_BIND")
    if not all(v["research_continuation_eligible"] is True and v["optimizer_steps"]==84
               and v["exact_adamw_restore"] is True and v["exact_rng_restore"] is True
               for v in s["agents"].values()):return None
    if pop.c.filehash(p.PARENT)!=g3.CHAMPION:return None
    return s,plan

def ready():
    x=prerequisite()
    if x is None:return False
    s,_=x
    return s["run"]!=os.environ.get("GITHUB_RUN_ID") and not (ROOT/s["sha256"]).exists()

def ce(logits,y):
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),reduction="none").reshape_as(y)

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    if not ready():print("CHAMPION_LEAGUE_R1 HOLD_PREREQUISITE_OR_ALREADY_RESERVED");return
    source,sourceplan=prerequisite()
    dest=ROOT/source["sha256"];run=os.environ["GITHUB_RUN_ID"]
    report={"schema":"janus.champion_league.bidirectional.r1.result","protocol":PROTOCOL,
            "g3":source["sha256"],"champion":g3.CHAMPION,"run":run,"authority":False,
            "production_promotion":False,"independent_exam":False,"actual_updates":0,
            "feedback_consumed":False,"authorized_reseed":False,"learning_loop_closed":False,
            "gs_delta":0,"rows":{}}
    # Fail closed on partial work; never repeat a reserved generation.
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"reservation.json",{"protocol":PROTOCOL,"g3":source["sha256"],"run":run,
          "champion":g3.CHAMPION,"max_updates":36,"authority":False})
    try:
        pop.c.configure();WORK.mkdir(parents=True,exist_ok=False);p.OUT=WORK
        datasets={a:p.build(a) for a in p.AGENTS}
        need(all(datasets[a][1]==sourceplan["corpora"][a] for a in p.AGENTS),"CORPUS_BIND")
        train={z["clean_sha256"] for _,v in datasets.values() for z in v["records"] if z["split"]=="train"}
        held={z["clean_sha256"] for _,v in datasets.values() for z in v["records"] if z["split"]=="holdout"}
        need(not train&held,"CORPUS_SPLIT")
        anchor=n.tokens(n.DEFAULT_ANCHOR)
        models={};states={};parents={};baseline={};banks={};frozen={}
        for a in p.AGENTS:
            v=source["agents"][a]
            work=WORK/(a+"-parent")
            m,manifest,s,offset=custody.restore(g3.ROOT/"3",v["archive"],a,v["tensor"],work,v["parent_tensor"],source["plan"])
            need(offset==84,"OFFSET")
            models[a]=m.eval();states[a]=(manifest,s,work,offset);parents[a]=v["tensor"]
            runtime=manifest["identity"]["runtime"];now=pop.c.fingerprint()
            need(all(runtime[k]==now[k] for k in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")),"RUNTIME_BIND")
        models["CHAMPION"],_=n.load_checkpoint(p.PARENT,expected_sha256=g3.CHAMPION)
        models["CHAMPION"].eval();parents["CHAMPION"]=r.tensors(models["CHAMPION"])
        need(all(m.config.to_dict()==models["CHAMPION"].config.to_dict() for m in models.values()),"MODEL_CONFIG")
        prep=time.process_time()
        for a,m in models.items():
            baseline[a]=r.evaluate(m,datasets,anchor)
            need(all(math.isfinite(v) and v>0 for v in baseline[a].values()),"BASELINE")
            gen=torch.Generator()
            if a in states:gen.set_state(states[a][1]["batch_rng"])
            else:gen.manual_seed(SEED)
            bank=[]
            with torch.no_grad():
                for k in range(8):
                    domain=a if a in p.AGENTS else p.AGENTS[k%len(p.AGENTS)]
                    donor="CHAMPION" if a in p.AGENTS else domain
                    x,y=n.batch_from(datasets[domain][0][0],12,m.config.context_length,gen)
                    logits,loss=m(x,y)
                    teacher=models[donor](x)[0].detach()
                    need(logits.shape==teacher.shape and torch.isfinite(teacher).all().item() and math.isfinite(float(loss)),"DONOR_SHAPE")
                    gain=ce(logits,y)-ce(teacher,y)
                    bank.append({"i":k,"domain":domain,"donor":donor,"x":x,"y":y,"teacher":teacher,
                                 "mask":gain>.1,"loss":float(loss),"batch":pop.c.batch_digest(x,y)})
            selected=sorted(sorted(bank,key=lambda v:(-v["loss"],v["i"]))[:STEPS],key=lambda v:v["i"])
            if a=="CHAMPION":need({v["domain"] for v in selected}==set(p.AGENTS),"CHAMPION_DOMAIN_COVERAGE")
            banks[a]=(selected,gen.get_state().clone())
            frozen[a]={"draws":[{"i":v["i"],"domain":v["domain"],"donor":v["donor"],"loss":v["loss"],"batch":v["batch"],"selected":v["i"] in {q["i"] for q in selected},"positive_tokens":int(v["mask"].sum())} for v in bank],
                       "selected_batches":[v["batch"] for v in selected]}
        report["shared_preparation_cpu_seconds"]=time.process_time()-prep
        plan={"schema":"janus.champion_league.bidirectional.r1.plan","protocol":PROTOCOL,
              "g3":source["sha256"],"champion":g3.CHAMPION,"parents":parents,
              "corpora":{a:datasets[a][1] for a in p.AGENTS},"baseline":baseline,"bank":frozen,
              "arms":ARMS,"steps":STEPS,"lr":LR,"dose":DOSE,"authority":False}
        write(dest/"plan.json",plan);plan=read(dest/"plan.json");report["plan"]=plan["sha256"]
        for a,parent in models.items():
            selected,batch_state=banks[a];rows={}
            report["rows"][a]=rows
            for arm in ARMS:
                begin=time.process_time()
                child=copy.deepcopy(parent).train();gen=torch.Generator()
                if a in states:
                    manifest,s,work,offset=states[a]
                    opt=torch.optim.AdamW(child.parameters(),lr=s["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
                    trace0=pop.c.restore(work,manifest["identity"],manifest["sha256"],child,opt,gen)
                    need(trace0==s["trace"] and custody.exact_state(opt.state_dict(),s["optimizer"])
                         and custody.exact_state(dict(child.state_dict()),s["model"])
                         and random.getstate()==s["python_rng"] and torch.equal(torch.get_rng_state(),s["torch_rng"])
                         and torch.equal(gen.get_state(),s["batch_rng"]),"EXACT_RESTORE")
                else:
                    # The canonical production checkpoint does not contain optimizer/RNG.
                    # All champion controls start identical fresh state; no continuity claim.
                    offset=0;n.seed_everything(SEED)
                    opt=torch.optim.AdamW(child.parameters(),lr=LR,weight_decay=.01)
                gen.set_state(batch_state);opt.param_groups[0]["lr"]=LR
                trace=[];screens=[]
                op=digest({"protocol":PROTOCOL,"parent":parents[a],"recipient":a,"arm":arm,
                           "batches":frozen[a]["selected_batches"],"g3":source["sha256"]})
                for i,v in enumerate(selected,1):
                    x,y=v["x"],v["y"];logits,loss=child(x,y)
                    coeff=0.;dot=None;mask=v["mask"]
                    if arm!="OWN":
                        kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(v["teacher"],dim=-1),reduction="none").sum(-1)
                        if arm=="UNFILTERED_DONOR":
                            term=kl.mean();coeff=DOSE
                        elif mask.any():
                            term=kl[mask].mean()
                            params=tuple(child.parameters())
                            u=torch.autograd.grad(loss,params,retain_graph=True)
                            q=torch.autograd.grad(term,params,retain_graph=True)
                            dot=sum(float((aa.detach().double()*bb.detach().double()).sum()) for aa,bb in zip(u,q))
                            need(math.isfinite(dot),"ALIGNMENT")
                            if dot>0:coeff=DOSE
                    objective=loss if coeff==0 else loss+coeff*term
                    val=n.maat_guarded_step(child,opt,logits,objective,i)
                    report["actual_updates"]+=1
                    trace.append({"step":i,"batch_sha256":v["batch"],"loss_hex":val.hex()})
                    screens.append({"step":i,"donor":v["donor"],"positive_tokens":int(mask.sum()),"gradient_dot":dot,"dose":coeff})
                cpu=time.process_time()-begin
                py=random.getstate();trng=torch.get_rng_state().clone();brng=gen.get_state().clone()
                after=r.evaluate(child.eval(),datasets,anchor);tensor=r.tensors(child)
                random.setstate(py);torch.set_rng_state(trng);gen.set_state(brng)
                need(tensor!=parents[a] and all(z["step"].item()==offset+STEPS for z in opt.state.values()),"UPDATES")
                need(all(math.isfinite(v) and v>0 for v in after.values()),"EVAL_FINITE")
                retention=all(after[k]<=baseline[a][k]*1.0005 for k in after)
                if a in source["agents"]:
                    retention=retention and all(after[k]<=source["agents"][a]["original_reference"][k]*1.0005 for k in after)
                row={"operation":op,"tensor":tensor,"after":after,"retention":retention,
                     "target_loss":target(a,after),"target_improved":target(a,after)<target(a,baseline[a])*.9995,
                     "donor_steps":sum(s["dose"]>0 for s in screens),"screens":screens,
                     "trace":trace,"updates":len(trace),"optimizer_offset":offset,"optimizer_steps":offset+STEPS,
                     "optimizer_origin":"EXACT_AGENT_STATE" if a in states else "MATCHED_FRESH_CHAMPION",
                     "cpu_seconds_training_and_restore":cpu}
                if arm=="SELECTIVE_DONOR":
                    ident={"agent":a,"parent":parents[a],"plan":plan["sha256"],"steps":STEPS,
                           "config":child.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offset,
                           "method":"CHAMPION_LEAGUE_SELECTIVE_DONOR","operation":op}
                    w=WORK/(a+"-selected")
                    receipt=pop.c.save(w,ident,child,opt,gen,trace)
                    s2,_=pop.c.read(w,ident,receipt["manifest_sha256"])
                    need(custody.exact_state(s2["model"],dict(child.state_dict()))
                         and custody.exact_state(s2["optimizer"],opt.state_dict())
                         and s2["python_rng"]==py and torch.equal(s2["torch_rng"],trng)
                         and torch.equal(s2["batch_rng"],brng) and s2["trace"]==trace,"VAULT_READBACK")
                    payload=gzip.compress((w/"latest.json").read_bytes(),compresslevel=6,mtime=0)
                    need(len(payload)<=8*1024*1024,"VAULT_BUDGET")
                    archive=dest/(a+"-selective.json.gz")
                    with archive.open("xb") as f:f.write(payload)
                    row["archive"]={"name":archive.name,"sha256":pop.c.filehash(archive),
                                    "manifest":receipt["manifest_sha256"],"exact_local_readback":True}
                rows[arm]=row
            sel=rows["SELECTIVE_DONOR"];own=rows["OWN"];raw=rows["UNFILTERED_DONOR"]
            benefit=(own["target_loss"]-sel["target_loss"])/own["target_loss"]
            success=(sel["retention"] and sel["target_improved"] and sel["donor_steps"]>0
                     and sel["target_loss"]<min(own["target_loss"],raw["target_loss"])*.9995)
            report.setdefault("feedback",{})[a]={"source_plan":plan["sha256"],"recipient":a,
                "donors":sorted({v["donor"] for v in selected}),"selected_operation":sel["operation"],
                "paired_benefit_vs_own":benefit,"observed_regret":sel["target_loss"]-min(v["target_loss"] for v in rows.values()),
                "status":"LOCAL_RESEARCH_PASS" if success else "REJECTED_OR_NO_GAIN",
                "failure_reasons":[k for k,ok in {"retention":sel["retention"],"target_gain":sel["target_improved"],
                    "used_donor":sel["donor_steps"]>0,"beats_controls":sel["target_loss"]<min(own["target_loss"],raw["target_loss"])*.9995}.items() if not ok],
                "consumed_by_donor":False,"training_label_admitted":False}
        need(report["actual_updates"]==36 and len({v["operation"] for rows in report["rows"].values() for v in rows.values()})==9,"ACCOUNTING")
        need(all(r.tensors(m)==parents[a] for a,m in models.items()) and pop.c.filehash(p.PARENT)==g3.CHAMPION,"PARENT_MUTATION")
        report["status"]="MATCHED_TRAINING_COMPLETE__INDEPENDENT_SKILL_HOLD"
        report["curriculum"]="STABLE_HOLD_INDEPENDENT_EXAM"
        report["all_local_pass"]=all(v["status"]=="LOCAL_RESEARCH_PASS" for v in report["feedback"].values())
        report["scope"]="Previously exposed real repository development data; no independent new skill or full compute equality."
        write(dest/"result.json",report)
        print("CHAMPION_LEAGUE_R1",report["status"],report["actual_updates"],report["feedback"],flush=True)
    except Exception as exc:
        report.update(status="HOLD_PARTIAL_OR_FAILED",error_class=type(exc).__name__,error=str(exc)[:200])
        write(dest/"failure.json",report);raise

def read(path):
    d=json.loads(path.read_bytes());need(verified(d) and d["authority"] is False,"SEAL");return d

if __name__=="__main__":main()

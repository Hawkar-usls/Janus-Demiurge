"""Prospective R3.1 pilot: peer distillation utility on actual inherited Scouts.
Group-held association pair; all labels measured against matched own updates.
Auxiliary predictor only, no production admission or claims of independent empathy.
"""
import copy,gzip,hashlib,json,math,os,statistics,subprocess,time
from pathlib import Path
import torch
from torch import nn
from tools import conductor_agape_adaptive_r3 as r3,conductor_candidate_continuity_r12 as custody
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
ROOT=Path("demiurge/conductor/state/AGAPE_LEARNED_R31")
OUT=Path("runtime/agape-learned-r31")
DOSES=(0.,.05,.15)
STEPS=4
LR=7.5e-6
EPOCHS=160
SEEDS=(63101,63103)
def need(x,msg):
    if not x:raise ValueError(msg)
def digest(x):return hashlib.sha256(r3.canon(x)).hexdigest()
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R31_SCOPE")
    h=pop.head();root,prior,att=custody.source(h)
    dest=ROOT/h["sha256"]/prior["sha256"]
    if (dest/"result.json").exists():print("R31_ALREADY_MEASURED");return
    need(not dest.exists() or all(x.name=="attempts" for x in dest.iterdir()),"R31_PARTIAL_HOLD")
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    oldplan=pop.check(pop.read(root/"plan.json"));need(oldplan["sha256"]==prior["plan"],"R31_PLAN")
    pairs=oldplan["pairs"];groups=sorted((a,b) for a,b in pairs.items() if a<b);need(len(groups)==3,"R31_GROUPS")
    docs={}
    for i,(path,v) in enumerate(sorted(oldplan["sources"].items())):
        raw=r3.fetch("janus-meta-registry",oldplan["registry_source"],path)
        need(r3.sha(raw)==v["hrain_record"]["sourceSha256"],"R31_SOURCE")
        x=json.loads(raw)
        tr,ts=r3.stream({k:x[k] for k in v["train_fields"]},OUT/(str(i)+"-train.txt"))
        he,hs=r3.stream({k:x[k] for k in v["held_fields"]},OUT/(str(i)+"-held.txt"))
        need(ts==v["train_sha256"] and hs==v["held_sha256"] and ts!=hs,"R31_STREAM")
        docs[path]=(tr,he)
    datasets={a:p.build(a) for a in p.AGENTS};pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R31_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={}
    for a in p.AGENTS:
        row=prior["agents"][a]["arms"]["ADAPTIVE"];arc=row["archive"]
        need(att["agents"][a]["tensor"]==row["tensor"] and att["agents"][a]["archive"]==arc["sha256"],"R31_ATTEST")
        work=OUT/(a+"-parent");model,m,s,offset=custody.restore(root,arc,a,row["tensor"],work,h["agents"][a]["working"]["tensor_sha256"],prior["plan"])
        parents[a]=(model,m,s,offset,work,row["tensor"])
    cases=[]
    for gi,pair in enumerate(groups):
        for ai,a in enumerate(p.AGENTS):
            for role,source in enumerate((pair[ai],pair[1-ai])):
                target=pair[ai];donor=next(x for x in p.AGENTS if x!=a)
                for seed in SEEDS:
                    key=digest([prior["sha256"],gi,a,role,seed])
                    cases.append({"id":key,"pair":gi,"split":"exam" if gi==2 else "train","agent":a,"donor":donor,"source":source,"target":target,"role":role,"seed":seed})
    plan=seal({"schema":"janus.agape.learned.r31.plan.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"population":h["sha256"],"r3":prior["sha256"],"custody":att["sha256"],"sources":oldplan["sources"],"pairs":groups,"cases":cases,"doses":DOSES,"steps":STEPS,"lr":LR,"predictor_epochs":EPOCHS,"split":"entire association pair index 2 excluded from fitting; known agents only; historical fields not independent generalization","target":"relative target held NLL benefit versus identical mixed-context OWN arm; second output max protected relative regression versus parent","comparison_preregistered":["cosine ridge","full feature linear ridge","constant by dose","cosine rule policy"],"counterfactual_exam":"frozen forecasts of high vs low dose outcomes; measured CPU and hard risk gate; explicit software veto gradient equality","authority":False})
    pop.write(OUT/"plan.json",plan)
    base={a:r.evaluate(v[0],datasets,anchor) for a,v in parents.items()}
    def batchbank(case):
        a=case["agent"];m=parents[a][0];ctx=m.config.context_length
        g=torch.Generator().manual_seed(case["seed"]+100*case["pair"]+10*case["role"])
        bank=[]
        for _ in range(STEPS):
            common=n.batch_from(datasets[a][0][0],8,ctx,g)
            context=n.batch_from(docs[case["source"]][0],4,ctx,g)
            bank.append(tuple(torch.cat((x,y)) for x,y in zip(common,context)))
        return bank
    def features(case,bank):
        a=case["agent"];recipient=parents[a][0];donor=parents[case["donor"]][0]
        x,y=bank[0];logits,loss=recipient(x,y)
        with torch.no_grad():teacher,tl=donor(x,y)
        kl=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits[-4:],dim=-1),torch.nn.functional.softmax(teacher[-4:],dim=-1),reduction="batchmean")/y.shape[1]
        pars=tuple(recipient.parameters());g=torch.autograd.grad(loss,pars,retain_graph=True);q=torch.autograd.grad(kl,pars)
        u=torch.cat([v.detach().reshape(-1).double() for v in g]);v=torch.cat([z.detach().reshape(-1).double() for z in q])
        cos=float(torch.dot(u,v)/max(float(u.norm()*v.norm()),1e-30))
        f=[cos,float(loss.detach()),float(tl),float(kl.detach()),math.log1p(float(v.norm())/max(float(u.norm()),1e-30)),float(case["role"])]
        need(all(math.isfinite(x) for x in f),"R31_FEATURES")
        return f
    def measure(case,bank,f):
        a=case["agent"];parent,m,s,offset,work,tensor=parents[a];donor=parents[case["donor"]][0]
        rows=[]
        for dose in DOSES:
            n.seed_everything(case["seed"]);child=copy.deepcopy(parent).train();rng=torch.Generator().manual_seed(case["seed"])
            opt=torch.optim.AdamW(child.parameters(),lr=s["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            need(pop.c.inherit_optimizer(work,m["identity"],m["sha256"],child,opt,rng,alpha=1.,beta=1.)==offset,"R31_INHERIT")
            opt.param_groups[0]["lr"]=LR;trace=[];started=time.process_time()
            for i,(x,y) in enumerate(bank,1):
                logits,loss=child(x,y)
                with torch.no_grad():teacher,_=donor(x,y)
                kl=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits[-4:],dim=-1),torch.nn.functional.softmax(teacher[-4:],dim=-1),reduction="batchmean")/y.shape[1]
                # A refused transfer has no donor term in the differentiated objective.
                objective=loss if dose==0. else loss+dose*kl
                val=n.maat_guarded_step(child,opt,logits,objective,i)
                trace.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":val.hex()})
            cpu=time.process_time()-started
            child.eval();held=n.eval_loss(child,docs[case["target"]][1],8,8,case["seed"]+9000)
            protected=r.evaluate(child,datasets,anchor);risk=max((protected[k]-base[a][k])/base[a][k] for k in protected)
            need(r.tensors(child)!=tensor and all(v["step"].item()==offset+STEPS for v in opt.state.values()) and math.isfinite(held) and held>0 and math.isfinite(risk),"R31_MEASUREMENT")
            rows.append({"dose":dose,"held":held,"protected":protected,"risk":risk,"cpu_seconds_training_only":cpu,"updates":len(trace),"tensor":r.tensors(child),"trace":trace})
        own=rows[0]["held"]
        return [{**case,"features":f+[v["dose"]],"benefit":(own-v["held"])/own,**v} for v in rows]
    train=[]
    for case in cases:
        if case["split"]=="train":
            bank=batchbank(case);train.extend(measure(case,bank,features(case,bank)))
    need(len(train)==48 and len({v["pair"] for v in train})==2,"R31_TRAIN_GROUPS")
    transfer=[v for v in train if v["dose"]>0]
    X=torch.tensor([v["features"] for v in transfer],dtype=torch.float32);Y=torch.tensor([[v["benefit"],v["risk"]] for v in transfer],dtype=torch.float32)
    mu=X.mean(0);sigma=X.std(0,unbiased=False).clamp_min(1e-6);ym=Y.mean(0);ys=Y.std(0,unbiased=False).clamp_min(1e-6)
    Z=(X-mu)/sigma;T=(Y-ym)/ys
    n.seed_everything(63201);net=nn.Sequential(nn.Linear(7,8),nn.Tanh(),nn.Linear(8,2));opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01);trace=[]
    rng=torch.Generator().manual_seed(63201);batchhash=digest({"features":X.tolist(),"targets":Y.tolist()})
    for i in range(1,EPOCHS+1):
        opt.zero_grad();loss=nn.functional.mse_loss(net(Z),T);loss.backward();opt.step()
        need(math.isfinite(float(loss.detach())),"R31_PREDICTOR_FINITE")
        trace.append({"step":i,"batch_sha256":batchhash,"loss_hex":float(loss.detach()).hex()})
    net.eval()
    # Train-only ridge baseline: cosine, dose, interaction, intercept.
    def baseline_x(f):return [1.,f[0],f[-1],f[0]*f[-1]]
    bx=torch.tensor([baseline_x(v["features"]) for v in transfer],dtype=torch.float64);by=Y.double()
    coef=torch.linalg.solve(bx.T@bx+torch.eye(4,dtype=torch.float64)*.01,bx.T@by)
    # Extra predeclared baselines use the same training rows only.
    constant={d:torch.tensor([[v["benefit"],v["risk"]] for v in transfer if v["dose"]==d]).mean(0).tolist() for d in DOSES[1:]}
    full=torch.cat([torch.ones((len(Z),1)),Z],dim=1).double()
    linear=torch.linalg.solve(full.T@full+torch.eye(full.shape[1],dtype=torch.float64)*.01,full.T@by)
    def predict_linear(f):
        z=(torch.tensor(f)-mu)/sigma
        return (torch.cat([torch.ones(1),z]).double()@linear).tolist()
    def predict(f):
        with torch.no_grad():return (net((torch.tensor(f)-mu)/sigma)*ys+ym).tolist()
    ident={"agent":"AGAPE_COMPATIBILITY_R31","parent":None,"plan":plan["sha256"],"steps":EPOCHS,"config":{"features":7,"hidden":8,"outputs":2},"runtime":pop.c.fingerprint(),"optimizer_step_offset":0}
    ck=pop.c.save(OUT/"predictor",ident,net,opt,rng,trace)
    archive=OUT/"predictor.json.gz";archive.write_bytes(gzip.compress((OUT/"predictor/latest.json").read_bytes(),compresslevel=6,mtime=0))
    need(archive.stat().st_size<=1024*1024,"R31_PREDICTOR_BUDGET")
    state,_=pop.c.read(OUT/"predictor",ident,ck["manifest_sha256"]);need(all(torch.equal(v,state["model"][k]) for k,v in net.state_dict().items()),"R31_PREDICTOR_READBACK")
    predictions={}
    for case in cases:
        if case["split"]!="exam":continue
        bank=batchbank(case);f=features(case,bank);rows=[]
        for dose in DOSES[1:]:
            x=f+[dose];y=predict(x);b=(torch.tensor(baseline_x(x),dtype=torch.float64)@coef).tolist()
            need(all(math.isfinite(v) for v in y+b),"R31_FORECAST")
            rows.append({"dose":dose,"features":x,"prediction":y,"cosine_baseline":b,"linear_baseline":predict_linear(x),"constant_baseline":constant[dose]})
        # Explicit refusal if no positive predicted benefit under protected-risk limit.
        # Risk is a hard feasibility condition, never exchanged for utility.
        # Compute budgets are matched; no unmeasured cost advantage is assumed.
        safe=[v for v in rows if v["prediction"][0]>0 and v["prediction"][1]<=.0005]
        choice=max(safe,key=lambda v:v["prediction"][0])["dose"] if safe else 0.
        predictions[case["id"]]={"rows":rows,"selected_dose":choice,"cosine_rule_dose":.05 if f[0]>0 else 0.}
    frozen=seal({"schema":"janus.agape.learned.r31.predictions.v1","plan":plan["sha256"],"train_sha256":digest(train),"weights":ck["manifest_sha256"],"normalization":{"x_mean":mu.tolist(),"x_std":sigma.tolist(),"y_mean":ym.tolist(),"y_std":ys.tolist()},"baseline_coefficients":coef.tolist(),"linear_baseline_coefficients":linear.tolist(),"constant_by_dose":{str(k):v for k,v in constant.items()},"counterfactual_policy":{"feasible_predicted_risk_max":.0005,"positive_predicted_benefit_required":True,"refusal_dose":0.,"cost_scope":"matched steps and batch sizes; actual CPU measured separately; no cost optimization claimed"},"predictions":predictions,"authority":False})
    pop.write(OUT/"frozen-predictions.json",frozen)
    exam=[];policies=[];errors=[];baseline_errors=[];linear_errors=[];constant_errors=[];risk_errors=[];contrasts=[];veto_checks=[]
    for case in cases:
        if case["split"]!="exam":continue
        bank=batchbank(case);f=features(case,bank)
        # Actual gradient-level software refusal examination on the same input.
        # This does not demonstrate that an autonomous agent originates a veto.
        recipient=parents[case["agent"]][0];donor=parents[case["donor"]][0]
        x,y=bank[0];logits,ce=recipient(x,y)
        with torch.no_grad():teacher,_=donor(x,y)
        kl=nn.functional.kl_div(nn.functional.log_softmax(logits[-4:],dim=-1),nn.functional.softmax(teacher[-4:],dim=-1),reduction="batchmean")/y.shape[1]
        pars=tuple(recipient.parameters());expected=torch.autograd.grad(ce,pars,retain_graph=True)
        proposed=.15;refused=True;effective=0. if refused else proposed
        actual_grad=torch.autograd.grad(ce if effective==0. else ce+effective*kl,pars)
        need(all(torch.equal(a,b) for a,b in zip(expected,actual_grad)),"R31_VETO_GRADIENT")
        veto_checks.append({"id":case["id"],"requested_dose":proposed,"effective_dose":effective,"exact_own_gradient":True,"scope":"software veto, not autonomous consent"})
        measured=measure(case,bank,f);exam.extend(measured)
        pr=predictions[case["id"]];actual={v["dose"]:v for v in measured}
        for v in pr["rows"]:
            a=actual[v["dose"]];need(v["features"]==a["features"],"R31_FEATURE_DRIFT")
            errors.append(abs(v["prediction"][0]-a["benefit"]));baseline_errors.append(abs(v["cosine_baseline"][0]-a["benefit"]))
            linear_errors.append(abs(v["linear_baseline"][0]-a["benefit"]));constant_errors.append(abs(v["constant_baseline"][0]-a["benefit"]));risk_errors.append(abs(v["prediction"][1]-a["risk"]))
        low,high=pr["rows"];pred_delta=high["prediction"][0]-low["prediction"][0];actual_delta=actual[.15]["benefit"]-actual[.05]["benefit"]
        contrasts.append({"id":case["id"],"predicted_high_minus_low":pred_delta,"actual_high_minus_low":actual_delta,"absolute_error":abs(pred_delta-actual_delta),"sign_match":(pred_delta>0)==(actual_delta>0)})
        choice=actual[pr["selected_dose"]];rule=actual[pr["cosine_rule_dose"]]
        policies.append({"id":case["id"],"agent":case["agent"],"dose":choice["dose"],"benefit":choice["benefit"],"risk":choice["risk"],"cosine_rule_benefit":rule["benefit"],"cosine_rule_risk":rule["risk"],"cpu_seconds_training_only":choice["cpu_seconds_training_only"],"own_cpu_seconds_training_only":actual[0.]["cpu_seconds_training_only"]})
    need(len(exam)==24 and len(policies)==8 and not {v["pair"] for v in train}&{v["pair"] for v in exam},"R31_EXAM_SPLIT")
    count=sum(v["updates"] for v in train+exam);need(count==288 and pop.head()["sha256"]==h["sha256"],"R31_ACCOUNTING")
    mae=statistics.mean(errors);bmae=statistics.mean(baseline_errors);lmae=statistics.mean(linear_errors);cmae=statistics.mean(constant_errors)
    gains={a:statistics.mean(v["benefit"] for v in policies if v["agent"]==a) for a in p.AGENTS}
    screen=mae<min(bmae,lmae,cmae) and all(v>=0 for v in gains.values()) and sum(gains.values())>0 and all(v["risk"]<=.0005 for v in policies) and statistics.mean(v["benefit"]-v["cosine_rule_benefit"] for v in policies)>0
    result=seal({"schema":"janus.agape.learned.r31.result.v1","run":plan["run"],"plan":plan["sha256"],"r3":prior["sha256"],"population":h["sha256"],"frozen_predictions":frozen["sha256"],"train_rows":len(train),"exam_rows":len(exam),"train_group_count":2,"exam_group_count":1,"agent_gradient_updates":count,"predictor_gradient_updates":len(trace),"predictor_parameters":sum(v.numel() for v in net.parameters()),"predictor_archive":{"name":archive.name,"sha256":pop.c.filehash(archive),"manifest":ck["manifest_sha256"]},"benefit_mae":mae,"cosine_ridge_mae":bmae,"linear_ridge_mae":lmae,"constant_by_dose_mae":cmae,"risk_mae":statistics.mean(risk_errors),"counterfactual_dose_contrast_mae":statistics.mean(v["absolute_error"] for v in contrasts),"counterfactual_contrasts":contrasts,"software_veto_checks":veto_checks,"agent_benefits":gains,"policies":policies,"local_screen":"PASS" if screen else "FAIL","admission":"HOLD","authority":False,"gs_delta":0,"limitations":["two known agents, one held association pair, two seeds; no statistical superiority claim","same-runner prediction freeze, no independent examiner","both arms receive identical mixed context; target is additional peer distillation effect, not document retrieval benefit","frozen donor never updated; dose zero is no distillation, not proof of autonomous consent"]})
    dest.mkdir(parents=True,exist_ok=True);pop.write(dest/"plan.json",plan);pop.write(dest/"training.json",train);pop.write(dest/"frozen-predictions.json",frozen);pop.write(dest/"exam.json",exam);(dest/archive.name).write_bytes(archive.read_bytes());pop.write(dest/"result.json",result)
    print("AGAPE_R31",result["sha256"],result["local_screen"],mae,bmae,flush=True)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main":
            h=pop.head()
            if h:
                f=Path("demiurge/conductor/state/AGAPE_ADAPTIVE_R3")/h["sha256"]/"result.json"
                if f.exists():
                    rr=pop.check(pop.read(f))
                    dest=ROOT/h["sha256"]/rr["sha256"]/"attempts"/(os.environ["GITHUB_RUN_ID"]+".json")
                    if not dest.exists():
                        pop.write(dest,seal({"schema":"janus.organic.r31.failure.v1","run":os.environ["GITHUB_RUN_ID"],"parent":h["sha256"],"r3":rr["sha256"],"status":"FAILED_NO_TRAINING_ATTESTATION","error":type(exc).__name__,"detail":str(exc)[:200],"gradient_updates":None,"authority":False,"gs_delta":0}))
        raise

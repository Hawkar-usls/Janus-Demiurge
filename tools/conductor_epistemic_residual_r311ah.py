"""R3.11AH: historical-prior residual learning, research-only.
Use original G3 weights and corpus, no archived optimizer replay.
"""
import hashlib,json,math,os,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_model import train_registry as n,corpus
from janus_model.extensions import temporal_address as t
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p,demiurge_agent_r53 as r
from tools import conductor_agent_causal_symbiosis_r54c as sym
from tools import conductor_intellectual_complementarity_r311ac as ac
from tools import conductor_predictive_complementarity_r311ad as ad
ROOT=Path("runtime/epistemic-residual-r311ah")
REG="f6d67b17fca0e4d919fcb538554c5f0ea3378790"
PINS={
  "RIVER": [
    "data/JANUS-RIVER-R12B-NEGATIVE-METHOD-EVIDENCE-2026-12-11.json",
    "c2cdd3a8212bf4376d80f74b536bd0931605b936"
  ],
  "NIMB": [
    "data/JANUS-NIMB-AKINATOR-R1D-COLD-CUSTODY-2026-12-11.json",
    "191a14e1e75af97eab9a5df2ba7fc834c4c459ec"
  ],
  "TACHYON": [
    "data/JANUS-TACHYON-HEREDITARY-TEMPORAL-INTELLIGENCE-R33-2026-12-12.json",
    "ecc80b2b666c1ad354343cffe7f5e3234fc8a35d"
  ],
  "AKINATOR": [
    "data/JANUS-AKINATOR-EPISTEMIC-ANTICIPATION-R37-2026-12-12.json",
    "a3d986a25f6d36f7b9b162845ac6e69afbf39846"
  ],
  "CROFT": [
    "data/JANUS-CROFT-GENESIS-DEMIURGE-OSIRIS-REASSEMBLY-R1-2026-12-11-v1.0.json",
    "5d75b036b09a677bed7b7e4d67c5d61adf0afdd0"
  ],
  "EGO": [
    "data/EGO_ZERO_POINT_2026-12-11.json",
    "b78e9970566a5b9c466a14b3f456492c4faec396"
  ]
}
ARMS=("ALIGNED","SHUFFLED","OWN_ONLY")
AG_SEAL="1e12472a340e1bdd66c6fd4fa262bf876c86df378f7e17ddd390e4579702054c"
AE_SEAL="6cd3d461a91cb10e62e506d32d95644d52e6f80597a735214318c0a1fef090b0"
SEED=31127
STEPS=48
EPS=.1
# Ground truth only for observed paired inference outcomes. UNKNOWN is abstention, not a fourth label.
def labels(g):
    return torch.where(g < -EPS,0,torch.where(g > EPS,2,1)).long()
def distribution(z):
    z=z.reshape(-1,6);p=z[:,:3].softmax(-1)
    magnitude=torch.stack((-EPS-F.softplus(z[:,3]),EPS*z[:,4].tanh(),EPS+F.softplus(z[:,5])),-1)
    return p,magnitude,(p*magnitude).sum(-1)
def prior_offset(prior):
    p=torch.tensor(prior["prob"],dtype=torch.float32)
    m=torch.tensor(prior["magnitudes"],dtype=torch.float32)
    # Inverse of class-constrained magnitude link; zero correction reproduces AG exactly.
    v=torch.stack((torch.log(torch.expm1(-EPS-m[0])),torch.atanh(m[1]/EPS),torch.log(torch.expm1(m[2]-EPS))))
    return torch.cat((p.log(),v))
def policy(prob,mean,rule):
    if rule is None:return torch.zeros_like(mean,dtype=torch.bool)
    return (prob[:,2]>=rule["useful_min"])&(prob[:,0]<=rule["harm_max"])&(mean>rule["gain_min"])
def need(ok,msg):
    if not ok:raise ValueError(msg)
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def hidden(model,x):
    # Capture the actual native norm output, not a replacement transformer.
    values=[]
    hook=model.norm.register_forward_hook(lambda _m,_i,o:values.append(o))
    try:logits=model(x)[0]
    finally:hook.remove()
    need(len(values)==1 and torch.allclose(model.lm_head(values[0]),logits,atol=1e-6,rtol=1e-6),"NATIVE_HIDDEN_BIND")
    return logits,values[0]
def projection(dim,width,g):
    return torch.randn(dim,width,generator=g)/math.sqrt(dim)
class Aligner(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(8,8,bias=False)
        self.k=nn.Linear(8,8,bias=False)
        self.v=nn.Linear(8,8,bias=False)
        self.head=nn.Sequential(nn.Linear(27,8),nn.Tanh(),nn.Linear(8,6))
    def forward(self,x):
        common,own,peer=x[...,:11],x[...,11:19],x[...,19:]
        logits=self.q(own)@self.k(peer[...,:8]).transpose(-1,-2)/math.sqrt(8)
        mask=torch.triu(torch.ones(logits.shape[-2:],dtype=torch.bool,device=x.device),diagonal=1)
        context=logits.masked_fill(mask,float("-inf")).softmax(-1)@self.v(peer[...,8:])
        return self.head(torch.cat((common,own,context),-1))
def main(root,registry):
    ROOT.mkdir(parents=True,exist_ok=True);p.OUT=ROOT
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    g3=root/"agent-r54c/48881598842";sym.verify(g3)
    report=ac.read(g3/"report.json");need(r.hashfile(g3/"report.json")==ac.REPORT,"ARCHIVE")
    ids={a:report["results"][a]["arms"]["DEMAND"]["candidate_sha256"] for a in p.AGENTS}
    models={a:r.load(g3/f"{a}-g3-demand.pt",ids[a])[0].requires_grad_(False).eval() for a in p.AGENTS}
    data={a:p.build(a) for a in p.AGENTS};pilot=ac.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(all(data[a][1][k]==pilot["corpora"][a][k] for k in ("head","stream_sha256")),"CORPUS")
    train={v["clean_sha256"] for _,m in data.values() for v in m["records"] if v["split"]=="train"}
    dev={v["clean_sha256"] for _,m in data.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&dev,"OLD_SPLIT")
    ctx=models[p.AGENTS[0]].config.context_length;dim=models[p.AGENTS[0]].config.d_model;vocab=models[p.AGENTS[0]].config.vocab_size
    need(all(m.config.context_length==ctx and m.config.d_model==dim and m.config.vocab_size==vocab for m in models.values()),"CONFIG")
    gen=torch.Generator().manual_seed(SEED)
    hp=projection(dim,16,gen)
    ae=ac.read(Path("janus_model/state/complementarity-r311ae/48980140036/1/frozen.json"))
    need(t.verified(ae) and ae["sha256"]==AE_SEAL and ae["authority"] is False,"AE_FROZEN")
    ae_hp=torch.tensor(ae["projection"]["hidden"],dtype=torch.float32)
    ae_model=nn.Sequential(nn.Linear(27,8),nn.Tanh(),nn.Linear(8,1))
    rec=ae["heads"]["CROSS_ATTENTION"]
    ae_model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in rec["weights"].items()},strict=True)
    ae_model.eval().requires_grad_(False)
    ae_mu=torch.tensor(rec["mean"]);ae_sd=torch.tensor(rec["scale"])
    # Fixed, shared projections: no labels or exam-dependent basis fitting.
    def views(a,b,h,k,role):
        common=ad.features(a,b,role)[1]
        own=h@hp;peer=k@hp
        aligned=torch.cat((common,own[...,:8],peer),-1)
        shuffled=torch.cat((common,own[...,:8],peer.roll(1,0)),-1)
        out={"ALIGNED":aligned,"SHUFFLED":shuffled,"OWN_ONLY":torch.cat((common,own[...,:8],torch.zeros_like(peer)),-1)}
        own0=h@ae_hp;peer0=k@ae_hp
        q=F.normalize(own0[...,:8],dim=-1);key=F.normalize(peer0[...,:8],dim=-1)
        weights=(q@key.transpose(-1,-2))*math.sqrt(8)
        mask=torch.triu(torch.ones(weights.shape[-2:],dtype=torch.bool),diagonal=1)
        cross=weights.masked_fill(mask,float("-inf")).softmax(-1)@peer0[...,8:]
        out["AE_FROZEN"]=torch.cat((common,own0[...,:8],cross),-1)
        return out
    def extract(recipient,x):
        donor=next(z for z in p.AGENTS if z!=recipient)
        a,h=hidden(models[recipient],x);b,k=hidden(models[donor],x)
        return a,b,views(a,b,h,k,p.AGENTS.index(recipient))
    ag=ac.read(Path("janus_model/state/complementarity-r311ag/48984589444/1/frozen.json"))
    need(t.verified(ag) and ag["sha256"]==AG_SEAL and ag["authority"] is False,"AG_FROZEN")
    ag_plan=ac.read(Path("janus_model/state/complementarity-r311ag/48984589444/1/plan.json"))
    need(t.verified(ag_plan) and ag_plan["sha256"]==ag["plan_sha256"],"AG_PLAN")
    previous={q["sha256"] for q in ag_plan["sources"]}
    sources=[];streams={}
    for family,(path,expected) in PINS.items():
        raw=(registry/path).read_bytes();need(blob(raw)==expected and len(raw)<=200000,"PIN")
        clean=corpus.scrub(raw.decode("utf-8")).encode()
        digest=p.sha(clean);need(digest not in train|dev|previous|{q["sha256"] for q in sources},"DOCUMENT_DUPLICATE")
        stream=torch.tensor(n.ByteTokenizer.encode(clean.decode("utf-8"),bos=True,eos=True),dtype=torch.long)
        # Nonoverlapping windows, omit incomplete tail; bounded per source.
        offsets=list(range(0,stream.numel()-ctx,ctx+1))[:64]
        offsets=offsets[:len(offsets)//4*4]
        need(len(offsets)>=4,"EXAM_SUPPORT")
        streams[family]=(stream,offsets)
        sources.append({"family":family,"path":path,"blob":expected,"sha256":digest,"windows":len(offsets)})
    plan=t.seal({"schema":"janus.epistemic_residual.r311ah.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parents":ids,"report":ac.REPORT,"registry":REG,"sources":sources,"corpora":{a:data[a][1]["stream_sha256"] for a in p.AGENTS},"arms":list(ARMS),"architecture":"causal 8x8 QKV and 27→8→6 zero-initialized residual head; AG fixed logit and conditional magnitude offsets","ag_frozen_sha256":AG_SEAL,"regularization":0.01,"parameters_per_arm":470,"steps_per_head":STEPS,"seed":SEED,"epsilon":EPS,"labels":["HARMFUL","NEUTRAL","USEFUL"],"unknown":"abstention or missing observation, never a ground truth class","loss":"CE for observed class plus smooth L1 for observed conditional gain magnitude plus .01 mean squared residual","calibration_grid":{"useful_min":[.3,.4,.5,.6,.7,.8,.9],"harm_max":[.05,.1,.15,.2],"gain_min":[.01,.05,.1]},"calibration_gate":"at least 32 routes, realized harmful fraction <=.15, positive aggregate NLL gain, no net top1 loss; no claim of statistical risk guarantee; freeze per recipient","control":"inherited AG empirical role distribution, fit median for MAE, frozen AE, own-only hidden with common dual-logit features, shuffled peer, OWN and posthoc oracle","source_scope":"six historical documents distinct by exact digest from original fit/dev and AG exam; parent exposure and related source genealogy unknown","projection_sha256":t.digest({"hidden":hp.tolist()}),"authority":False})
    recovery=os.environ.get("R311AH_RECOVERY")
    original=None
    if recovery:
        archive=Path(recovery)
        old_plan=ac.read(archive/"plan.json");original=ac.read(archive/"frozen.json")
        need(t.verified(old_plan) and t.verified(original) and old_plan["sha256"]=="5c0dc28b767bdf5e90b024645e73f3689f0319b312e86cf06adf0eef497d5b28" and original["sha256"]=="2563f4a7cc4e1c11bf585dad131cb0954017de94720b10324b9d8709b4bbd468","RECOVERY_SEALS")
        need(original["plan_sha256"]==old_plan["sha256"] and old_plan["run"]=="48986133440" and original["authority"] is False,"RECOVERY_IDENTITY")
        need({k:v for k,v in plan.items() if k not in ("run","attempt","sha256")}=={k:v for k,v in old_plan.items() if k not in ("run","attempt","sha256")},"RECOVERY_PLAN_DRIFT")
        plan=t.seal({k:v for k,v in plan.items() if k!="sha256"}|{"recovery":{"source_run":old_plan["run"],"source_plan_sha256":old_plan["sha256"],"source_frozen_sha256":original["sha256"],"source_artifact":16622260308,"new_gradient_updates":0}})
        write("source-plan.json",old_plan);write("source-frozen.json",original)
    write("plan.json",plan);print("R311AH_PLAN",plan["sha256"],flush=True)
    prefix=[]
    with torch.no_grad():
        for a in p.AGENTS:
            x,_=n.batch_from(data[a][0][0],4,ctx,torch.Generator().manual_seed(SEED))
            _,_,full=extract(a,x)
            for cut in (ctx//4,ctx//2,3*ctx//4):
                _,_,short=extract(a,x[:,:cut])
                errors={k:float((full[k][:,:cut]-short[k]).abs().max()) for k in ARMS}
                need(max(errors.values())<2e-4,"PREFIX_LEAK")
                prefix.append({"agent":a,"prefix":cut,"max_abs":errors})
    def batchrow(a,x,y):
        start=time.monotonic_ns()
        l1,l2,f=extract(a,x)
        elapsed=time.monotonic_ns()-start
        # Targets used only in fitting and evaluation; features never receive y.
        u=F.cross_entropy(l1.transpose(1,2),y,reduction="none").flatten()
        v=F.cross_entropy(l2.transpose(1,2),y,reduction="none").flatten()
        row={"x":f,"own":u,"peer":v,
             "own_ok":l1.argmax(-1).eq(y).flatten(),"peer_ok":l2.argmax(-1).eq(y).flatten(),"ns":elapsed,"batch":batch_digest(x,y)}
        need(all(torch.isfinite(z).all().item() for z in row["x"].values()) and torch.isfinite(u-v).all().item(),"FINITE")
        return row
    def historical(split,batches,seed):
        rows=[]
        with torch.no_grad():
            for a in p.AGENTS:
                g=torch.Generator().manual_seed(seed)
                for _ in range(batches):
                    x,y=n.batch_from(data[a][0][split],8,ctx,g)
                    rows.append(batchrow(a,x,y)|{"agent":a})
        return rows
    fit=historical(0,16,SEED+1)
    target=torch.cat([q["own"]-q["peer"] for q in fit])
    heads={};saved={};prior={}
    for agent in p.AGENTS:
        g=torch.cat([row["own"]-row["peer"] for row in fit if row["agent"]==agent])
        y=labels(g);counts=torch.bincount(y,minlength=3)
        need(bool((counts>0).all()),"CLASS_SUPPORT")
        prior[agent]={"counts":counts.tolist(),"prob":(counts/counts.sum()).tolist(),"magnitudes":[float(g[y==k].mean()) for k in range(3)]}
    need(prior==ag["prior"],"AG_PRIOR_REPRODUCTION")
    median={agent:float(torch.cat([row["own"]-row["peer"] for row in fit if row["agent"]==agent]).median()) for agent in p.AGENTS}
    prior_offsets={agent:prior_offset(prior[agent]) for agent in p.AGENTS}
    for agent in p.AGENTS:
        pp,mag,_=distribution(prior_offsets[agent].unsqueeze(0))
        need(torch.allclose(pp[0],torch.tensor(prior[agent]["prob"]),atol=1e-6) and torch.allclose(mag[0],torch.tensor(prior[agent]["magnitudes"]),atol=1e-6),"ZERO_CORRECTION_IDENTITY")
    for name in ARMS:
        if original is not None:
            rec=original["heads"][name]
            need(rec["updates"]==STEPS and len(rec["losses"])==STEPS,"RECOVERY_STEPS")
            model=Aligner();model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in rec["weights"].items()},strict=True)
            model.eval().requires_grad_(False)
            heads[name]=(model,torch.tensor(rec["mean"]),torch.tensor(rec["scale"]))
            saved[name]=rec
            continue
        x=torch.cat([q["x"][name].reshape(-1,35) for q in fit])
        mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-5)
        torch.manual_seed(SEED);model=Aligner()
        need(sum(p.numel() for p in model.parameters())==470,"PARAMETERS")
        nn.init.zeros_(model.head[-1].weight);nn.init.zeros_(model.head[-1].bias)
        opt=torch.optim.AdamW(model.parameters(),lr=.003);gen=torch.Generator().manual_seed(SEED+2);losses=[]
        for step in range(STEPS):
            row=fit[int(torch.randint(len(fit),(1,),generator=gen))]
            delta=model((row["x"][name]-mu)/sd).reshape(-1,6)
            z=delta+prior_offsets[row["agent"]]
            g=row["own"]-row["peer"];y=labels(g)
            _,mag,_=distribution(z)
            loss=F.cross_entropy(z[:,:3],y)+F.smooth_l1_loss(mag.gather(1,y[:,None]).squeeze(1),g)+.01*delta.square().mean()
            n.maat_guarded_step(model,opt,z,loss,step+1);losses.append(float(loss.detach()))
        model.eval();heads[name]=(model,mu,sd)
        saved[name]={"weights":ad.model_record(model),"mean":mu.tolist(),"scale":sd.tolist(),"updates":len(losses),"losses":losses}
    def predict(name,row,agent):
        if name=="EMPIRICAL":
            pp=torch.tensor(prior[agent]["prob"]).expand(len(row["own"]),3)
            mag=torch.tensor(prior[agent]["magnitudes"]).expand_as(pp)
            return pp,mag,(pp*mag).sum(-1)
        model,mu,sd=heads[name]
        return distribution(model((row["x"][name]-mu)/sd)+prior_offsets[agent])
    def score(use,row):
        g=row["own"]-row["peer"];y=labels(g)
        return {"routes":int(use.sum()),"harmful":int((use&(y==0)).sum()),"neutral":int((use&(y==1)).sum()),"useful":int((use&(y==2)).sum()),"gain_sum":float(g[use].double().sum()),"nll_sum":float(torch.where(use,row["peer"],row["own"]).double().sum()),"gained_correct":int((use&row["peer_ok"]&~row["own_ok"]).sum()),"lost_correct":int((use&row["own_ok"]&~row["peer_ok"]).sum())}
    def merge(rows):
        return {k:sum(z[k] for z in rows) for k in rows[0]}
    with torch.no_grad():
        for agent in p.AGENTS:
            x,_=n.batch_from(data[agent][0][0],4,ctx,torch.Generator().manual_seed(SEED+9))
            _,_,full=extract(agent,x)
            for cut in (ctx//4,ctx//2,3*ctx//4):
                _,_,short=extract(agent,x[:,:cut])
                errors={}
                for name in ARMS:
                    model,mu,sd=heads[name]
                    errors[name]=float((model((full[name]-mu)/sd)[:,:cut]-model((short[name]-mu)/sd)).abs().max())
                need(max(errors.values())<2e-4,"LEARNED_PREFIX_LEAK")
                prefix.append({"agent":agent,"prefix":cut,"stage":"learned","max_abs":errors})
        cal=historical(1,12,SEED+3)
        policies={};cal_scores={}
        for name in (*ARMS,"EMPIRICAL"):
            policies[name]={};cal_scores[name]={}
            for agent in p.AGENTS:
                rows=[row for row in cal if row["agent"]==agent]
                pred=[predict(name,row,agent) for row in rows]
                options=[]
                for low in (.3,.4,.5,.6,.7,.8,.9):
                    for high in (.05,.1,.15,.2):
                        for gain in (.01,.05,.1):
                            rule={"useful_min":low,"harm_max":high,"gain_min":gain}
                            q=merge([score(policy(pp,m,rule),row) for row,(pp,_,m) in zip(rows,pred)])
                            if q["routes"]>=32 and q["harmful"]/q["routes"]<=.15 and q["gain_sum"]>0 and q["gained_correct"]>=q["lost_correct"]:
                                options.append({"rule":rule,"score":q})
                best=max(options,key=lambda q:(q["score"]["gain_sum"],-q["score"]["routes"])) if options else None
                policies[name][agent]=best["rule"] if best else None
                cal_scores[name][agent]={"eligible_rules":len(options),"chosen":best}
        if original is not None:
            need(prior==original["prior"] and median==original["fit_median"] and policies==original["policies"],"RECOVERY_CALIBRATION_DRIFT")
            need(all(torch.equal(prior_offsets[a],torch.tensor(original["prior_offsets"][a])) for a in p.AGENTS),"RECOVERY_PRIOR_OFFSETS")
        frozen=t.seal({"schema":"janus.epistemic_residual.r311ah.frozen.v1","plan_sha256":plan["sha256"],"heads":saved,"prior":prior,"prior_offsets":{a:z.tolist() for a,z in prior_offsets.items()},"fit_median":median,"ag_frozen_sha256":AG_SEAL,"policies":policies,"calibration_scores":cal_scores,"prefix_checks":prefix,"fit_positions":len(target),"calibration_positions":sum(len(q["own"]) for q in cal),"projection":{"hidden":hp.tolist()},"authority":False})
        write("frozen.json",frozen);print("R311AH_FROZEN",frozen["sha256"],flush=True)
        results={}
        for family,(stream,offsets) in streams.items():
            results[family]={}
            for agent in p.AGENTS:
                rows=[]
                for j in range(0,len(offsets),4):
                    ix=offsets[j:j+4];x=torch.stack([stream[o:o+ctx] for o in ix]);y=torch.stack([stream[o+1:o+ctx+1] for o in ix])
                    row=batchrow(agent,x,y)
                    g=row["own"]-row["peer"];truth=labels(g);scores={};metrics={}
                    scores["OWN"]=score(torch.zeros_like(row["own_ok"]),row)
                    scores["ORACLE"]=score(g>0,row)
                    ae_pred=ae_model((row["x"]["AE_FROZEN"]-ae_mu)/ae_sd).squeeze(-1).flatten()
                    metrics["AE_FROZEN"]={"mae_sum":float((ae_pred-g).abs().double().sum())}
                    metrics["EMPIRICAL_MEDIAN"]={"mae_sum":float((g-median[agent]).abs().double().sum())}
                    for name in (*ARMS,"EMPIRICAL"):
                        start=time.monotonic_ns();pp,mag,mean=predict(name,row,agent);use=policy(pp,mean,policies[name][agent])
                        elapsed=time.monotonic_ns()-start
                        need(torch.isfinite(pp).all().item() and torch.isfinite(mean).all().item(),"PREDICTION_FINITE")
                        # A confidence threshold is descriptive, not calibrated uncertainty guarantee.
                        conf,cls=pp.max(-1);decision=torch.where(conf>=.6,cls,3)
                        cm=torch.bincount(truth*4+decision,minlength=12).reshape(3,4)
                        scores[name]=score(use,row)
                        metrics[name]={"brier_sum":float((pp-F.one_hot(truth,3)).square().sum(-1).double().sum()),"logloss_sum":float(-pp.gather(1,truth[:,None]).clamp_min(1e-12).log().double().sum()),"mae_sum":float((mean-g).abs().double().sum()),"confusion":cm.tolist(),"prediction_ns":elapsed}
                    rows.append({"tokens":len(g),"batch":row["batch"],"ns":row["ns"],"truth_counts":torch.bincount(truth,minlength=3).tolist(),"scores":scores,"metrics":metrics})
                count=sum(q["tokens"] for q in rows);summary={}
                for name in (*ARMS,"EMPIRICAL","AE_FROZEN","EMPIRICAL_MEDIAN"):
                    summary[name]={"mae":sum(q["metrics"][name]["mae_sum"] for q in rows)/count}
                    if name not in ("AE_FROZEN","EMPIRICAL_MEDIAN"):
                        summary[name].update({"brier":sum(q["metrics"][name]["brier_sum"] for q in rows)/count,"logloss":sum(q["metrics"][name]["logloss_sum"] for q in rows)/count,"confusion":torch.tensor([q["metrics"][name]["confusion"] for q in rows]).sum(0).tolist(),"prediction_ns":sum(q["metrics"][name]["prediction_ns"] for q in rows)})
                results[family][agent]={"tokens":count,"truth_counts":torch.tensor([q["truth_counts"] for q in rows]).sum(0).tolist(),"metrics":summary,"scores":{name:merge([q["scores"][name] for q in rows]) for name in rows[0]["scores"]},"rows":rows,"dual_forward_and_features_ns":sum(q["ns"] for q in rows)}
    need(all(r.hashfile(g3/f"{a}-g3-demand.pt")==ids[a] for a in p.AGENTS),"SOURCE_MUTATION")
    obs=t.seal({"schema":"janus.epistemic_residual.r311ah.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"frozen_sha256":frozen["sha256"],"prefix_checks":prefix,"fit_positions":len(target),"calibration_positions":frozen["calibration_positions"],"gradient_updates":0 if original is not None else sum(q["updates"] for q in saved.values()),"recovered_gradient_updates":sum(q["updates"] for q in saved.values()) if original is not None else 0,"source_frozen_sha256":original["sha256"] if original is not None else None,"results":results,"unknown_unobserved_outcomes":None,"actual_transfer":None,"authority":False,"gs_delta":0,"scope":"historical prior residuals; observed paired inference gains; unknown means abstention not neutral; historical cohort, no deployment or independent attestation; own-only still uses common dual logits; total assistance cost not measured"})
    write("observation.json",obs)
    print("R311AH_RESULT",json.dumps({"sha256":obs["sha256"],"fit_positions":len(target),"updates":obs["gradient_updates"],"policies":policies,"results":{f:{a:{k:v for k,v in q.items() if k!="rows"} for a,q in z.items()} for f,z in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))

"""R3.11AF: matched trainable causal alignment and utility-objective ablation, research-only.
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
ROOT=Path("runtime/causal-alignment-r311af")
REG="939400d3f8ea7c4dfa6f0f414a42841183c4ced4"
PINS={
"KENSHI_CAUSAL":("data/JANUS-KENSHI-CAUSAL-INFORMATION-VALUE-R12-HERITAGE-2026-12-11.json","55957d028267ced6cb94e5f5fc16619bb23dd183"),
"JSON_CNN":("data/JANUS-JSON-CONVOLUTION-ATTENTION-R1-2026-12-11.json","06a145300cb6b33a0e5b671fed6f1061cffbf964"),
"PHYSARIUS":("data/ETERNAL_IMMUNITY_R25_PHYSARIUS_COGNITIVE_ALLOCATION_2026-12-11.json","bf3c4906f29019abb52e8f7d0efbffbc01ad358c"),
"MAAT":("data/MAAT_HEREDITARY_LEARNING_RESTORATION_2026-12-11.json","79e4daece94976e78d3e4df699fb01addcc89a3b"),
"AUTODIDACT":("data/JANUS-AUTODIDACT-HERITAGE-REUSE-INDEX-20261204.json","c9bbf04c6a6d54987b41706c0b3f6e29bc17e1bd")}
ARMS=("ALIGNED_MSE","SHUFFLED_MSE","ALIGNED_UTILITY","SHUFFLED_UTILITY")
EVAL_ARMS=ARMS+("AE_FROZEN",)
AE_SEAL="6cd3d461a91cb10e62e506d32d95644d52e6f80597a735214318c0a1fef090b0"
SEED=31126
STEPS=12
THRESHOLDS=(.0,.05,.1,.2,.4,1e9)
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
        self.head=nn.Sequential(nn.Linear(27,8),nn.Tanh(),nn.Linear(8,1))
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
        out={name:shuffled if name.startswith("SHUFFLED") else aligned for name in ARMS}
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
    sources=[];streams={}
    for family,(path,expected) in PINS.items():
        raw=(registry/path).read_bytes();need(blob(raw)==expected and len(raw)<=200000,"PIN")
        clean=corpus.scrub(raw.decode("utf-8")).encode()
        digest=p.sha(clean);need(digest not in train|dev|{q["sha256"] for q in sources},"DOCUMENT_DUPLICATE")
        stream=torch.tensor(n.ByteTokenizer.encode(clean.decode("utf-8"),bos=True,eos=True),dtype=torch.long)
        # Nonoverlapping windows, omit incomplete tail; bounded per source.
        offsets=list(range(0,stream.numel()-ctx,ctx+1))[:64]
        offsets=offsets[:len(offsets)//4*4]
        need(len(offsets)>=4,"EXAM_SUPPORT")
        streams[family]=(stream,offsets)
        sources.append({"family":family,"path":path,"blob":expected,"sha256":digest,"windows":len(offsets)})
    plan=t.seal({"schema":"janus.causal_alignment.r311af.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parents":ids,"report":ac.REPORT,"registry":REG,"sources":sources,"corpora":{a:data[a][1]["stream_sha256"] for a in p.AGENTS},"arms":list(ARMS),"architecture":"causal 8x8 Q,K,V plus 27→8→1 readout","parameters_per_head":425,"losses":{"MSE":"mean squared signed NLL gain error","UTILITY":"MSE - mean(sigmoid((prediction-.01)/.1)*(realized_gain-.01))"},"same_budget":True,"steps_per_head":STEPS,"threshold_grid":list(THRESHOLDS),"seed":SEED,"projection_sha256":t.digest({"hidden":hp.tolist()}),"ae_frozen_sha256":AE_SEAL,"fit_sampled_positions_per_arm":STEPS*8*ctx,"calibration":"historical AD held streams; choose NLL minimum among fixed thresholds including abstention, tie to lower coverage","exam":"five distinct pinned registry text documents, not AE exam documents; historical parent exposure and related source genealogy unknown","authority":False})
    write("plan.json",plan);print("R311AF_PLAN",plan["sha256"],flush=True)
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
    heads={};saved={}
    for name in ARMS:
        x=torch.cat([q["x"][name].reshape(-1,35) for q in fit])
        mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-5)
        torch.manual_seed(SEED)
        model=Aligner()
        need(sum(p.numel() for p in model.parameters())==425,"PARAMETERS")
        opt=torch.optim.AdamW(model.parameters(),lr=.003);g=torch.Generator().manual_seed(SEED+2);losses=[]
        start=time.monotonic_ns()
        for step in range(STEPS):
            ix=int(torch.randint(len(fit),(1,),generator=g));row=fit[ix]
            pred=model((row["x"][name]-mu)/sd).squeeze(-1).flatten()
            gain=row["own"]-row["peer"]
            loss=F.mse_loss(pred,gain)
            if name.endswith("UTILITY"):
                loss=loss-(torch.sigmoid((pred-.01)/.1)*(gain-.01)).mean()
            n.maat_guarded_step(model,opt,pred,loss,step+1);losses.append(float(loss.detach()))
        model.eval();heads[name]=(model,mu,sd)
        saved[name]={"weights":ad.model_record(model),"mean":mu.tolist(),"scale":sd.tolist(),"losses":losses,"updates":len(losses),"fit_ns":time.monotonic_ns()-start}
    def predict(name,row):
        if name=="AE_FROZEN":return ae_model((row["x"][name]-ae_mu)/ae_sd).squeeze(-1).flatten()
        m,mu,sd=heads[name];return m((row["x"][name]-mu)/sd).squeeze(-1).flatten()
    # Verify learned causal attention itself on real sequences, not only frozen features.
    with torch.no_grad():
        for agent in p.AGENTS:
            x,_=n.batch_from(data[agent][0][0],4,ctx,torch.Generator().manual_seed(SEED+9))
            _,_,full=extract(agent,x)
            for cut in (ctx//4,ctx//2,3*ctx//4):
                _,_,short=extract(agent,x[:,:cut])
                errors={}
                for name in ARMS:
                    m,mu,sd=heads[name]
                    a=m((full[name]-mu)/sd)[:,:cut];b=m((short[name]-mu)/sd)
                    errors[name]=float((a-b).abs().max())
                need(max(errors.values())<2e-4,"LEARNED_PREFIX_LEAK")
                prefix.append({"agent":agent,"prefix":cut,"stage":"learned","max_abs":errors})
    with torch.no_grad():
        cal=historical(1,12,SEED+3);thresholds={};cal_scores={}
        for name in ARMS:
            score=[]
            for cut in THRESHOLDS:
                total=0.;coverage=0;net_correct=0
                for row in cal:
                    use=predict(name,row)>cut
                    total+=float(torch.where(use,row["peer"],row["own"]).double().sum());coverage+=int(use.sum());net_correct+=int((use&row["peer_ok"]&~row["own_ok"]).sum())-int((use&~row["peer_ok"]&row["own_ok"]).sum())
                score.append({"threshold":cut,"nll_sum":total,"routes":coverage,"net_correct":net_correct})
            best=min([q for q in score if q["net_correct"]>=0],key=lambda q:(q["nll_sum"],q["routes"],-q["threshold"]))
            thresholds[name]=best["threshold"];cal_scores[name]=score
        thresholds["AE_FROZEN"]=ae["thresholds"]["CROSS_ATTENTION"]
        frozen=t.seal({"schema":"janus.causal_alignment.r311af.frozen.v1","plan_sha256":plan["sha256"],"heads":saved,"thresholds":thresholds,"calibration_scores":cal_scores,"prefix_checks":prefix,"fit_positions":len(target),"calibration_positions":sum(len(q["own"]) for q in cal),"projection":{"hidden":hp.tolist()},"ae_frozen_sha256":AE_SEAL,"authority":False})
        write("frozen.json",frozen);print("R311AF_FROZEN",frozen["sha256"],flush=True)
        results={}
        for family,(stream,offsets) in streams.items():
            results[family]={}
            for a in p.AGENTS:
                rows=[]
                for j in range(0,len(offsets),4):
                    ix=offsets[j:j+4];x=torch.stack([stream[o:o+ctx] for o in ix]);y=torch.stack([stream[o+1:o+ctx+1] for o in ix])
                    row=batchrow(a,x,y)
                    preds={};prediction_ns={}
                    for name in EVAL_ARMS:
                        start=time.monotonic_ns();preds[name]=predict(name,row);prediction_ns[name]=time.monotonic_ns()-start
                    decisions={name:preds[name]>thresholds[name] for name in EVAL_ARMS}
                    decisions.update({name+"_FIXED":preds[name]>.1 for name in EVAL_ARMS})
                    decisions["OWN"]=torch.zeros_like(row["own_ok"]);decisions["ORACLE"]=row["own"]>row["peer"]
                    scores={}
                    for name,use in decisions.items():
                        scores[name]={"nll_sum":float(torch.where(use,row["peer"],row["own"]).double().sum()),"routes":int(use.sum()),"gained_correct":int((use&row["peer_ok"]&~row["own_ok"]).sum()),"lost_correct":int((use&~row["peer_ok"]&row["own_ok"]).sum())}
                    rows.append({"tokens":len(row["own"]),"batch":row["batch"],"ns":row["ns"],"scores":scores,"prediction_ns":prediction_ns,"mae_sum":{name:float((preds[name]-(row["own"]-row["peer"])).abs().double().sum()) for name in EVAL_ARMS}})
                count=sum(q["tokens"] for q in rows)
                results[family][a]={"tokens":count,"dual_forward_and_all_features_ns":sum(q["ns"] for q in rows),"scores":{name:{"nll":sum(q["scores"][name]["nll_sum"] for q in rows)/count,**{k:sum(q["scores"][name][k] for q in rows) for k in ("routes","gained_correct","lost_correct")}} for name in rows[0]["scores"]},"mae":{name:sum(q["mae_sum"][name] for q in rows)/count for name in EVAL_ARMS},"prediction_ns":{name:sum(q["prediction_ns"][name] for q in rows) for name in EVAL_ARMS},"rows":rows}
    need(all(r.hashfile(g3/f"{a}-g3-demand.pt")==ids[a] for a in p.AGENTS),"SOURCE_MUTATION")
    obs=t.seal({"schema":"janus.causal_alignment.r311af.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"frozen_sha256":frozen["sha256"],"prefix_checks":prefix,"fit_positions":len(target),"calibration_positions":frozen["calibration_positions"],"gradient_updates":sum(q["updates"] for q in saved.values()),"sampled_positions_per_arm":STEPS*8*ctx,"results":results,"independent_capability_gain":None,"actual_transfer":None,"authority":False,"gs_delta":0,"scope":"historical registry documents not AE exam documents; all arms compute both agents; trainable causal QKV, shuffled matched controls, utility proxy not compute cost; no deployment or independent attestation"})
    write("observation.json",obs)
    print("R311AF_RESULT",json.dumps({"sha256":obs["sha256"],"fit_positions":len(target),"updates":obs["gradient_updates"],"thresholds":thresholds,"prefix_checks":len(prefix),"results":{f:{a:{k:v for k,v in q.items() if k!="rows"} for a,q in z.items()} for f,z in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))

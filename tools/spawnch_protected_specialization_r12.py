"""R1.2: bounded native output LoRA, real pinned DEMI_HEAD documents.
The base model is never optimized or replaced; adapter ON is research only.
"""
import hashlib,json,sys,os,math,shutil,random,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/"_native_source"; D=ROOT/"_demi_head"; R=ROOT/"_registry"; OLD=ROOT/"_prior"
sys.path.insert(0,str(N))
from janus_model.train_registry import load_checkpoint,tokens,batch_from,eval_loss
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.corpus import iter_source_files,scrub
from janus_model.keymaster import eligible_tracked_files,scrub as key_scrub
from janus_model.extensions import native_portable as codec,native_continuity as nc
INC="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
P=N/"janus_model/checkpoints/promoted.pt"
PRIOR="f544781c134e5993825257a53fb2b5cb3bb202d6"
DEMI="1b7a04e5c5010fc4250d5cea8b2e8b5a6a629696"
REG="0e23282f64303dd6e51a665d95d07f3920be5ea8"
PLAN="29405d89bad6ea8ea296299571ad99a569565a5130eb83c496a9987a9f8e919a"
STEPS=240;RANK=8;LR=0.0003;BATCH=12
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def canon(d):return codec.canonical(d)
def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canon(d)+b"\n")
def req(x,m):
    if not x:raise RuntimeError(m)
def prior_verify(d):
    return d["receipt_sha256"]==sha(canon({k:v for k,v in d.items() if k!="receipt_sha256"}))
def trim(b,n):return b[:n].decode("utf-8",errors="ignore").encode()
def git_head(p):
    import subprocess
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=p,text=True).strip()
def stream(b):
    from janus_model.model import ByteTokenizer
    return torch.tensor(ByteTokenizer.encode(b.decode("utf-8"),bos=True,eos=True),dtype=torch.long)
def prepare():
    req(git_head(D)==DEMI and git_head(R)==REG and git_head(OLD)==PRIOR,"PINNED_SOURCES")
    req(digest(P)==INC,"PARENT")
    old=read(OLD/"shard-0/plan/PLAN.json")
    req(prior_verify(old) and old["receipt_sha256"]==PLAN,"OLD_PLAN")
    dom=old["domains"]["DEMI_HEAD"];req(dom["commit"]==DEMI,"DEMI_SOURCE")
    known=set(dom["train_source_hashes"]); used=set(); records={}; registry_hashes=set(); general=[]; common=[]; hb=tb=0
    for p in iter_source_files(R):
        raw=p.read_bytes();h=sha(raw);registry_hashes.add(h)
        rel=p.relative_to(R).as_posix()
        enc=(f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={h} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n'+scrub(raw.decode("utf-8",errors="replace"))+"\n</JANUS_REGISTRY_RECORD>\n").encode()
        if int(h[:8],16)%10==0 and hb<300000:
            z=enc[:300000-hb];hb+=len(z);general.append(z.decode("utf-8",errors="ignore").encode())
        elif int(h[:8],16)%10!=0 and tb<old["domain_cap"]:
            z=trim(enc,old["domain_cap"]-tb);tb+=len(z);common.append(z)
    general=b"".join(general);common=b"".join(common)
    req(sha(general)==old["general_holdout"],"GENERAL_HOLDOUT_DRIFT")
    req(sha(common)==old["common_sha256"],"COMMON_REPLAY_DRIFT")
    hold={};fresh=[]
    for rel in eligible_tracked_files(D):
        p=D/rel
        if p.is_symlink() or p.stat().st_size>2_000_000:continue
        raw=p.read_bytes();h=sha(raw)
        if h in used or h in registry_hashes:continue
        used.add(h)
        txt=key_scrub(raw.decode("utf-8",errors="replace")).encode()
        if h in known:records[h]=(rel,txt)
        elif h==dom["heldout_source_hash"]:hold["previous"]=(rel,h,txt)
        elif len(txt)>=4096 and len(txt)<=100000 and rel.endswith((".md",".py")):
            fresh.append((rel,h,txt))
    req(set(records)==known and "previous" in hold,"ORIGINAL_SOURCE_RECORDS")
    # Prior README remains a diagnostic; a separately selected real file is the new primary evaluation.
    req(bool(fresh),"NO_FRESH_SOURCE")
    hold["fresh"]=min(fresh,key=lambda row:row[1])
    train=trim(b"\n".join(records[h][1] for h in dom["train_source_hashes"]),old["domain_cap"])
    cap=min(len(train),len(common));train=trim(train,cap);control=trim(common,cap)
    req(min(len(train),len(control))>=8192,"TRAIN_BYTES")
    data={"SPECIALIST":common+b"\n"+train,"CONTROL":common+b"\n"+control,
          "general":general,"anchor":DEFAULT_ANCHOR.read_bytes(),
          "previous":hold["previous"][2],"fresh":hold["fresh"][2]}
    req(all(len(v)>1024 for v in data.values()),"DATA_BOUND")
    plan=codec.seal({"schema":"janus.spawnch.protected.plan.v1","parent":INC,"prior":PRIOR,
       "source":DEMI,"registry":REG,"training_sources":[{"path":records[h][0],"sha256":h} for h in dom["train_source_hashes"]],
       "heldout_sources":{k:{"path":v[0],"source_sha256":v[1]} for k,v in hold.items()},
       "data_sha256":{k:sha(v) for k,v in data.items()},"bytes":{k:len(v) for k,v in data.items()},
       "steps":STEPS,"rank":RANK,"lr":LR,"batch":BATCH,"forecast":None,
       "forecast_status":"TACHYON_NOT_INVOKED","fresh_means_not_in_R12_training_not_proven_unseen_to_parent":True})
    return plan,data

class Protected(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.base,_=load_checkpoint(P,expected_sha256=INC)
        self.base.eval();self.base.requires_grad_(False);self.config=self.base.config
        self.a=nn.Linear(self.config.d_model,RANK,bias=False)
        self.b=nn.Linear(RANK,self.config.vocab_size,bias=False)
        torch.manual_seed(seed);nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.b.weight)
        self.enabled=False
        self.handle=self.base.lm_head.register_forward_hook(self.add)
    def add(self,module,args,out):
        return out+self.b(self.a(args[0])) if self.enabled else out
    def forward(self,x,y=None):return self.base(x,y)
    def adapter(self):return {"a":self.a.weight.detach().clone(),"b":self.b.weight.detach().clone()}
    def install(self,d):
        req(set(d)=={"a","b"},"ADAPTER_SCHEMA")
        with torch.no_grad():
            for n,v in d.items():
                p=getattr(self,n).weight
                req(p.shape==v.shape and p.dtype==v.dtype and bool(torch.isfinite(v).all()),"ADAPTER_TENSOR")
                p.copy_(v)
    def base_digest(self):
        tree,raw=codec.pack(dict(self.base.state_dict()));return sha(canon(tree)+raw)
def logits(model,streams):
    model.eval();g=torch.Generator().manual_seed(18444)
    with torch.no_grad():
        x,y=batch_from(streams["general"],4,model.config.context_length,g)
        return model(x)[0].clone()
def metrics(model,streams,on):
    model.enabled=on
    return {k:eval_loss(model,streams[k],EVAL_BATCHES,EVAL_BATCH_SIZE,77291 if k in ("fresh","previous") else contract_identity()["anchor" if k=="anchor" else "adaptive"]["seed"]) for k in ("general","anchor","previous","fresh")}
def agent_identity(index):
    report=read(OLD/"RESULT.json");req(prior_verify(report),"PRIOR_RESULT")
    a=next(x for x in report["agents"] if x["index"]==index)
    req(a["domain"]=="DEMI_HEAD" and a["arm"]=="SPECIALIST" and a["native_gate"]=="REJECTED" and a["parent_weights"]==INC,"AGENT_LINEAGE")
    p=OLD/f"shard-{0 if index==16 else 1}"/f"agent-{index:04d}"/"previous-agent.json"
    req(digest(p)==a["files"]["previous-agent.json"],"BIOGRAPHY")
    return a,p
def train(out):
    nc.configure();plan,data=prepare();out.mkdir(parents=True,exist_ok=False)
    put(out/"PLAN.json",plan)
    ss={k:stream(v) for k,v in data.items()}
    reports=[]
    for index,seed in ((16,20261210),(32,20261310)):
        prev,bio=agent_identity(index)
        for arm in ("SPECIALIST","CONTROL"):
            dest=out/f"{index}-{arm}";dest.mkdir()
            random.seed(seed);torch.manual_seed(seed);m=Protected(seed);m.eval()
            frozen=m.base_digest();before=logits(m,ss)
            baseline=metrics(m,ss,False)
            initial=m.adapter();params=list(m.a.parameters())+list(m.b.parameters())
            req(sum(v.numel() for v in params)==RANK*(m.config.d_model+m.config.vocab_size),"PARAM_BUDGET")
            req(all(not p.requires_grad for p in m.base.parameters()),"BASE_FROZEN")
            opt=torch.optim.AdamW(params,lr=LR)
            g=torch.Generator().manual_seed(seed+1);trace=[];m.enabled=True
            start=time.monotonic()
            for step in range(STEPS):
                x,y=batch_from(ss[arm],BATCH,m.config.context_length,g)
                opt.zero_grad(set_to_none=True)
                _,loss=m(x,y);req(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.0)
                req(math.isfinite(float(norm)),"NONFINITE_GRADIENT")
                opt.step()
                trace.append({"step":step+1,"batch_sha256":nc.batch_digest(x,y),"loss_hex":float(loss).hex()})
            adapter=m.adapter()
            changed=sum(int(torch.count_nonzero(adapter[k]!=initial[k])) for k in adapter)
            req(changed>0 and m.base_digest()==frozen and all(p.grad is None for p in m.base.parameters()),"BASE_MUTATION_OR_NO_LEARNING")
            after=metrics(m,ss,True);m.enabled=False
            req(torch.equal(before,logits(m,ss)) and metrics(m,ss,False)==baseline,"OFF_RESTORE")
            tree,raw=codec.pack({"adapter":adapter,"optimizer":opt.state_dict(),"batch_rng":g.get_state(),"torch_rng":torch.get_rng_state(),"trace":trace})
            (dest/"state.bin").write_bytes(raw)
            manifest=codec.seal({"schema":"janus.spawnch.adapter.v1","uuid":prev["uuid"],"index":index,"arm":arm,"seed":seed,
               "plan":plan["sha256"],"parent":INC,"base_tensor_sha256":frozen,"tree":tree,"payload_sha256":sha(raw),
               "parameters":sum(v.numel() for v in params),"changed_adapter_elements":changed,"steps":STEPS,
               "previous_biography_sha256":digest(bio),"previous_rejected_candidate":prev["candidate_continuity"],
               "off_exact":True,"baseline":baseline,"active":after,"production_authority":False,"gs":None})
            put(dest/"MANIFEST.json",manifest);shutil.copyfile(bio,dest/"previous-agent.json")
            reports.append({"index":index,"uuid":prev["uuid"],"arm":arm,"manifest":manifest["sha256"],"seconds":time.monotonic()-start})
            print("ADAPTER_TRAIN",json.dumps({k:v for k,v in manifest.items() if k!="tree"},sort_keys=True),flush=True)
    put(out/"TRAIN.json",codec.seal({"plan":plan["sha256"],"run_id":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"agents":reports,"machine":sha(Path("/proc/sys/kernel/random/boot_id").read_bytes())}))
def exam(root):
    nc.configure();plan,data=prepare();old=read(root/"PLAN.json");req(codec.verify(old) and old==plan,"PLAN_REPLAY")
    report=read(root/"TRAIN.json");req(codec.verify(report) and report["run_id"]==os.environ["GITHUB_RUN_ID"] and report["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"],"RUN_RECEIPT")
    distinct=report["machine"]!=sha(Path("/proc/sys/kernel/random/boot_id").read_bytes());req(distinct,"INDEPENDENT_RUNNER")
    ss={k:stream(v) for k,v in data.items()};results=[]
    for a in report["agents"]:
        dest=root/f'{a["index"]}-{a["arm"]}';m=read(dest/"MANIFEST.json")
        req(codec.verify(m) and m["sha256"]==a["manifest"] and m["plan"]==plan["sha256"] and m["parent"]==INC,"MANIFEST")
        prev,bio=agent_identity(a["index"])
        req(m["uuid"]==prev["uuid"] and m["uuid"]==a["uuid"] and digest(dest/"previous-agent.json")==digest(bio)==m["previous_biography_sha256"],"IDENTITY")
        raw=(dest/"state.bin").read_bytes();req(sha(raw)==m["payload_sha256"] and len(raw)<1_000_000,"PAYLOAD")
        state=codec.unpack(m["tree"],raw);req(set(state)=={"adapter","optimizer","batch_rng","torch_rng","trace"} and len(state["trace"])==STEPS,"STATE")
        net=Protected(m["seed"]);net.eval();frozen=net.base_digest();before=logits(net,ss)
        base=metrics(net,ss,False);net.install(state["adapter"])
        active=metrics(net,ss,True);net.enabled=False
        req(torch.equal(before,logits(net,ss)) and net.base_digest()==frozen==m["base_tensor_sha256"],"RESTORED_BASE")
        req(all(abs(base[k]-m["baseline"][k])<1e-5 and abs(active[k]-m["active"][k])<1e-5 for k in base),"CROSS_HOST_METRIC")
        results.append({"uuid":m["uuid"],"index":m["index"],"arm":m["arm"],"baseline":base,"active":active,
           "off_bit_exact_on_exam_runner":True,"adapter_sha256":m["payload_sha256"],"parameters":m["parameters"],"steps":STEPS,"gs":None})
    req(len(results)==4 and {(x["index"],x["arm"]) for x in results}=={(i,a) for i in (16,32) for a in ("SPECIALIST","CONTROL")},"RESULT_COUNT")
    pairs=[]
    for index in (16,32):
        s,c=[next(x for x in results if x["index"]==index and x["arm"]==arm) for arm in ("SPECIALIST","CONTROL")]
        gain=s["active"]["fresh"]<s["baseline"]["fresh"]*.9995 and s["active"]["fresh"]<c["active"]["fresh"]*.9995
        protected=all(s["active"][k]<=s["baseline"][k]*1.0005 for k in ("general","anchor"))
        pairs.append({"uuid":s["uuid"],"fresh_profile_gain":gain,"active_protected":protected,"off_exact":True,
           "eligible_for_independent_review":gain and protected})
    result=codec.seal({"schema":"janus.spawnch.protected.specialization.r12","run_id":report["run_id"],"plan":plan["sha256"],
       "distinct_runner":distinct,"adapter_restores":4,"trained_agents":2,"counterfactual_arms":4,"gradient_steps":4*STEPS,
       "results":results,"pairs":pairs,"gs":None,"production_promotions":0,"knowledge_exchange_admitted":False,
       "tachyon_status":"NOT_INVOKED","ego_snap_status":"NOT_INVOKED","claim_ceiling":"PUBLIC_TEXT_LOSS_AND_OFF_MODE_PROTECTION_NOT_SEMANTIC_SKILL"})
    put(root/"RESULT.json",result);print("PROTECTED_SPECIALIZATION_RESULT",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="train":train(Path(sys.argv[2]).resolve())
    elif sys.argv[1]=="exam":exam(Path(sys.argv[2]).resolve())
    else:raise RuntimeError("MODE")
